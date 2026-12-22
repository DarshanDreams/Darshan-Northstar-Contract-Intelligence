"""Strict, local-only evaluation for the split-aware synthetic benchmark."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .local import classification_metrics, exact_evidence_metrics, load_jsonl, validate_cases


CONFIDENCE_BANDS = {"high", "medium", "low"}
OBLIGATION_STATUSES = {"present", "partial", "missing", "ambiguous", "conflicting", "not_applicable"}
OUTPUT_FIELDS = {
    "case_id",
    "category",
    "risk",
    "deviation",
    "obligation_status",
    "obligation",
    "evidence",
    "policy_evidence",
    "explanation",
    "recommended_language",
    "human_review",
    "confidence_band",
    "abstain",
}


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _policy_sections(manifest_path: str | Path) -> dict[tuple[str, str], str]:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    sections: dict[tuple[str, str], str] = {}
    for document in manifest.get("documents", []):
        text = (path.parent / document["path"]).read_text(encoding="utf-8")
        for section_id in document["sections"]:
            start = text.find(f"## {section_id} ")
            if start < 0:
                raise ValueError(f"Policy section heading is missing: {section_id}")
            end = text.find("\n## ", start + 1)
            sections[(document["document_id"], section_id)] = text[start:] if end < 0 else text[start:end]
    return sections


def _confusion(expected: list[bool], predicted: list[bool]) -> dict[str, int | float | None]:
    tp = sum(actual and guess for actual, guess in zip(expected, predicted))
    fp = sum(not actual and guess for actual, guess in zip(expected, predicted))
    tn = sum(not actual and not guess for actual, guess in zip(expected, predicted))
    fn = sum(actual and not guess for actual, guess in zip(expected, predicted))
    return {
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "accuracy": (tp + tn) / len(expected) if expected else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
    }


def _citation_key(citation: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(citation.get("document_id", "")),
        str(citation.get("section_id", "")),
        _norm(str(citation.get("quote", ""))),
    )


def score_outputs(
    cases: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    *,
    policy_manifest: str | Path = "data/knowledge/manifest.json",
    require_complete: bool = True,
) -> dict[str, Any]:
    """Score predictions without inference; invalid, duplicate, or missing rows fail clearly."""
    validate_cases(cases)
    if not cases:
        raise ValueError("No benchmark cases were supplied")
    expected_by_id = {case["case_id"]: case for case in cases}
    if len(expected_by_id) != len(cases):
        raise ValueError("Benchmark contains duplicate case IDs")
    if not outputs:
        raise ValueError("No model outputs were supplied")
    policy = _policy_sections(policy_manifest)
    output_by_id: dict[str, dict[str, Any]] = {}
    for index, output in enumerate(outputs, 1):
        if not isinstance(output, dict):
            raise ValueError(f"Model output {index} must be a JSON object")
        case_id = output.get("case_id")
        if not isinstance(case_id, str) or case_id not in expected_by_id:
            raise ValueError(f"Model output {index} has an unknown case_id")
        if case_id in output_by_id:
            raise ValueError(f"Duplicate model output for case {case_id}")
        missing = OUTPUT_FIELDS - output.keys()
        if missing:
            raise ValueError(f"Model output {case_id} missing fields: {', '.join(sorted(missing))}")
        if (not isinstance(output["category"], str) or not isinstance(output["risk"], str)
                or not isinstance(output["deviation"], bool) or not isinstance(output["human_review"], bool)
                or not isinstance(output["abstain"], bool)
                or output["obligation_status"] not in OBLIGATION_STATUSES
                or output["confidence_band"] not in CONFIDENCE_BANDS
                or not isinstance(output["obligation"], str)
                or not isinstance(output["explanation"], str) or not output["explanation"].strip()
                or not isinstance(output["recommended_language"], str) or not output["recommended_language"].strip()
                or not isinstance(output["evidence"], list)
                or any(not isinstance(span, str) or not span.strip() for span in output["evidence"])
                or not isinstance(output["policy_evidence"], list)):
            raise ValueError(f"Model output {case_id} has invalid field types or empty required text")
        for citation in output["policy_evidence"]:
            if not isinstance(citation, dict) or not {"document_id", "section_id", "quote"}.issubset(citation):
                raise ValueError(f"Model output {case_id} has malformed policy evidence")
            if not all(isinstance(citation[field], str) for field in ("document_id", "section_id", "quote")):
                raise ValueError(f"Model output {case_id} has non-string policy evidence")
        output_by_id[case_id] = output
    missing_ids = sorted(expected_by_id.keys() - output_by_id.keys())
    if require_complete and missing_ids:
        raise ValueError(f"Model outputs do not cover the full benchmark: {len(missing_ids)} case(s) missing")
    if not output_by_id:
        raise ValueError("No valid model outputs supplied")

    case_ids = sorted(output_by_id)
    selected_cases = [expected_by_id[case_id] for case_id in case_ids]
    selected_outputs = [output_by_id[case_id] for case_id in case_ids]
    category = classification_metrics(
        [case["category"] for case in selected_cases],
        [output["category"] for output in selected_outputs],
    )
    risk = classification_metrics(
        [case["risk"] for case in selected_cases],
        [output["risk"] for output in selected_outputs],
    )
    obligation_status = classification_metrics(
        [case["obligation_status"] for case in selected_cases],
        [output["obligation_status"] for output in selected_outputs],
    )
    confidence = classification_metrics(
        [case["confidence_band"] for case in selected_cases],
        [output["confidence_band"] for output in selected_outputs],
    )
    deviation = _confusion(
        [case["deviation"] for case in selected_cases],
        [output["deviation"] for output in selected_outputs],
    )
    review = _confusion(
        [case["human_review"] for case in selected_cases],
        [output["human_review"] for output in selected_outputs],
    )
    abstention = _confusion(
        [case["abstain"] for case in selected_cases],
        [output["abstain"] for output in selected_outputs],
    )

    evidence_exact: list[bool] = []
    citations_exact: list[bool] = []
    grounded: list[bool | None] = []
    hallucinated_items = 0
    proposed_items = 0
    case_scores: dict[str, dict[str, bool | None]] = {}
    for case, output in zip(selected_cases, selected_outputs):
        expected_evidence = case["evidence"]
        evidence_metric = exact_evidence_metrics(expected_evidence, output["evidence"])
        evidence_exact.append(evidence_metric["exact_set_match"])
        evidence_supported = all(_norm(span) in _norm(case["input"]) for span in output["evidence"])
        expected_citations = {_citation_key(citation) for citation in case["policy_evidence"]}
        actual_citations = {_citation_key(citation) for citation in output["policy_evidence"]}
        citation_validity = []
        for citation in output["policy_evidence"]:
            section = policy.get((citation["document_id"], citation["section_id"]))
            valid = section is not None and _norm(citation["quote"]) in _norm(section)
            citation_validity.append(valid)
            hallucinated_items += int(not valid)
        proposed_items += len(output["evidence"]) + len(output["policy_evidence"])
        hallucinated_items += sum(not _norm(span) in _norm(case["input"]) for span in output["evidence"])
        citation_match = expected_citations == actual_citations
        citations_exact.append(citation_match)
        has_claims = bool(output["evidence"] or output["policy_evidence"])
        is_grounded = (evidence_supported and all(citation_validity)) if has_claims else None
        grounded.append(is_grounded)
        case_scores[case["case_id"]] = {
            "category_correct": case["category"] == output["category"],
            "risk_correct": case["risk"] == output["risk"],
            "deviation_correct": case["deviation"] == output["deviation"],
            "obligation_status_correct": case["obligation_status"] == output["obligation_status"],
            "confidence_band_correct": case["confidence_band"] == output["confidence_band"],
            "evidence_exact": evidence_metric["exact_set_match"],
            "citations_exact": citation_match,
            "human_review_correct": case["human_review"] == output["human_review"],
            "abstention_correct": case["abstain"] == output["abstain"],
            "groundedness_proxy": is_grounded,
        }

    def grouped_metrics(key: str) -> dict[str, Any]:
        labels = sorted({case[key] for case in selected_cases})
        result: dict[str, Any] = {}
        for label in labels:
            indices = [index for index, case in enumerate(selected_cases) if case[key] == label]
            class_metrics = category["per_class"] if key == "category" else risk["per_class"]
            metrics_for_label = class_metrics.get(label, {})
            result[label] = {
                "support": len(indices),
                "precision": metrics_for_label.get("precision"),
                "recall": metrics_for_label.get("recall"),
                "f1": metrics_for_label.get("f1"),
                "category_accuracy": sum(selected_outputs[i]["category"] == selected_cases[i]["category"] for i in indices) / len(indices),
                "risk_accuracy": sum(selected_outputs[i]["risk"] == selected_cases[i]["risk"] for i in indices) / len(indices),
                "confidence_band_accuracy": sum(selected_outputs[i]["confidence_band"] == selected_cases[i]["confidence_band"] for i in indices) / len(indices),
                "deviation_accuracy": sum(selected_outputs[i]["deviation"] == selected_cases[i]["deviation"] for i in indices) / len(indices),
                "evidence_exact_match_rate": sum(evidence_exact[i] for i in indices) / len(indices),
                "citation_exact_match_rate": sum(citations_exact[i] for i in indices) / len(indices),
                "human_review_accuracy": sum(selected_outputs[i]["human_review"] == selected_cases[i]["human_review"] for i in indices) / len(indices),
                "groundedness_proxy": (
                    sum(grounded[i] is True for i in indices if grounded[i] is not None)
                    / sum(grounded[i] is not None for i in indices)
                    if any(grounded[i] is not None for i in indices) else None
                ),
            }
        return result

    return {
        "n_cases": len(cases),
        "n_outputs": len(outputs),
        "n_evaluated": len(selected_cases),
        "coverage": len(selected_cases) / len(cases),
        "evaluated_case_ids": case_ids,
        "category": category,
        "risk": risk,
        "obligation_status": obligation_status,
        "confidence_band": confidence,
        "deviation": deviation,
        "human_review": review,
        "abstention": abstention,
        "evidence_citation_correctness": sum(evidence_exact) / len(evidence_exact),
        "policy_citation_exact_match_rate": sum(citations_exact) / len(citations_exact),
        "groundedness_proxy": (
            sum(value is True for value in grounded if value is not None)
            / sum(value is not None for value in grounded)
            if any(value is not None for value in grounded) else None
        ),
        "hallucination_rate_proxy": hallucinated_items / proposed_items if proposed_items else None,
        "hallucination_proxy_definition": "unsupported clause-evidence spans and policy quotes divided by all proposed evidence/citation items; not semantic fact checking",
        "per_category": grouped_metrics("category"),
        "per_risk_severity": grouped_metrics("risk"),
        "case_scores": case_scores,
        "case_inputs": {case["case_id"]: case["input"] for case in selected_cases},
        "missing_case_ids": missing_ids,
    }


def evaluate_model_file(
    cases_path: str | Path,
    outputs_path: str | Path,
    *,
    policy_manifest: str | Path = "data/knowledge/manifest.json",
) -> dict[str, Any]:
    cases = load_jsonl(cases_path)
    outputs = load_jsonl(outputs_path)
    return score_outputs(cases, outputs, policy_manifest=policy_manifest, require_complete=True)


def compare_model_summaries(base: dict[str, Any], aligned: dict[str, Any]) -> dict[str, Any]:
    """Compare the same evaluated case IDs and return dimension-level examples."""
    base_ids = base.get("evaluated_case_ids")
    aligned_ids = aligned.get("evaluated_case_ids")
    if not isinstance(base_ids, list) or base_ids != aligned_ids:
        raise ValueError("Base and aligned models must be scored on exactly the same case IDs")
    differences: dict[str, dict[str, float | None]] = {}
    for metric in ("category", "risk", "confidence_band", "evidence_citation_correctness", "policy_citation_exact_match_rate",
                   "groundedness_proxy", "hallucination_rate_proxy", "human_review", "deviation"):
        if metric in {"category", "risk", "confidence_band"}:
            base_value = base[metric]["accuracy"]
            aligned_value = aligned[metric]["accuracy"]
        elif metric in {"human_review", "deviation"}:
            base_value = base[metric]["accuracy"]
            aligned_value = aligned[metric]["accuracy"]
        else:
            base_value = base.get(metric)
            aligned_value = aligned.get(metric)
        differences[metric] = {
            "base": base_value,
            "aligned": aligned_value,
            "difference": aligned_value - base_value if isinstance(base_value, (int, float)) and isinstance(aligned_value, (int, float)) else None,
        }
    improved: list[str] = []
    equal: list[str] = []
    worse: list[str] = []
    examples: dict[str, list[dict[str, Any]]] = {"aligned_better": [], "equal": [], "aligned_worse": []}
    dimensions = (
        "category_correct",
        "risk_correct",
        "deviation_correct",
        "obligation_status_correct",
        "confidence_band_correct",
        "evidence_exact",
        "citations_exact",
        "human_review_correct",
        "abstention_correct",
        "groundedness_proxy",
    )
    base_scores = base["case_scores"]
    aligned_scores = aligned["case_scores"]
    for case_id in base_ids:
        base_count = sum(bool(base_scores[case_id][field]) for field in dimensions)
        aligned_count = sum(bool(aligned_scores[case_id][field]) for field in dimensions)
        if aligned_count > base_count:
            improved.append(case_id)
            group = "aligned_better"
        elif aligned_count < base_count:
            worse.append(case_id)
            group = "aligned_worse"
        else:
            equal.append(case_id)
            group = "equal"
        examples[group].append({
            "case_id": case_id,
            "input": base.get("case_inputs", {}).get(case_id, ""),
            "base_correct_dimensions": base_count,
            "aligned_correct_dimensions": aligned_count,
        })
    return {
        "metrics": differences,
        "representative_case_ids": {
            "aligned_better": improved[:5],
            "equal": equal[:5],
            "aligned_worse": worse[:5],
        },
        "representative_examples": {
            group: items[:5] for group, items in examples.items()
        },
        "case_comparison_method": "Count of correctly scored rubric dimensions per case; unweighted and not a substitute for expert review.",
        "n_cases": len(base_ids),
    }


def write_comparison_report(
    base: dict[str, Any] | None,
    aligned: dict[str, Any] | None,
    output_path: str | Path,
) -> None:
    """Write an evidence-bounded comparison report, including an explicit not-run state."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if base is None or aligned is None:
        text = (
            "# Base vs. Aligned Evaluation\n\n"
            "Status: **Not run**. No complete base-model and aligned-model prediction files were supplied. "
            "No model was called and no performance results are claimed.\n\n"
            "The local held-out test contains 48 synthetic cases in `data/benchmarks/v2/heldout.jsonl`. "
            "A valid comparison must include one output per case from both models, with identical case IDs. "
            "The historical 52-case dataset is separate and is not the fresh held-out set.\n"
        )
    else:
        comparison = compare_model_summaries(base, aligned)
        def display(value: Any) -> str:
            return f"{value:.3f}" if isinstance(value, (int, float)) else "unavailable"

        lines = [
            "# Base vs. Aligned Evaluation",
            "",
            "Status: **Evaluated from supplied outputs only**. No inference was run by this report generator.",
            "",
            f"- Paired held-out cases: {comparison['n_cases']}",
            f"- Category accuracy: base {base['category']['accuracy']:.3f}; aligned {aligned['category']['accuracy']:.3f}",
            f"- Category macro precision / recall / F1: base {base['category']['macro_precision']:.3f} / {base['category']['macro_recall']:.3f} / {base['category']['macro_f1']:.3f}; aligned {aligned['category']['macro_precision']:.3f} / {aligned['category']['macro_recall']:.3f} / {aligned['category']['macro_f1']:.3f}",
            f"- Risk accuracy: base {base['risk']['accuracy']:.3f}; aligned {aligned['risk']['accuracy']:.3f}",
            f"- Risk macro precision / recall / F1: base {base['risk']['macro_precision']:.3f} / {base['risk']['macro_recall']:.3f} / {base['risk']['macro_f1']:.3f}; aligned {aligned['risk']['macro_precision']:.3f} / {aligned['risk']['macro_recall']:.3f} / {aligned['risk']['macro_f1']:.3f}",
            f"- Confidence-band accuracy: base {base['confidence_band']['accuracy']:.3f}; aligned {aligned['confidence_band']['accuracy']:.3f}",
            f"- Deviation precision / recall / F1: base {base['deviation']['precision']:.3f} / {base['deviation']['recall']:.3f} / {base['deviation']['f1']:.3f}; aligned {aligned['deviation']['precision']:.3f} / {aligned['deviation']['recall']:.3f} / {aligned['deviation']['f1']:.3f}",
            f"- Deviation false-positive rate: base {display(base['deviation']['false_positive_rate'])}; aligned {display(aligned['deviation']['false_positive_rate'])}",
            f"- Deviation false-negative rate: base {display(base['deviation']['false_negative_rate'])}; aligned {display(aligned['deviation']['false_negative_rate'])}",
            f"- Evidence citation correctness: base {base['evidence_citation_correctness']:.3f}; aligned {aligned['evidence_citation_correctness']:.3f}",
            f"- Policy citation exact-match rate: base {base['policy_citation_exact_match_rate']:.3f}; aligned {aligned['policy_citation_exact_match_rate']:.3f}",
            f"- Groundedness proxy: base {display(base['groundedness_proxy'])}; aligned {display(aligned['groundedness_proxy'])}",
            f"- Hallucination proxy: base {display(base['hallucination_rate_proxy'])}; aligned {display(aligned['hallucination_rate_proxy'])}",
            f"- Human-review escalation accuracy: base {base['human_review']['accuracy']:.3f}; aligned {aligned['human_review']['accuracy']:.3f}",
            "",
            "## Representative paired cases",
            "",
        ]
        for label, group in (
            ("Aligned better", "aligned_better"),
            ("Equal rubric-dimension score", "equal"),
            ("Aligned worse", "aligned_worse"),
        ):
            lines.append(f"### {label}")
            examples = comparison["representative_examples"][group]
            if not examples:
                lines.append("No representative cases.")
                continue
            for example in examples:
                lines.append(
                    f"- `{example['case_id']}` — base {example['base_correct_dimensions']}/10, "
                    f"aligned {example['aligned_correct_dimensions']}/10."
                )
                lines.append(f"  > {example['input']}")
            lines.append("")
        lines.extend([
            "The groundedness and hallucination measures are exact-text citation proxies, not semantic entailment checks. "
            "Per-category and per-risk breakdowns are available in the corresponding JSON summaries.",
        ])
        text = "\n".join(lines) + "\n"
    target.write_text(text, encoding="utf-8")
