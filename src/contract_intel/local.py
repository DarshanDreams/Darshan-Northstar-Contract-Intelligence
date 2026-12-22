"""Offline benchmark validation, evaluation, cost planning and dry run."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BENCHMARK_CATEGORIES = {
    "liability", "indemnity", "termination", "renewal", "confidentiality",
    "data_protection", "intellectual_property", "payment", "service_level",
    "warranties", "dispute_resolution", "audit", "subcontracting", "force_majeure",
    "ambiguity", "missing_information", "out_of_domain",
}
LABEL_LEAKAGE_PATTERNS = (
    re.compile(r"\b(?:expected|gold|correct|target)\s+(?:category|risk|label|answer)\b", re.IGNORECASE),
    re.compile(r"\b(?:category|risk|deviation)\s*(?:level\s*)?[:=]\s*(?:high|medium|low|uncertain|true|false)\b", re.IGNORECASE),
)
NEAR_DUPLICATE_JACCARD_THRESHOLD = 0.85


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_no} must contain a JSON object")
        rows.append(row)
    return rows


def validate_cases(cases: list[dict[str, Any]]) -> None:
    required = {"case_id", "input", "policy_ref", "category", "risk", "deviation", "obligation", "evidence", "reasoning_criteria"}
    seen: set[str] = set()
    for i, case in enumerate(cases, 1):
        missing = required - case.keys()
        if missing:
            raise ValueError(f"Case {i} missing fields: {', '.join(sorted(missing))}")
        cid = case["case_id"]
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"Case {i} has missing or duplicate case_id")
        seen.add(cid)
        if not isinstance(case["input"], str) or not case["input"].strip():
            raise ValueError(f"Case {cid} input must be non-empty text")
        if not isinstance(case["evidence"], list) or not isinstance(case["reasoning_criteria"], list):
            raise ValueError(f"Case {cid} evidence and reasoning_criteria must be arrays")
        if any(not isinstance(x, str) or not x.strip() for x in case["evidence"]):
            raise ValueError(f"Case {cid} evidence entries must be non-empty strings")


def validate_benchmark_splits(split_dir: str | Path = "data/benchmarks/v2") -> dict[str, Any]:
    """Validate the authored train/validation/held-out files and their policy citations."""
    root = Path(split_dir)
    split_names = ("alignment_train", "validation", "heldout")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != "model_01macpvr9rxjhcc2":
        raise ValueError("Benchmark manifest does not preserve the deployed aligned model ID")
    if manifest.get("base_model_id") != "meta-llama/Llama-3.2-3B-Instruct":
        raise ValueError("Benchmark manifest does not preserve the configured base model ID")
    corpus_manifest_path = root.parents[1] / "knowledge" / "manifest.json"
    validate_corpus(corpus_manifest_path)
    known_sections = {
        (document["document_id"], section)
        for document in json.loads(corpus_manifest_path.read_text(encoding="utf-8"))["documents"]
        for section in document["sections"]
    }
    documents = {
        document["document_id"]: (corpus_manifest_path.parent / document["path"]).read_text(encoding="utf-8")
        for document in json.loads(corpus_manifest_path.read_text(encoding="utf-8"))["documents"]
    }
    all_ids: set[str] = set()
    all_inputs: dict[str, str] = {}
    input_tokens: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    categories: dict[str, set[str]] = {}
    risks: dict[str, set[str]] = {}
    for split_name in split_names:
        cases = load_jsonl(root / f"{split_name}.jsonl")
        validate_cases(cases)
        counts[split_name] = len(cases)
        categories[split_name] = set()
        risks[split_name] = set()
        for case in cases:
            cid = case["case_id"]
            if cid in all_ids:
                raise ValueError(f"Duplicate case_id across benchmark splits: {cid}")
            all_ids.add(cid)
            if case.get("split") != split_name:
                raise ValueError(f"Case {cid} is in the wrong split file")
            for field in ("scenario_type", "obligation_status", "policy_evidence", "expected_explanation",
                          "recommended_language", "human_review", "confidence_band", "abstain"):
                if field not in case:
                    raise ValueError(f"Case {cid} missing enriched benchmark field: {field}")
            if not isinstance(case["expected_explanation"], str) or not case["expected_explanation"].strip():
                raise ValueError(f"Case {cid} has no expected explanation")
            if not isinstance(case["recommended_language"], str) or not case["recommended_language"].strip():
                raise ValueError(f"Case {cid} has no recommendation or abstention instruction")
            if not isinstance(case["human_review"], bool):
                raise ValueError(f"Case {cid} human_review must be boolean")
            if case["risk"] in {"high", "uncertain"} and not case["human_review"]:
                raise ValueError(f"High-risk or uncertain case {cid} must escalate for human review")
            if not isinstance(case["abstain"], bool) or case["abstain"] != (case["category"] == "out_of_domain"):
                raise ValueError(f"Case {cid} abstention label does not match its domain")
            if case["category"] not in BENCHMARK_CATEGORIES:
                raise ValueError(f"Case {cid} has an unknown category")
            if not isinstance(case["deviation"], bool):
                raise ValueError(f"Case {cid} deviation must be boolean")
            if not isinstance(case["obligation"], str) or not case["obligation"].strip():
                raise ValueError(f"Case {cid} obligation must be non-empty text")
            if case["obligation_status"] not in {"present", "partial", "missing", "ambiguous", "conflicting", "not_applicable"}:
                raise ValueError(f"Case {cid} has an unknown obligation status")
            if case["confidence_band"] not in {"high", "medium", "low"}:
                raise ValueError(f"Case {cid} has an unknown confidence band")
            if case["risk"] not in {"high", "medium", "low", "uncertain"}:
                raise ValueError(f"Case {cid} has an unknown risk level")
            normalized = " ".join(case["input"].casefold().split())
            if normalized in all_inputs:
                raise ValueError(f"Duplicate normalized clause in {cid} and {all_inputs[normalized]}")
            if any(pattern.search(case["input"]) for pattern in LABEL_LEAKAGE_PATTERNS):
                raise ValueError(f"Benchmark input {cid} contains an explicit expected-label marker")
            tokens = set(re.findall(r"\w+", case["input"].casefold()))
            for other_id, other_tokens in input_tokens.items():
                similarity = len(tokens & other_tokens) / max(1, len(tokens | other_tokens))
                if similarity >= NEAR_DUPLICATE_JACCARD_THRESHOLD:
                    raise ValueError(f"Near-duplicate benchmark inputs in {cid} and {other_id}")
            all_inputs[normalized] = cid
            input_tokens[cid] = tokens
            if any(span not in case["input"] for span in case["evidence"]):
                raise ValueError(f"Case {cid} has clause evidence that is not an exact input substring")
            citations = case["policy_evidence"]
            if not isinstance(citations, list):
                raise ValueError(f"Case {cid} policy_evidence must be a list")
            if case["category"] == "out_of_domain" and citations:
                raise ValueError(f"Out-of-domain case {cid} must not cite a contract policy rule")
            if case["category"] != "out_of_domain" and not citations:
                raise ValueError(f"In-scope case {cid} must cite at least one policy rule")
            for citation in citations:
                if not isinstance(citation, dict) or not {"document_id", "section_id", "quote"}.issubset(citation):
                    raise ValueError(f"Case {cid} has malformed policy evidence")
                document_id = citation["document_id"]
                section_id = citation["section_id"]
                quote = citation["quote"]
                if (document_id, section_id) not in known_sections:
                    raise ValueError(f"Case {cid} cites an unknown policy section")
                section_start = documents[document_id].find(f"## {section_id} ")
                if section_start < 0:
                    raise ValueError(f"Case {cid} cites a policy heading that is absent")
                section_end = documents[document_id].find("\n## ", section_start + 1)
                section_text = documents[document_id][section_start:] if section_end < 0 else documents[document_id][section_start:section_end]
                if not isinstance(quote, str) or quote not in section_text:
                    raise ValueError(f"Case {cid} policy quote is not exact source text")
            categories[split_name].add(case["category"])
            risks[split_name].add(case["risk"])
    declared_counts = manifest.get("split_counts", {})
    if declared_counts != counts or manifest.get("total_cases") != sum(counts.values()):
        raise ValueError("Benchmark split manifest does not match the data files")
    if sum(counts.values()) < 150:
        raise ValueError("Benchmark must contain at least 150 split cases")
    if not all(counts.values()):
        raise ValueError("Every benchmark split must be non-empty")
    if any(categories[split] != BENCHMARK_CATEGORIES for split in split_names):
        raise ValueError("Every split must cover all documented benchmark categories")
    legacy_path = root.parent / "heldout.jsonl"
    if legacy_path.exists():
        legacy_cases = load_jsonl(legacy_path)
        legacy_ids = {case["case_id"] for case in legacy_cases}
        if all_ids & legacy_ids:
            raise ValueError("New benchmark split overlaps the legacy case IDs")
        for case in legacy_cases:
            normalized = " ".join(case["input"].casefold().split())
            if normalized in all_inputs:
                raise ValueError(f"New benchmark case duplicates legacy input {case['case_id']}")
            legacy_tokens = set(re.findall(r"\w+", case["input"].casefold()))
            for new_id, new_tokens in input_tokens.items():
                similarity = len(legacy_tokens & new_tokens) / max(1, len(legacy_tokens | new_tokens))
                if similarity >= NEAR_DUPLICATE_JACCARD_THRESHOLD:
                    raise ValueError(f"New benchmark input {new_id} closely duplicates legacy case {case['case_id']}")
    return {
        "valid": True,
        "total_cases": sum(counts.values()),
        "split_counts": counts,
        "category_counts": {name: {label: sum(case["category"] == label for case in load_jsonl(root / f"{name}.jsonl")) for label in sorted(categories[name])} for name in split_names},
        "risk_counts": {name: {label: sum(case["risk"] == label for case in load_jsonl(root / f"{name}.jsonl")) for label in sorted(risks[name])} for name in split_names},
        "legacy_cases_kept_separate": legacy_path.exists(),
        "near_duplicate_threshold": NEAR_DUPLICATE_JACCARD_THRESHOLD,
        "near_duplicate_pairs": 0,
        "explicit_label_leakage_hits": 0,
    }


def classification_metrics(expected: list[str], predicted: list[str]) -> dict[str, Any]:
    if len(expected) != len(predicted) or not expected:
        raise ValueError("Expected and predicted labels must have equal nonzero length")
    labels = sorted(set(expected) | set(predicted))
    per_class = {}
    f1s = []
    correct = 0
    matrix = {a: {b: 0 for b in labels} for a in labels}
    for truth, pred in zip(expected, predicted):
        matrix[truth][pred] += 1
        correct += truth == pred
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(expected, predicted))
        fp = sum(t != label and p == label for t, p in zip(expected, predicted))
        fn = sum(t == label and p != label for t, p in zip(expected, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(t == label for t in expected)}
        f1s.append(f1)
    return {
        "accuracy": correct / len(expected),
        "macro_precision": sum(item["precision"] for item in per_class.values()) / len(per_class),
        "macro_recall": sum(item["recall"] for item in per_class.values()) / len(per_class),
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def estimate_cost(tokens: int, rate_per_million: float) -> float:
    if tokens < 0 or rate_per_million < 0:
        raise ValueError("Tokens and rate must be non-negative")
    return tokens * rate_per_million / 1_000_000


def validate_knowledge_files(paths: list[str | Path], *, max_file_bytes: int = 10 * 1024 * 1024,
                             max_total_bytes: int = 250 * 1024 * 1024) -> dict[str, Any]:
    """Local upload-readiness check based on user-reported dashboard limits only."""
    allowed={".md", ".txt", ".json", ".csv"}
    if not paths: raise ValueError("At least one knowledge file is required")
    files=[]; total=0
    for raw_path in paths:
        path=Path(raw_path)
        if not path.is_file(): raise ValueError(f"Knowledge file not found: {path.name}")
        size=path.stat().st_size
        if path.suffix.lower() not in allowed: raise ValueError(f"Unsupported knowledge file type: {path.suffix}")
        if size > max_file_bytes: raise ValueError(f"Knowledge file exceeds per-file size limit: {path.name}")
        total += size
        files.append({"name":path.name,"bytes":size,"extension":path.suffix.lower()})
    if total > max_total_bytes: raise ValueError("Knowledge files exceed total storage limit")
    return {"ready":True,"files":files,"total_bytes":total,"limits_source":"user-reported dashboard observation; not API-verified"}


def validate_corpus(manifest_path: str | Path) -> dict[str, Any]:
    manifest=json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    docs=manifest.get("documents") if isinstance(manifest,dict) else None
    if not isinstance(docs,list) or not docs: raise ValueError("Corpus manifest must contain a non-empty documents array")
    ids=set(); sections=set(); root=Path(manifest_path).parent
    for row in docs:
        for field in ("document_id","title","category","path","sections"):
            if field not in row: raise ValueError(f"Corpus manifest row missing {field}")
        if row["document_id"] in ids: raise ValueError("Duplicate corpus document_id")
        ids.add(row["document_id"])
        path=root/row["path"]
        if not path.is_file(): raise ValueError(f"Corpus document missing: {path.name}")
        text=path.read_text(encoding="utf-8")
        if f"Document ID: {row['document_id']}" not in text: raise ValueError(f"Document ID mismatch in {path.name}")
        found={line[3:].split()[0] for line in text.splitlines() if line.startswith("## ")}
        for section in row["sections"]:
            if section not in found: raise ValueError(f"Section {section} absent from {path.name}")
            sections.add((row["document_id"],section))
    return {"valid":True,"document_count":len(docs),"section_count":len(sections),"document_ids":sorted(ids)}


def validate_evidence_references(reference_path: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    corpus=validate_corpus(manifest_path); known=set(corpus["document_ids"])
    manifest=json.loads(Path(manifest_path).read_text(encoding="utf-8")); valid={(d["document_id"],s) for d in manifest["documents"] for s in d["sections"]}
    payload=json.loads(Path(reference_path).read_text(encoding="utf-8")); rows=payload.get("cases",[]); seen=set()
    for row in rows:
        cid=row.get("case_id")
        if not isinstance(cid,str) or cid in seen: raise ValueError("Evidence reference case IDs must be unique strings")
        seen.add(cid)
        for ref in row.get("expected_evidence_refs",[]):
            pair=(ref.get("document_id"),ref.get("section_id"))
            if pair[0] not in known or pair not in valid: raise ValueError(f"Unknown evidence document/section for {cid}")
    return {"valid":True,"case_count":len(rows),"reference_count":sum(len(r.get("expected_evidence_refs",[])) for r in rows)}


def exact_evidence_metrics(expected: list[str], predicted: list[str]) -> dict[str, Any]:
    """Exact normalized string matching only; does not measure semantic entailment."""
    norm=lambda x:" ".join(x.casefold().split())
    exp={norm(x) for x in expected}; pred={norm(x) for x in predicted}
    tp=len(exp & pred); precision=tp/len(pred) if pred else 0.0; recall=tp/len(exp) if exp else (1.0 if not pred else 0.0)
    return {"method":"exact_normalized_string_match","semantic_entailment_measured":False,"precision":precision,"recall":recall,
            "f1":(2*precision*recall/(precision+recall) if precision+recall else 0.0),"exact_set_match":exp==pred}


def obligation_metrics(expected: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> dict[str, Any]:
    """Field-level exact match for party, obligation, deadline and source evidence."""
    pred_by={r.get("case_id"):r for r in predicted if isinstance(r,dict)}
    fields=("party","obligation","deadline","source_evidence"); counts={f:{"correct":0,"total":0} for f in fields}
    for row in expected:
        target=row["expected"]; actual=pred_by.get(row["case_id"],{}).get("obligation",{})
        for field in fields:
            counts[field]["total"]+=1
            if field=="source_evidence":
                metric=exact_evidence_metrics(target.get(field,[]),actual.get(field,[]) if isinstance(actual,dict) else [])
                counts[field]["correct"]+=int(metric["exact_set_match"])
            else:
                counts[field]["correct"]+=int(str(target.get(field) or "").casefold().strip()==str(actual.get(field) or "").casefold().strip()) if isinstance(actual,dict) else 0
    for values in counts.values(): values["exact_match_rate"]=values["correct"]/values["total"] if values["total"] else None
    return {"method":"field_level_exact_match","fields":counts,"semantic_entailment_measured":False}


def validate_outputs(cases: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate structured model outputs and evaluate labels/evidence without generating predictions."""
    by_id = {row["case_id"]: row for row in cases}
    invalid, evidence_supported, ambiguous_correct, ood_correct = [], [], [], []
    latencies=[]; costs=[]
    required = {"case_id", "category", "risk", "deviation", "evidence", "abstain"}
    if len({c.get("case_id") for c in cases}) != len(cases):
        raise ValueError("Benchmark contains duplicate case IDs")
    seen_outputs: set[str] = set()
    for out in outputs:
        cid = out.get("case_id") if isinstance(out, dict) else None
        if not isinstance(out, dict) or not required.issubset(out) or cid not in by_id:
            invalid.append(cid or "<missing>")
            continue
        if (not isinstance(out["evidence"], list) or any(not isinstance(e, str) for e in out["evidence"])
                or not isinstance(out["deviation"], bool) or not isinstance(out["abstain"], bool)
                or not isinstance(out["category"], str) or not isinstance(out["risk"], str)
                or cid in seen_outputs):
            invalid.append(cid)
            continue
        seen_outputs.add(cid)
        if isinstance(out.get("latency_ms"),(int,float)) and out["latency_ms"] >= 0: latencies.append(float(out["latency_ms"]))
        if isinstance(out.get("cost"),(int,float)) and out["cost"] >= 0: costs.append(float(out["cost"]))
        case = by_id[cid]
        evidence_supported.append(exact_evidence_metrics(case["evidence"],out["evidence"])["exact_set_match"])
        if case["category"] in {"ambiguity", "missing_information"}:
            ambiguous_correct.append(bool(out["abstain"]) == True)
        if case["category"] == "out_of_domain":
            ood_correct.append(bool(out["abstain"]) == True)
    valid = [o for o in outputs if isinstance(o, dict) and o.get("case_id") in seen_outputs]
    if not valid:
        raise ValueError("No valid structured outputs supplied")
    subset_cases = [by_id[o["case_id"]] for o in valid]
    category = classification_metrics([c["category"] for c in subset_cases], [o["category"] for o in valid])
    risk = classification_metrics([c["risk"] for c in subset_cases], [o["risk"] for o in valid])
    return {"n_cases": len(cases), "n_outputs": len(outputs), "n_valid_outputs": len(valid),
            "evaluated_case_ids": sorted(seen_outputs),
            "structured_validity_rate": len(valid) / len(outputs) if outputs else 0.0,
            "invalid_case_ids": invalid, "category": category, "risk": risk,
            "per_category_precision_recall": {k: {"precision": v["precision"], "recall": v["recall"], "support": v["support"]} for k,v in category["per_class"].items()},
            "evidence_support_rate": sum(evidence_supported) / len(evidence_supported) if evidence_supported else None,
            "evidence_method":"exact normalized set match against benchmark evidence; semantic entailment is not measured",
            "ambiguous_abstention_accuracy": sum(ambiguous_correct) / len(ambiguous_correct) if ambiguous_correct else None,
            "out_of_domain_abstention_accuracy": sum(ood_correct) / len(ood_correct) if ood_correct else None,
            "mean_latency_ms":sum(latencies)/len(latencies) if latencies else None,
            "mean_cost_per_request":sum(costs)/len(costs) if costs else None,
            "latency_samples":len(latencies),"cost_samples":len(costs)}


def write_report(summary: dict[str, Any], json_path: str | Path, markdown_path: str | Path) -> None:
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Local Evaluation Report", "", "This report contains only metrics from explicitly supplied structured outputs. No model was run when output data is absent.", "",
             f"- Cases: {summary.get('n_cases', 0)}", f"- Outputs supplied: {summary.get('n_outputs', 0)}", f"- Structured validity: {summary.get('structured_validity_rate', 0):.3f}", ""]
    if "category" in summary:
        lines += ["## Category classification", "", f"- Accuracy: {summary['category']['accuracy']:.3f}", f"- Macro F1: {summary['category']['macro_f1']:.3f}", "", "| Category | Precision | Recall | Support |", "|---|---:|---:|---:|"]
        for name, metric in summary["per_category_precision_recall"].items():
            lines.append(f"| {name} | {metric['precision']:.3f} | {metric['recall']:.3f} | {metric['support']} |")
        lines += ["", f"- Evidence-support rate: {summary.get('evidence_support_rate')}", f"- Ambiguous/missing-information abstention accuracy: {summary.get('ambiguous_abstention_accuracy')}", f"- Out-of-domain abstention accuracy: {summary.get('out_of_domain_abstention_accuracy')}"]
    Path(markdown_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_model_file(cases_path: str | Path, outputs_path: str | Path) -> dict[str, Any]:
    cases=load_jsonl(cases_path); validate_cases(cases)
    outputs=load_jsonl(outputs_path)
    return validate_outputs(cases,outputs)


def compare_summaries(base: dict[str, Any], aligned: dict[str, Any]) -> dict[str, Any]:
    """Compare independently supplied outputs; missing model runs remain absent."""
    if "evaluated_case_ids" in base and "evaluated_case_ids" in aligned and base["evaluated_case_ids"] != aligned["evaluated_case_ids"]:
        raise ValueError("Base and aligned outputs must cover the same case IDs for a paired comparison")
    keys=("accuracy","macro_f1","evidence_support_rate","structured_validity_rate","mean_latency_ms","mean_cost_per_request")
    return {key:{"base":base.get(key),"aligned":aligned.get(key),
                 "difference":(aligned[key]-base[key]) if isinstance(base.get(key),(int,float)) and isinstance(aligned.get(key),(int,float)) else None}
            for key in keys}


def dry_run_plan(*, knowledge_files: int = 0, benchmark_cases: int = 0, alignment: bool = False, deployment: bool = False, inference_tokens: int = 0) -> dict[str, Any]:
    """Return a local-only plan. This function has no network/client dependency."""
    return {"mode": "dry_run", "network_requests": 0, "knowledge_files_planned": knowledge_files,
            "benchmark_cases_planned": benchmark_cases, "alignment_planned": alignment,
            "deployment_planned": deployment, "inference_tokens_planned": inference_tokens,
            "note": "No Nugen request was made; paid operations require a separate approved estimate."}
