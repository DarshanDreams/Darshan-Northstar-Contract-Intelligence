from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract_intel.evaluation import score_outputs
from src.contract_intel.local import load_jsonl
from src.nugen.client import NugenClient, NugenIntegrationError
from scripts.run_nugen_consistency_check import select_consistency_cases
from scripts.run_nugen_heldout_experiment import (
    ALIGNED_MODEL,
    BASE_MODEL,
    HELDOUT_PATH,
    MAX_OUTPUT_TOKENS,
    OUTPUT_DIR as HELDOUT_OUTPUT_DIR,
    POLICY_PATH,
    _policy_context,
    _prompt,
    _reranker_ranking,
    _write_jsonl,
    completion_text,
    load_policy_sections,
    parse_json_object,
)


OUTPUT_DIR = ROOT / "outputs" / "nugen_rerank_ablation_v1"
TRANSACTION_LOG = ROOT / "outputs" / "nugen_transactions.jsonl"
TOP_N = 5
GENERATION_CASES = 16
MODELS = ((BASE_MODEL, "base"), (ALIGNED_MODEL, "aligned"))


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        stream.flush()


def _retrieval_metrics(
    cases: list[dict[str, Any]],
    fast_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    fast_by_id = {row["case_id"]: row for row in fast_rows}
    embedding_by_id = {row["case_id"]: row for row in embedding_rows}
    in_domain = [case for case in cases if case["policy_ref"] != "none"]
    result: dict[str, Any] = {"in_domain_cases": len(in_domain)}
    for label, rows in (("fast", fast_by_id), ("embedding", embedding_by_id)):
        top1 = []
        top3 = []
        for case in in_domain:
            ranking = rows[case["case_id"]].get(f"{label}_ranking", [])
            target = case["policy_ref"]
            top1.append(bool(ranking and ranking[0]["section_id"] == target))
            top3.append(any(item["section_id"] == target for item in ranking[:3]))
        result[f"{label}_top1_accuracy"] = sum(top1) / len(top1) if top1 else None
        result[f"{label}_top3_recall"] = sum(top3) / len(top3) if top3 else None
    result["out_of_domain_cases"] = sum(case["policy_ref"] == "none" for case in cases)
    return result


def _score_predictions(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    try:
        summary = score_outputs(cases, predictions)
    except ValueError as exc:
        return {"status": "not_scored", "reason": str(exc)}
    return {
        "status": "scored",
        "n_cases": summary["n_cases"],
        "category_accuracy": summary["category"]["accuracy"],
        "risk_accuracy": summary["risk"]["accuracy"],
        "deviation_accuracy": summary["deviation"]["accuracy"],
        "evidence_exact_match_rate": summary["evidence_citation_correctness"],
        "policy_citation_exact_match_rate": summary["policy_citation_exact_match_rate"],
        "groundedness_proxy": summary["groundedness_proxy"],
        "hallucination_rate_proxy": summary["hallucination_rate_proxy"],
        "human_review_accuracy": summary["human_review"]["accuracy"],
    }


def run_ablation() -> dict[str, Any]:
    cases = load_jsonl(HELDOUT_PATH)
    sections = load_policy_sections(POLICY_PATH)
    client = NugenClient(transaction_log_path=TRANSACTION_LOG)
    embedding_rows = load_jsonl(HELDOUT_OUTPUT_DIR / "retrieval.jsonl")
    if {row["case_id"] for row in embedding_rows} != {case["case_id"] for case in cases}:
        raise ValueError("Embedding retrieval baseline does not cover the held-out benchmark")

    retrieval_path = OUTPUT_DIR / "fast_reranking.jsonl"
    retrieval_path.parent.mkdir(parents=True, exist_ok=True)
    retrieval_path.write_text("", encoding="utf-8")
    fast_rows = []
    request_error = None
    for case in cases:
        try:
            response = client.rerank(
                model=ALIGNED_MODEL,
                query=case["input"],
                documents=[section["text"] for section in sections],
                method="fast",
                top_n=TOP_N,
                dry_run=False,
                approved=True,
                transaction_context={
                    "experiment": "northstar-fast-rerank-ablation-v1",
                    "case_id": case["case_id"],
                    "split": "heldout",
                    "model_id": ALIGNED_MODEL,
                    "method": "fast",
                    "top_n": TOP_N,
                },
            )
        except NugenIntegrationError as exc:
            request_error = {
                "case_id": case["case_id"],
                "status_code": exc.status_code,
                "error_category": exc.error_category,
            }
            _append_jsonl(retrieval_path, {
                "case_id": case["case_id"],
                "status": "request_failed",
                "error": request_error,
            })
            break
        try:
            ranking = _reranker_ranking(response, sections)
        except ValueError as exc:
            request_error = {
                "case_id": case["case_id"],
                "error_category": "invalid_response",
                "message": str(exc),
            }
            _append_jsonl(retrieval_path, {
                "case_id": case["case_id"],
                "status": "invalid_response",
                "error": request_error,
            })
            break
        row = {
            "case_id": case["case_id"],
            "expected_section_offline_only": case["policy_ref"],
            "fast_ranking": ranking,
            "response": client._redact(response),
        }
        fast_rows.append(row)
        _append_jsonl(retrieval_path, row)

    summary: dict[str, Any] = {
        "benchmark": str(HELDOUT_PATH.relative_to(ROOT)),
        "planned_reranker_requests": len(cases),
        "completed_reranker_requests": len(fast_rows),
        "reranker_method": "fast",
        "top_n": TOP_N,
        "reranker_error": request_error,
        "retrieval_metrics": (
            _retrieval_metrics(cases, fast_rows, embedding_rows)
            if len(fast_rows) == len(cases) else None
        ),
        "generation_cases": 0,
        "models": {},
    }
    if len(fast_rows) != len(cases):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    by_id = {row["case_id"]: row for row in fast_rows}
    selected_cases = select_consistency_cases(cases, limit=GENERATION_CASES)
    prediction_rows: dict[str, list[dict[str, Any]]] = {}
    for model, slug in MODELS:
        baseline_path = HELDOUT_OUTPUT_DIR / f"{slug}_predictions.jsonl"
        baseline_rows = load_jsonl(baseline_path)
        baseline_by_id = {row["case_id"]: row for row in baseline_rows}
        if set(baseline_by_id) != {case["case_id"] for case in cases}:
            raise ValueError(f"{slug} embedding-context baseline is incomplete")
        result_path = OUTPUT_DIR / f"{slug}_predictions.jsonl"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text("", encoding="utf-8")
        generated = []
        for case in selected_cases:
            ranking = by_id[case["case_id"]]["fast_ranking"]
            context_by_id = {section["section_id"]: section for section in sections}
            retrieved = [context_by_id[item["section_id"]] for item in ranking[:3]]
            messages = _prompt(case, _policy_context(
                retrieved,
                [{"section_id": item["section_id"]} for item in retrieved],
            ))
            try:
                response = client.infer(
                    model=model,
                    messages=messages,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    temperature=0,
                    stream=False,
                    dry_run=False,
                    approved=True,
                    transaction_context={
                        "experiment": "northstar-fast-rerank-ablation-v1",
                        "case_id": case["case_id"],
                        "split": "heldout",
                        "model_id": model,
                        "max_output_tokens": MAX_OUTPUT_TOKENS,
                        "retrieval": "fast-reranker-top3",
                    },
                )
            except NugenIntegrationError as exc:
                row = {
                    "case_id": case["case_id"],
                    "model_id": model,
                    "status": "request_failed",
                    "error_category": exc.error_category,
                    "status_code": exc.status_code,
                }
                _append_jsonl(result_path, row)
                break
            parsed = parse_json_object(completion_text(response))
            if parsed is not None:
                parsed["case_id"] = case["case_id"]
            row = {
                "case_id": case["case_id"],
                "model_id": model,
                "status": "ok" if parsed is not None else "malformed_model_json",
                "parsed": client._redact(parsed),
                "response": client._redact(response),
                "baseline_prediction": baseline_by_id[case["case_id"]],
            }
            generated.append(row)
            _append_jsonl(result_path, row)
        prediction_rows[slug] = generated
        baseline_subset = [baseline_by_id[case["case_id"]] for case in selected_cases]
        valid_predictions = [row["parsed"] for row in generated if isinstance(row.get("parsed"), dict)]
        summary["models"][slug] = {
            "completed": len(generated),
            "baseline_embedding_context": _score_predictions(selected_cases, baseline_subset),
            "fast_reranker_context": _score_predictions(selected_cases, valid_predictions),
        }
    summary["generation_cases"] = len(selected_cases)
    summary["planned_generation_requests"] = len(selected_cases) * len(MODELS)
    summary["completed_generation_requests"] = sum(len(rows) for rows in prediction_rows.values())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare documented fast reranking with embedding retrieval.")
    parser.add_argument("--execute", action="store_true", help="Send live Nugen calls; otherwise print the plan only.")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({
            "planned_reranker_requests": 48,
            "planned_generation_requests": GENERATION_CASES * len(MODELS),
            "reranker_method": "fast",
            "generation_max_output_tokens": MAX_OUTPUT_TOKENS,
            "live_execution": False,
        }, indent=2))
        return
    print(json.dumps(run_ablation(), indent=2))


if __name__ == "__main__":
    main()
