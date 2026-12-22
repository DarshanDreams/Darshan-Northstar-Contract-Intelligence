from __future__ import annotations

import argparse
import json

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_nugen_consistency_check import select_consistency_cases
from scripts.run_nugen_heldout_experiment import (
    ROOT,
    ALIGNED_MODEL,
    HELDOUT_PATH,
    MAX_OUTPUT_TOKENS,
    OUTPUT_DIR as HELDOUT_OUTPUT_DIR,
    POLICY_PATH,
    _policy_context,
    _prompt,
    completion_text,
    load_policy_sections,
    parse_json_object,
)
from scripts.run_nugen_rerank_ablation import (
    OUTPUT_DIR,
    TRANSACTION_LOG,
    _score_predictions,
)
from src.contract_intel.local import load_jsonl
from src.nugen.client import NugenClient, NugenIntegrationError


def read_rows(path):
    return load_jsonl(path) if path.exists() else []


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")
        f.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    cases = load_jsonl(HELDOUT_PATH)
    selected = select_consistency_cases(cases, limit=16)
    sections = load_policy_sections(POLICY_PATH)

    rerank_path = OUTPUT_DIR / "fast_reranking.jsonl"
    base_path = OUTPUT_DIR / "base_predictions.jsonl"
    aligned_path = OUTPUT_DIR / "aligned_predictions.jsonl"

    rerank_rows = read_rows(rerank_path)
    base_rows = read_rows(base_path)
    existing_aligned = read_rows(aligned_path)

    rerank_by_id = {
        r["case_id"]: r for r in rerank_rows
        if isinstance(r.get("fast_ranking"), list)
    }
    base_by_id = {
        r["case_id"]: r for r in base_rows
        if r.get("status") == "ok" and isinstance(r.get("parsed"), dict)
    }
    aligned_by_id = {
        r["case_id"]: r for r in existing_aligned
        if r.get("status") == "ok" and isinstance(r.get("parsed"), dict)
    }

    selected_ids = {c["case_id"] for c in selected}

    if len(rerank_by_id) != len(cases):
        raise ValueError("Fast reranker results are incomplete; refusing new calls.")
    if not selected_ids.issubset(base_by_id):
        raise ValueError("Base-model reranker predictions are incomplete; refusing new calls.")

    missing = [c for c in selected if c["case_id"] not in aligned_by_id]

    print(json.dumps({
        "heldout_cases": len(cases),
        "reranker_results_reused": len(rerank_by_id),
        "base_generations_reused": len(selected_ids),
        "aligned_generations_already_saved": len(selected_ids) - len(missing),
        "aligned_generations_remaining": len(missing),
        "live_execution": args.execute,
    }, indent=2))

    if not args.execute:
        return

    client = NugenClient(transaction_log_path=TRANSACTION_LOG)
    section_by_id = {s["section_id"]: s for s in sections}

    for case in missing:
        case_id = case["case_id"]
        ranking = rerank_by_id[case_id]["fast_ranking"]
        retrieved = [
            section_by_id[item["section_id"]]
            for item in ranking[:3]
            if item["section_id"] in section_by_id
        ]
        if not retrieved:
            raise ValueError(f"No retrieved policy sections for {case_id}")

        messages = _prompt(
            case,
            _policy_context(
                retrieved,
                [{"section_id": s["section_id"]} for s in retrieved],
            ),
        )

        try:
            response = client.infer(
                model=ALIGNED_MODEL,
                messages=messages,
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=0,
                stream=False,
                dry_run=False,
                approved=True,
                transaction_context={
                    "experiment": "northstar-fast-rerank-ablation-v1",
                    "case_id": case_id,
                    "split": "heldout",
                    "model_id": ALIGNED_MODEL,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "retrieval": "fast-reranker-top3",
                    "recovery": "resume-aligned-only",
                },
            )
        except NugenIntegrationError as exc:
            append_row(aligned_path, {
                "case_id": case_id,
                "model_id": ALIGNED_MODEL,
                "status": "request_failed",
                "error_category": exc.error_category,
                "status_code": exc.status_code,
            })
            print(f"FAILED {case_id}: {exc.error_category}")
            break

        parsed = parse_json_object(completion_text(response))
        if parsed is not None:
            parsed["case_id"] = case_id

        row = {
            "case_id": case_id,
            "model_id": ALIGNED_MODEL,
            "status": "ok" if parsed is not None else "malformed_model_json",
            "parsed": client._redact(parsed),
            "response": client._redact(response),
            "baseline_prediction": base_by_id[case_id],
        }
        append_row(aligned_path, row)

        if row["status"] == "ok":
            aligned_by_id[case_id] = row

        print(f"{row['status'].upper()} {case_id}")

    aligned_predictions = [
        aligned_by_id[c["case_id"]]["parsed"]
        for c in selected
        if c["case_id"] in aligned_by_id
    ]
    base_predictions = [
        base_by_id[c["case_id"]]["parsed"]
        for c in selected
    ]

    summary = {
        "experiment": "northstar-fast-rerank-ablation-v1",
        "selection": "first 16 distinct held-out scenarios",
        "aligned_completed": len(aligned_predictions),
        "base_completed": len(base_predictions),
        "aligned_fast_reranker_context": _score_predictions(
            selected, aligned_predictions
        ),
        "base_fast_reranker_context": _score_predictions(
            selected, base_predictions
        ),
        "comparison_complete": len(aligned_predictions) == len(selected),
    }

    (OUTPUT_DIR / "recovery_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

