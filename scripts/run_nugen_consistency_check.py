from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract_intel.local import load_jsonl
from src.nugen.client import NugenClient, NugenIntegrationError
from scripts.run_nugen_heldout_experiment import (
    ALIGNED_MODEL,
    BASE_MODEL,
    HELDOUT_PATH,
    MAX_OUTPUT_TOKENS,
    OUTPUT_DIR as HELDOUT_OUTPUT_DIR,
    POLICY_PATH,
    _policy_context,
    _prompt,
    load_policy_sections,
    parse_json_object,
    completion_text,
)


ROOT_OUTPUT_DIR = ROOT / "outputs" / "nugen_consistency_v1"
TRANSACTION_LOG = ROOT / "outputs" / "nugen_transactions.jsonl"
TEMPERATURE = 0.7
CONSISTENCY_CASES = 16
PREDICTION_FIELDS = (
    "category",
    "risk",
    "obligation_status",
    "human_review",
    "abstain",
    "evidence",
    "policy_evidence",
)


def select_consistency_cases(cases: list[dict[str, Any]], limit: int = CONSISTENCY_CASES) -> list[dict[str, Any]]:
    selected = []
    seen_scenarios = set()
    for case in cases:
        scenario = case.get("scenario_type")
        if scenario not in seen_scenarios:
            selected.append(case)
            seen_scenarios.add(scenario)
        if len(selected) == limit:
            return selected
    selected_ids = {case["case_id"] for case in selected}
    for case in cases:
        if case["case_id"] not in selected_ids:
            selected.append(case)
            selected_ids.add(case["case_id"])
        if len(selected) == limit:
            break
    return selected


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return load_jsonl(path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        stream.flush()


def _agreement(baseline: dict[str, Any], comparison: dict[str, Any]) -> dict[str, bool]:
    return {field: baseline.get(field) == comparison.get(field) for field in PREDICTION_FIELDS}


def _agreement_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if isinstance(row.get("agreement"), dict)]
    result: dict[str, Any] = {"n_selected": len(rows), "n_valid_comparisons": len(valid)}
    for field in PREDICTION_FIELDS:
        matching = sum(row["agreement"][field] for row in valid)
        result[f"{field}_agreement"] = matching / len(valid) if valid else None
    return result


def run_check() -> dict[str, Any]:
    cases = load_jsonl(HELDOUT_PATH)
    selected_cases = select_consistency_cases(cases)
    sections = load_policy_sections(POLICY_PATH)
    retrieval_rows = _read_jsonl(HELDOUT_OUTPUT_DIR / "retrieval.jsonl")
    retrieval_by_id = {row["case_id"]: row for row in retrieval_rows}
    if set(retrieval_by_id) != {case["case_id"] for case in cases}:
        raise ValueError("Held-out retrieval results do not cover the expected benchmark")

    client = NugenClient(transaction_log_path=TRANSACTION_LOG)
    model_rows: dict[str, list[dict[str, Any]]] = {}
    for model, slug in ((BASE_MODEL, "base"), (ALIGNED_MODEL, "aligned")):
        baseline_path = HELDOUT_OUTPUT_DIR / f"{slug}_predictions.jsonl"
        baseline_rows = _read_jsonl(baseline_path)
        baseline_by_id = {row["case_id"]: row for row in baseline_rows}
        if set(baseline_by_id) != {case["case_id"] for case in cases}:
            raise ValueError(f"{slug} baseline predictions do not cover all held-out cases")
        result_path = ROOT_OUTPUT_DIR / f"{slug}_consistency.jsonl"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text("", encoding="utf-8")
        rows = []
        for case in selected_cases:
            retrieval = retrieval_by_id[case["case_id"]]
            section_ids = retrieval.get("selected_section_ids", [])
            by_section_id = {section["section_id"]: section for section in sections}
            selected_sections = [by_section_id[item] for item in section_ids if item in by_section_id]
            if not selected_sections:
                selected_sections = sections
            messages = _prompt(case, _policy_context(
                selected_sections,
                [{"section_id": section["section_id"]} for section in selected_sections],
            ))
            try:
                response = client.infer(
                    model=model,
                    messages=messages,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    temperature=TEMPERATURE,
                    stream=False,
                    dry_run=False,
                    approved=True,
                    transaction_context={
                        "experiment": "northstar-heldout-consistency-v1",
                        "case_id": case["case_id"],
                        "split": "heldout",
                        "model_id": model,
                        "max_output_tokens": MAX_OUTPUT_TOKENS,
                        "temperature": TEMPERATURE,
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
                rows.append(row)
                _append_jsonl(result_path, row)
                break

            parsed = parse_json_object(completion_text(response))
            baseline = baseline_by_id[case["case_id"]]
            agreement = _agreement(baseline, parsed) if parsed is not None else None
            row = {
                "case_id": case["case_id"],
                "model_id": model,
                "status": "ok" if parsed is not None else "malformed_model_json",
                "response": client._redact(response),
                "parsed": client._redact(parsed),
                "agreement": agreement,
            }
            rows.append(row)
            _append_jsonl(result_path, row)
        model_rows[slug] = rows

    summary = {
        "benchmark": str(HELDOUT_PATH.relative_to(ROOT)),
        "selection": "first 16 held-out cases with distinct scenario_type values; labels are never sent to Nugen",
        "temperature_baseline": 0,
        "temperature_consistency": TEMPERATURE,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "planned_requests": CONSISTENCY_CASES * 2,
        "models": {slug: _agreement_summary(rows) for slug, rows in model_rows.items()},
    }
    ROOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT_OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure sampling sensitivity on diverse held-out clauses.")
    parser.add_argument("--execute", action="store_true", help="Send live Nugen calls; otherwise print the plan only.")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({
            "planned_requests": CONSISTENCY_CASES * 2,
            "models": [BASE_MODEL, ALIGNED_MODEL],
            "temperature": TEMPERATURE,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "live_execution": False,
        }, indent=2))
        return
    print(json.dumps(run_check(), indent=2))


if __name__ == "__main__":
    main()
