"""Score supplied model outputs on the fresh held-out benchmark; never calls Nugen."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract_intel.evaluation import (
    compare_model_summaries,
    evaluate_model_file,
    write_comparison_report,
)


DEFAULT_OUTPUT_DIR = ROOT / "outputs"
HELDOUT = ROOT / "data" / "benchmarks" / "v2" / "heldout.jsonl"
BASE_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
ALIGNED_MODEL_ID = "model_01macpvr9rxjhcc2"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-results", type=Path, help="Complete base-model prediction JSONL")
    parser.add_argument("--aligned-results", type=Path, help="Complete aligned-model prediction JSONL")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if bool(args.base_results) != bool(args.aligned_results):
        parser.error("--base-results and --aligned-results must be supplied together")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "base_vs_aligned_evaluation.md"
    if args.base_results is None:
        write_comparison_report(None, None, report_path)
        print(f"Status: not run; report written to {report_path}")
        return 0

    policy_manifest = ROOT / "data" / "knowledge" / "manifest.json"
    base = evaluate_model_file(HELDOUT, args.base_results, policy_manifest=policy_manifest)
    aligned = evaluate_model_file(HELDOUT, args.aligned_results, policy_manifest=policy_manifest)
    comparison = compare_model_summaries(base, aligned)
    _write_json(args.output_dir / "base_model_v2_metrics.json", base)
    _write_json(args.output_dir / "aligned_model_v2_metrics.json", aligned)
    _write_json(args.output_dir / "base_vs_aligned_v2_comparison.json", {
        "benchmark": str(HELDOUT.relative_to(ROOT)),
        "models": {"base": BASE_MODEL_ID, "aligned": ALIGNED_MODEL_ID},
        "comparison": comparison,
    })
    write_comparison_report(base, aligned, report_path)
    print(f"Evaluated {comparison['n_cases']} paired held-out cases; reports written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
