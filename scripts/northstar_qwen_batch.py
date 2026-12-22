from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "model_01maejpa3fhpe8wa"

OUTPUT_DIR = ROOT / "outputs" / "northstar_qwen_batch"
ATTEMPTS_PATH = OUTPUT_DIR / "attempts.jsonl"
TRANSACTION_LOG = ROOT / "outputs" / "nugen_transactions.jsonl"


def load_workload_module():
    """
    Load the existing workload script directly from its file path.
    This works even if the scripts folder is not a Python package.
    """
    source = ROOT / "scripts" / "northstar_500_workload_corrected.py"

    if not source.is_file():
        raise FileNotFoundError(
            f"Required workload script not found: {source}"
        )

    spec = importlib.util.spec_from_file_location(
        "northstar_workload_source",
        source
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load workload script: {source}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a checkpointed Northstar workload "
            "against the deployed Qwen model."
        )
    )

    parser.add_argument(
        "--total",
        type=int,
        default=500,
        help="Number of review scenarios to prepare (default: 500)."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Maximum new paid requests per run (maximum: 5)."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send live paid inference requests. Dry-run is the default."
    )

    parser.add_argument(
        "--confirm-paid-usage",
        action="store_true",
        help="Required together with --execute."
    )

    args = parser.parse_args()

    if args.total <= 0:
        parser.error("--total must be positive.")

    if not 1 <= args.batch_size <= 5:
        parser.error("--batch-size must be between 1 and 5.")

    if args.execute and not args.confirm_paid_usage:
        parser.error(
            "Live execution requires BOTH --execute "
            "and --confirm-paid-usage."
        )

    if args.confirm_paid_usage and not args.execute:
        parser.error(
            "--confirm-paid-usage has no effect without --execute."
        )

    # Load the original workload generator.
    workload = load_workload_module()

    # Override model and output paths for the Qwen run.
    workload.MODEL_ID = MODEL_ID
    workload.OUTPUT_DIR = OUTPUT_DIR
    workload.ATTEMPTS_PATH = ATTEMPTS_PATH
    workload.TRANSACTION_LOG = TRANSACTION_LOG

    # Forward arguments to the original workload script.
    forwarded = [
        "northstar_qwen_batch",
        "--total",
        str(args.total),
        "--batch-size",
        str(args.batch_size),
    ]

    if args.execute:
        forwarded.append("--execute")

    original_argv = sys.argv[:]

    try:
        sys.argv = forwarded
        workload.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()