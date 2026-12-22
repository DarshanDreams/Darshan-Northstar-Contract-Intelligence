"""Local cost preview and CSV ledger using Nugen's approximate INR price display."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from src.contract_intel.local import estimate_cost

RATES = {"training": 4617.0, "aligned_inference": 923.0, "general_inference": 462.0}

def preview(operation: str, model: str, token_volume: int, rate_key: str) -> dict[str, Any]:
    if rate_key not in RATES: raise ValueError("Unknown Nugen pricing rate category")
    return {"operation": operation, "model": model, "token_volume": token_volume, "rate_key": rate_key,
            "rate_inr_per_million_tokens_displayed_approximate": RATES[rate_key],
            "rate_source": "Nugen Platform Pricing UI; INR conversion approximate, billing processed in USD",
            "estimated_cost_inr": estimate_cost(token_volume, RATES[rate_key]), "requires_approval": True}

def append_ledger(entry: dict[str, Any], path: str | Path = "costs/usage_ledger.csv") -> None:
    target=Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    fields=["timestamp_utc","operation","model","token_volume","estimated_cost_inr","actual_cost_inr","notes"]
    record={k:entry.get(k,"") for k in fields}
    record["timestamp_utc"] = record["timestamp_utc"] or datetime.now(timezone.utc).isoformat()
    new=not target.exists()
    with target.open("a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields); 
        if new: writer.writeheader()
        writer.writerow(record)
