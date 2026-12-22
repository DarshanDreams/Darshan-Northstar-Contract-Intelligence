"""Project the authored training split into Nugen's documented prompt/answer fields."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "benchmarks" / "v2" / "alignment_train.jsonl"
OUTPUT = ROOT / "data" / "nugen" / "alignment_train_sft.jsonl"


def build_training_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case in cases:
        if case.get("split") != "alignment_train":
            raise ValueError(f"{case.get('case_id', 'unknown')} is not a training-split case")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("Training case IDs must be unique non-empty strings")
        seen.add(case_id)
        input_text = case.get("input")
        citations = case.get("policy_evidence")
        if not isinstance(input_text, str) or not input_text.strip():
            raise ValueError(f"{case_id} has no contract input")
        if not isinstance(citations, list):
            raise ValueError(f"{case_id} has malformed policy evidence")
        policy_context = []
        for citation in citations:
            if not isinstance(citation, dict) or not all(
                isinstance(citation.get(field), str) and citation[field].strip()
                for field in ("document_id", "section_id", "quote")
            ):
                raise ValueError(f"{case_id} has malformed policy evidence")
            policy_context.append(
                f"[{citation['document_id']} / {citation['section_id']}] {citation['quote']}"
            )
        prompt = (
            "Review the contract clause against the supplied fictional Northstar policy. "
            "This is decision support, not legal advice. Use only the clause and policy evidence. "
            "Return one JSON object with category, risk, deviation, explanation, evidence, "
            "policy_evidence, recommended_language, human_review, confidence_band, and abstain. "
            "Quote exact clause and policy text; do not infer missing contract terms.\n\n"
            "Policy evidence:\n"
            + ("\n".join(policy_context) if policy_context else "No applicable policy evidence was supplied.")
            + "\n\nContract clause:\n"
            + input_text
        )
        answer = {
            "category": case.get("category"),
            "risk": case.get("risk"),
            "deviation": case.get("deviation"),
            "explanation": case.get("expected_explanation"),
            "evidence": case.get("evidence"),
            "policy_evidence": citations,
            "recommended_language": case.get("recommended_language"),
            "human_review": case.get("human_review"),
            "confidence_band": case.get("confidence_band"),
            "abstain": case.get("abstain"),
        }
        if not isinstance(answer["explanation"], str) or not isinstance(answer["recommended_language"], str):
            raise ValueError(f"{case_id} is missing expected explanation or negotiation language")
        rows.append({
            "case_id": case_id,
            "split": "train",
            "prompt": prompt,
            "answer": json.dumps(answer, ensure_ascii=False, sort_keys=True),
        })
    if len({row["prompt"] for row in rows}) != len(rows):
        raise ValueError("Training prompts contain duplicates")
    return rows


def main() -> int:
    cases = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = build_training_rows(cases)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "rows": len(rows),
                      "bytes": OUTPUT.stat().st_size}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
