from __future__ import annotations

import argparse
import json
import math
import re
import sys
from json import JSONDecoder, JSONDecodeError
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract_intel.local import load_jsonl
from src.nugen.client import NugenClient, NugenIntegrationError


POLICY_PATH = ROOT / "data" / "knowledge" / "policies" / "fictional_policy.md"
HELDOUT_PATH = ROOT / "data" / "benchmarks" / "v2" / "heldout.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "nugen_heldout_v2"
TRANSACTION_LOG = ROOT / "outputs" / "nugen_transactions.jsonl"
ALIGNED_MODEL = "model_01macpvr9rxjhcc2"
BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
MAX_OUTPUT_TOKENS = 512
POLICY_HEADING = re.compile(r"(?m)^##\s+(ORG-001-S\d{2})\s+")


def load_policy_sections(path: Path = POLICY_PATH) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    headings = list(POLICY_HEADING.finditer(text))
    sections = []
    for index, match in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        sections.append({
            "document_id": "ORG-001",
            "section_id": match.group(1),
            "text": text[match.start():end].strip(),
        })
    if not sections:
        raise ValueError(f"No ORG-001 policy sections found in {path}")
    return sections


def parse_json_object(text: str) -> dict[str, Any] | None:
    decoder = JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def completion_text(response: Any) -> str:
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return ""


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("Embedding vectors must have equal, non-zero dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Embedding vectors must have non-zero magnitude")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def embedding_ranking(
    query_vector: list[float],
    document_vectors: list[list[float]],
    sections: list[dict[str, str]],
    top_n: int,
) -> list[dict[str, Any]]:
    ranked = [
        {
            "document_id": section["document_id"],
            "section_id": section["section_id"],
            "score": _cosine(query_vector, vector),
        }
        for section, vector in zip(sections, document_vectors)
    ]
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:top_n]


def _reranker_ranking(response: Any, sections: list[dict[str, str]]) -> list[dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get("results"), list):
        raise ValueError("Nugen reranker response omitted results")
    ranked = []
    for item in response["results"]:
        if not isinstance(item, dict):
            raise ValueError("Nugen reranker returned a malformed result")
        index = item.get("index")
        score = item.get("relevance_score")
        if (not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(sections)
                or not isinstance(score, (int, float)) or isinstance(score, bool)):
            raise ValueError("Nugen reranker returned invalid index or relevance_score")
        ranked.append({
            "document_id": sections[index]["document_id"],
            "section_id": sections[index]["section_id"],
            "score": float(score),
        })
    return ranked


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _policy_context(
    sections: list[dict[str, str]],
    ranked: list[dict[str, Any]],
) -> str:
    by_id = {section["section_id"]: section for section in sections}
    blocks = []
    seen = set()
    for item in ranked:
        section_id = item.get("section_id")
        section = by_id.get(section_id)
        if section is None or section_id in seen:
            continue
        seen.add(section_id)
        # Put canonical citation metadata outside the policy prose so the model
        # can copy identifiers exactly instead of guessing them.
        blocks.append(
            f'[SOURCE document_id="{section["document_id"]}" '
            f'section_id="{section["section_id"]}"]\n'
            f'{section["text"]}\n'
            f'[/SOURCE]'
        )
    return "\n\n".join(blocks)


def _prompt(case: dict[str, Any], policy_context: str) -> list[dict[str, str]]:
    system = """You are Northstar Contract Intelligence, a synthetic-policy decision-support tool, not legal counsel.

TASK
Analyze only the supplied contract clause and supplied synthetic policy excerpts. Do not use outside law, assumptions, or facts. Distinguish what the clause says from what the policy requires. Do not invent missing terms, facts, quotations, document identifiers, or section identifiers.

ALLOWED category values (choose exactly one):
ambiguity, audit, confidentiality, data_protection, dispute_resolution, force_majeure, indemnity, intellectual_property, liability, missing_information, out_of_domain, payment, renewal, service_level, subcontracting, termination, warranties.

ALLOWED risk values: high, medium, low, uncertain.
ALLOWED obligation_status values: present, partial, missing, ambiguous, conflicting, not_applicable.
ALLOWED confidence_band values: high, medium, low.

OUTPUT CONTRACT
Return exactly one valid JSON object and no Markdown or surrounding commentary. Include every field below:
{
  "category": "one allowed category",
  "risk": "high|medium|low|uncertain",
  "deviation": true,
  "obligation_status": "present|partial|missing|ambiguous|conflicting|not_applicable",
  "obligation": "string; use a concise explanation when no obligation applies",
  "evidence": ["exact verbatim span(s) from the supplied contract clause"],
  "policy_evidence": [
    {
      "document_id": "exact document_id from a SOURCE header",
      "section_id": "exact section_id from the same SOURCE header",
      "quote": "exact verbatim quote from that source section"
    }
  ],
  "explanation": "non-empty concise explanation grounded in the supplied clause and policy",
  "recommended_language": "non-empty suggested wording, or explain why no wording is recommended",
  "human_review": false,
  "confidence_band": "high|medium|low",
  "abstain": false
}

FIELD RULES
- deviation, human_review, and abstain must be JSON booleans: true or false, never strings.
- obligation, explanation, and recommended_language must be non-empty strings.
- evidence must be an array of strings. Every evidence string must be an exact contiguous span copied from the contract clause; do not return objects or paraphrases.
- policy_evidence must be an array of objects. Every object must copy document_id and section_id exactly from one supplied SOURCE header and quote exact text from that same section. Never invent IDs.
- If no policy excerpt supports a conclusion, return an empty policy_evidence array and explain the evidence gap.
- If the clause is out of scope, use category "out_of_domain", risk "uncertain", obligation_status "not_applicable", empty evidence and policy_evidence arrays, human_review true, and abstain true. Still provide non-empty obligation, explanation, and recommended_language strings.
- If evidence is insufficient or materially ambiguous, use risk "uncertain", human_review true, and abstain true.
- Do not claim a policy deviation merely because a clause is silent unless the supplied policy establishes the relevant requirement.
- Do not describe this output as legal advice."""
    user = (
        f"CASE: {case['case_id']}\n\n"
        f"CONTRACT CLAUSE:\n{case['input']}\n\n"
        f"SYNTHETIC POLICY EXCERPTS:\n{policy_context}\n\n"
        "Assess the clause and return the required JSON."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _retrieval_metrics(cases: list[dict[str, Any]], rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    by_id = {row["case_id"]: row for row in rows}
    in_domain = [case for case in cases if case["policy_ref"] != "none"]
    top1 = []
    top3 = []
    for case in in_domain:
        ranked = by_id[case["case_id"]].get(field, [])
        target = case["policy_ref"]
        top1.append(bool(ranked and ranked[0]["section_id"] == target))
        top3.append(any(item["section_id"] == target for item in ranked[:3]))
    return {
        "in_domain_cases": len(in_domain),
        "top1_accuracy": sum(top1) / len(top1) if top1 else None,
        "top3_recall": sum(top3) / len(top3) if top3 else None,
        "out_of_domain_cases": sum(case["policy_ref"] == "none" for case in cases),
        "note": "The benchmark's policy_ref is used only for offline scoring, not included in any Nugen request.",
    }


def _embed_policy_and_cases(
    client: NugenClient,
    sections: list[dict[str, str]],
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], str | None]:
    texts = [section["text"] for section in sections] + [case["input"] for case in cases]
    try:
        response = client.embed(
            model=ALIGNED_MODEL,
            input=texts,
            dry_run=False,
            approved=True,
            transaction_context={
                "experiment": "northstar-heldout-v2",
                "split": "heldout",
                "model_id": ALIGNED_MODEL,
                "case_ids": [case["case_id"] for case in cases],
                "policy_section_count": len(sections),
            },
        )
    except NugenIntegrationError as exc:
        return [], {}, f"{type(exc).__name__}: {exc}"
    data = response.get("data") if isinstance(response, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        return [], {}, "Embedding response did not contain one vector per input"
    indexed: dict[int, list[float]] = {}
    for item in data:
        if not isinstance(item, dict):
            return [], {}, "Embedding response contained a malformed item"
        index = item.get("index")
        vector = item.get("embedding")
        if (not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(texts)
                or not isinstance(vector, list)
                or not vector
                or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in vector)):
            return [], {}, "Embedding response contained an invalid index or vector"
        indexed[index] = [float(value) for value in vector]
    if set(indexed) != set(range(len(texts))):
        return [], {}, "Embedding response omitted one or more input vectors"
    document_vectors = [indexed[index] for index in range(len(sections))]
    results = []
    by_case: dict[str, list[dict[str, Any]]] = {}
    for offset, case in enumerate(cases, start=len(sections)):
        ranked = embedding_ranking(indexed[offset], document_vectors, sections, top_n=5)
        by_case[case["case_id"]] = ranked
        results.append({
            "case_id": case["case_id"],
            "expected_section_offline_only": case["policy_ref"],
            "embedding_ranking": ranked,
        })
    return results, by_case, None


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        stream.flush()


def _load_jsonl_map(path: Path, key: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get(key), str):
                rows[row[key]] = row
    return rows


def run_experiment() -> dict[str, Any]:
    cases = load_jsonl(HELDOUT_PATH)
    sections = load_policy_sections()
    client = NugenClient(transaction_log_path=TRANSACTION_LOG)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Persist the embedding response locally. A completed embedding call is never
    # repeated just because a later reranker or inference request fails.
    embedding_cache_path = OUTPUT_DIR / "embedding_cache.json"
    embedding_rows: list[dict[str, Any]] = []
    embedding_by_case: dict[str, list[dict[str, Any]]] = {}
    embedding_error: str | None = None
    if embedding_cache_path.exists():
        try:
            cache = json.loads(embedding_cache_path.read_text(encoding="utf-8"))
            if cache.get("case_ids") == [case["case_id"] for case in cases]:
                embedding_rows = cache["embedding_rows"]
                embedding_by_case = cache["embedding_by_case"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            embedding_rows, embedding_by_case = [], {}
    if not embedding_by_case:
        embedding_rows, embedding_by_case, embedding_error = _embed_policy_and_cases(client, sections, cases)
        if embedding_by_case:
            embedding_cache_path.write_text(json.dumps({
                "case_ids": [case["case_id"] for case in cases],
                "embedding_rows": embedding_rows,
                "embedding_by_case": embedding_by_case,
            }, ensure_ascii=True), encoding="utf-8")

    retrieval_checkpoint = OUTPUT_DIR / "reranker_checkpoint.jsonl"
    reranker_cache = _load_jsonl_map(retrieval_checkpoint, "case_id")
    retrieval_rows: list[dict[str, Any]] = []
    if embedding_error:
        retrieval_rows = [
            {
                "case_id": case["case_id"],
                "expected_section_offline_only": case["policy_ref"],
                "embedding_ranking": [],
                "reranker_ranking": [],
                "selected_section_ids": [section["section_id"] for section in sections],
            }
            for case in cases
        ]
    else:
        for case in cases:
            case_id = case["case_id"]
            fallback = embedding_by_case.get(case_id, [])
            cached = reranker_cache.get(case_id)
            if cached and cached.get("status") == "ok":
                ranked = cached.get("reranker_ranking", [])
            else:
                ranked = []
                try:
                    response = client.rerank(
                        model=ALIGNED_MODEL,
                        query=case["input"],
                        documents=[section["text"] for section in sections],
                        method="fast",
                        top_n=5,
                        dry_run=False,
                        approved=True,
                        transaction_context={
                            "experiment": "northstar-heldout-v2",
                            "case_id": case_id,
                            "split": "heldout",
                            "model_id": ALIGNED_MODEL,
                        },
                    )
                    ranked = _reranker_ranking(response, sections)
                    _append_jsonl(retrieval_checkpoint, {
                        "case_id": case_id, "status": "ok", "reranker_ranking": ranked
                    })
                except (NugenIntegrationError, ValueError) as exc:
                    # Record failure for diagnosis; a later rerun may retry it.
                    _append_jsonl(retrieval_checkpoint, {
                        "case_id": case_id, "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}"
                    })
            selected = ranked if ranked else fallback
            retrieval_rows.append({
                "case_id": case_id,
                "expected_section_offline_only": case["policy_ref"],
                "embedding_ranking": fallback,
                "reranker_ranking": ranked,
                "selected_section_ids": [item["section_id"] for item in selected[:3]]
                    if selected else [section["section_id"] for section in sections],
            })

    retrieval_by_id = {row["case_id"]: row for row in retrieval_rows}
    run_summary: dict[str, Any] = {
        "benchmark": str(HELDOUT_PATH.relative_to(ROOT)),
        "cases": len(cases),
        "policy_sections": len(sections),
        "models": [BASE_MODEL, ALIGNED_MODEL],
        "max_output_tokens_per_inference": MAX_OUTPUT_TOKENS,
        "embedding_model": ALIGNED_MODEL,
        "reranker_method": "fast",
        "embedding_requests_planned": 1,
        "reranker_requests_planned": len(cases),
        "planned_inference_requests": len(cases) * 2,
        "embedding_error": embedding_error,
        "embedding_metrics": _retrieval_metrics(cases, retrieval_rows, "embedding_ranking"),
        "reranker_metrics": _retrieval_metrics(cases, retrieval_rows, "reranker_ranking"),
        "checkpointing": True,
    }
    _write_jsonl(OUTPUT_DIR / "retrieval.jsonl", retrieval_rows)
    (OUTPUT_DIR / "retrieval_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    if embedding_rows:
        _write_jsonl(OUTPUT_DIR / "embedding_case_rankings.jsonl", embedding_rows)

    prediction_paths: dict[str, Path] = {}
    for model in (BASE_MODEL, ALIGNED_MODEL):
        slug = "base" if model == BASE_MODEL else "aligned"
        attempts_path = OUTPUT_DIR / f"{slug}_attempts.jsonl"
        attempts_by_case = _load_jsonl_map(attempts_path, "case_id")
        predictions: list[dict[str, Any]] = []
        for case in cases:
            case_id = case["case_id"]
            cached = attempts_by_case.get(case_id)
            if cached and cached.get("status") == "ok" and isinstance(cached.get("parsed"), dict):
                parsed = cached["parsed"]
            else:
                selected_ids = retrieval_by_id[case_id]["selected_section_ids"]
                by_section_id = {item["section_id"]: item for item in sections}
                selected = [by_section_id[sid] for sid in selected_ids if sid in by_section_id]
                if not selected:
                    selected = sections
                messages = _prompt(case, _policy_context(selected, selected))
                context = {
                    "experiment": "northstar-heldout-v2",
                    "case_id": case_id,
                    "split": "heldout",
                    "model_id": model,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                }
                try:
                    response = client.infer(
                        model=model,
                        messages=messages,
                        max_tokens=MAX_OUTPUT_TOKENS,
                        temperature=0,
                        stream=False,
                        dry_run=False,
                        approved=True,
                        transaction_context=context,
                    )
                except NugenIntegrationError as exc:
                    _append_jsonl(attempts_path, {
                        "case_id": case_id, "model_id": model, "status": "request_failed",
                        "error_category": exc.error_category, "status_code": exc.status_code,
                    })
                    continue
                response_text = completion_text(response)
                parsed = parse_json_object(response_text)
                _append_jsonl(attempts_path, {
                    "case_id": case_id, "model_id": model,
                    "status": "ok" if parsed is not None else "malformed_model_json",
                    "response": client._redact(response),
                    "parsed": client._redact(parsed),
                })
                if parsed is None:
                    continue
            prediction = client._redact(parsed)
            prediction["case_id"] = case_id
            predictions.append(prediction)

        if len(predictions) == len(cases):
            path = OUTPUT_DIR / f"{slug}_predictions.jsonl"
            _write_jsonl(path, predictions)
            prediction_paths[slug] = path
        run_summary[f"{slug}_completed_responses"] = len(predictions)
        run_summary[f"{slug}_attempted_requests"] = len(attempts_by_case)

    run_summary["prediction_files"] = {key: str(value.relative_to(ROOT)) for key, value in prediction_paths.items()}
    run_summary["inference_requests_recorded"] = sum(
        run_summary.get(f"{slug}_attempted_requests", 0) for slug in ("base", "aligned")
    )
    (OUTPUT_DIR / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return run_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the authorized Nugen held-out policy retrieval and inference experiment.")
    parser.add_argument("--execute", action="store_true", help="Execute live Nugen requests; without this, print the plan only.")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({
            "planned_embedding_requests": 1,
            "planned_reranker_requests": 48,
            "planned_inference_requests": 96,
            "reranker_method": "fast",
            "models": [BASE_MODEL, ALIGNED_MODEL],
            "max_output_tokens_per_inference": MAX_OUTPUT_TOKENS,
            "benchmark": str(HELDOUT_PATH.relative_to(ROOT)),
            "live_execution": False,
        }, indent=2))
        return
    print(json.dumps(run_experiment(), indent=2))


if __name__ == "__main__":
    main()
