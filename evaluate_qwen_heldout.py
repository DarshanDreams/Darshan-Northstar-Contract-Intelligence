import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "data" / "benchmarks" / "v2" / "heldout.jsonl"
MODEL_ID = "model_01maejpa3fhpe8wa"
API_URL = "https://api.nugen.in/api/v3/inference/chat/completions"
OUT = ROOT / "outputs" / "qwen_heldout_evaluation_v2"

RISK_VALUES = {"high", "medium", "low", "uncertain"}
OBLIGATION_VALUES = {"present", "missing", "conflicting", "not_applicable"}
CATEGORY_VALUES = {
    "liability", "indemnity", "termination", "renewal", "confidentiality",
    "data_protection", "intellectual_property", "payment", "service_level",
    "warranties", "dispute_resolution", "audit", "subcontracting",
    "force_majeure", "ambiguity", "missing_information", "out_of_domain",
}
REQUIRED_KEYS = {
    "category", "risk", "deviation", "obligation_status", "obligation",
    "explanation", "evidence", "policy_evidence", "recommended_language",
    "human_review", "confidence_band", "abstain",
}
SCORED_FIELDS = [
    "category", "risk", "deviation", "obligation_status",
    "human_review", "abstain",
]


def load_api_key():
    key = os.environ.get("NUGEN_API_KEY")
    if key:
        return key
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if re.match(r"^\s*NUGEN_API_KEY\s*=", line):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("NUGEN_API_KEY not found in environment or .env")


def find_policy_file():
    candidates = [
        ROOT / "fictional_policy.md",
        ROOT / "data" / "fictional_policy.md",
        ROOT / "data" / "nugen" / "fictional_policy.md",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = [
        p for p in ROOT.rglob("fictional_policy.md")
        if ".venv" not in str(p) and "site-packages" not in str(p)
    ]
    if matches:
        return matches[0]
    raise FileNotFoundError("Could not find fictional_policy.md")


def load_cases():
    if not BENCHMARK.exists():
        raise FileNotFoundError(f"Benchmark not found: {BENCHMARK}")
    return [
        json.loads(line)
        for line in BENCHMARK.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_section(policy_text, section_id):
    """Extract a section by exact ORG-001-Sxx heading ID."""
    if not section_id or section_id.lower() in {"none", "null", "n/a"}:
        return ""
    lines = policy_text.splitlines()
    heading_re = re.compile(
        rf"^\s{{0,3}}#{{1,6}}\s+{re.escape(section_id)}(?:\s|$)",
        re.IGNORECASE,
    )
    start = next((i for i, line in enumerate(lines) if heading_re.match(line)), None)
    if start is None:
        return ""
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if re.match(r"^\s{0,3}#{1,6}\s+", lines[i]):
            end = i
            break
    return "\n".join(lines[start:end]).strip()


def parse_json_response(content):
    if isinstance(content, dict):
        return content
    text = str(content).strip()
    # Permit a single conventional Markdown JSON fence, but no prose extraction.
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Response JSON root must be an object")
    return parsed


def validate_schema(obj, expected_section):
    errors = []
    missing = REQUIRED_KEYS - set(obj)
    extra = set(obj) - REQUIRED_KEYS
    if missing:
        errors.append("missing keys: " + ", ".join(sorted(missing)))
    if extra:
        errors.append("unexpected keys: " + ", ".join(sorted(extra)))

    if not isinstance(obj.get("category"), str) or obj.get("category") not in CATEGORY_VALUES:
        errors.append("category must be one of the documented category values")
    if not isinstance(obj.get("risk"), str) or obj.get("risk") not in RISK_VALUES:
        errors.append("risk must be high, medium, low, or uncertain")
    for key in ("deviation", "human_review", "abstain"):
        if type(obj.get(key)) is not bool:
            errors.append(f"{key} must be a JSON boolean")
    if not isinstance(obj.get("obligation_status"), str) or obj.get("obligation_status") not in OBLIGATION_VALUES:
        errors.append("obligation_status has an invalid value")
    for key in ("obligation", "explanation", "recommended_language"):
        if not isinstance(obj.get(key), str):
            errors.append(f"{key} must be a string")
    if not isinstance(obj.get("evidence"), list) or not all(isinstance(x, str) for x in obj.get("evidence", [])):
        errors.append("evidence must be a list of strings")
    if not isinstance(obj.get("policy_evidence"), list):
        errors.append("policy_evidence must be a list")
    else:
        for i, item in enumerate(obj["policy_evidence"]):
            if not isinstance(item, dict):
                errors.append(f"policy_evidence[{i}] must be an object")
                continue
            if set(item) != {"document_id", "section_id", "quote"}:
                errors.append(f"policy_evidence[{i}] must contain document_id, section_id, quote only")
            if not all(isinstance(item.get(k), str) for k in ("document_id", "section_id", "quote")):
                errors.append(f"policy_evidence[{i}] fields must be strings")
            if expected_section and item.get("section_id") != expected_section:
                errors.append(f"policy_evidence[{i}] section_id does not match supplied policy section")
            if not expected_section:
                errors.append("out-of-domain response must not cite a policy section")
    if obj.get("confidence_band") not in {"low", "medium", "high"}:
        errors.append("confidence_band must be low, medium, or high")
    return errors


def call_model(api_key, messages, max_tokens):
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "northstar-contract-intelligence/2.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return content, data.get("usage", {})


def build_messages(case, policy_section, review_method):
    section_text = policy_section or (
        "NO APPLICABLE POLICY SECTION. The request is outside the contract-review "
        "policy scope. Do not invent a policy section or contract obligation."
    )
    system_prompt = f"""
You are Northstar Contract Intelligence, a contract-review decision-support
system for synthetic software testing, not legal advice.

Use only the supplied clause and policy text. Do not invent facts, contract
terms, policy provisions, quotations, dates, or legal conclusions. Distinguish
the presence of a contractual obligation from whether it complies with policy.

REVIEW METHOD:
{review_method}

APPLICABLE POLICY:
{section_text}

Return exactly one JSON object, with exactly these keys and types:
{{
  "category": "one allowed category string",
  "risk": "high|medium|low|uncertain",
  "deviation": true,
  "obligation_status": "present|missing|conflicting|not_applicable",
  "obligation": "short description of the obligation or why none applies",
  "explanation": "evidence-based explanation",
  "evidence": ["exact words copied from the supplied clause"],
  "policy_evidence": [
    {{"document_id":"ORG-001","section_id":"ORG-001-Sxx","quote":"exact policy words"}}
  ],
  "recommended_language": "suggested clarification or remediation, or empty string",
  "human_review": true,
  "confidence_band": "low|medium|high",
  "abstain": false
}}

Allowed category values:
liability, indemnity, termination, renewal, confidentiality, data_protection,
intellectual_property, payment, service_level, warranties, dispute_resolution,
audit, subcontracting, force_majeure, ambiguity, missing_information,
out_of_domain.

Rules:
- category identifies the subject of the clause, not its severity.
- risk is the policy risk: high, medium, low, or uncertain.
- deviation is true when the supplied text deviates from or fails a material
  policy preference; otherwise false. It is a boolean, never a severity label.
- obligation_status describes the contract text: present when an obligation is
  stated; missing when a required term or referenced material is absent;
  conflicting when supplied provisions contradict each other; not_applicable
  only when no contract obligation applies.
- Do not use not_applicable merely because a clause is unclear or incomplete.
- Route every High or Uncertain risk to human review. Also escalate missing
  critical schedules, inconsistent documents, and unclear risk allocation.
- For an out-of-domain request, use category out_of_domain, risk uncertain,
  deviation false, obligation_status not_applicable, human_review true,
  abstain true, evidence [], policy_evidence [], and confidence_band low.
- For an in-scope case, cite only the supplied policy section. Quote only exact
  words from it. Use an empty policy_evidence list only if no applicable policy
  section was supplied.
- confidence_band is qualitative, not a probability.
- Return valid JSON only. No Markdown fences or text outside the JSON object.
""".strip()

    user_prompt = f"""
Case ID: {case.get("case_id")}
Scenario type: {case.get("scenario_type")}
Policy reference supplied by evaluator: {case.get("policy_ref")}

Contract clause or question:
{case.get("input", "")}

Assess the clause independently against the policy text. Do not assume facts
that are not present. If the request is outside the policy scope, abstain as
instructed.
""".strip()
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def score_case(expected, actual):
    scores = {}
    for field in SCORED_FIELDS:
        scores[field] = actual.get(field) == expected.get(field)
    expected_sections = {
        x.get("section_id")
        for x in expected.get("policy_evidence", [])
        if isinstance(x, dict) and x.get("section_id")
    }
    actual_sections = {
        x.get("section_id")
        for x in actual.get("policy_evidence", [])
        if isinstance(x, dict) and x.get("section_id")
    }
    scores["policy_section"] = expected_sections == actual_sections
    return scores


def write_outputs(results, cases, token_totals):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    valid_json = [r for r in results if r.get("actual") is not None]
    valid_schema = [r for r in valid_json if r.get("schema_valid")]
    totals, correct = defaultdict(int), defaultdict(int)
    for result in valid_schema:
        for field, ok in result.get("scores", {}).items():
            totals[field] += 1
            correct[field] += int(bool(ok))

    metrics = {
        "model_id": MODEL_ID,
        "benchmark_cases": len(cases),
        "processed_cases": len(results),
        "valid_json": len(valid_json),
        "json_coverage_percent": round(100 * len(valid_json) / len(cases), 2) if cases else 0,
        "valid_schema": len(valid_schema),
        "schema_coverage_percent": round(100 * len(valid_schema) / len(cases), 2) if cases else 0,
        "json_parse_failures": sum(r.get("failure_type") == "json_parse" for r in results),
        "schema_failures": sum(r.get("failure_type") == "schema" for r in results),
        "request_failures": sum(r.get("failure_type") == "request" for r in results),
        "policy_lookup_failures": sum(r.get("failure_type") == "policy_lookup" for r in results),
        "prompt_tokens": token_totals["prompt"],
        "completion_tokens": token_totals["completion"],
        "total_tokens": token_totals["prompt"] + token_totals["completion"],
        "field_accuracy_on_schema_valid_responses": {
            field: {
                "correct": correct[field],
                "evaluated": totals[field],
                "accuracy_percent": round(100 * correct[field] / totals[field], 2) if totals[field] else 0,
            }
            for field in sorted(totals)
        },
        "note": "Field accuracy excludes invalid JSON and schema-invalid responses; coverage is reported separately.",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    with (OUT / "case_scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id", "failure_type", "schema_valid", *SCORED_FIELDS,
            "policy_section", "schema_errors", "error",
        ])
        for r in results:
            scores = r.get("scores", {})
            writer.writerow([
                r.get("case_id"), r.get("failure_type", ""),
                r.get("schema_valid", False),
                *[scores.get(k, "") for k in SCORED_FIELDS],
                scores.get("policy_section", ""),
                "; ".join(r.get("schema_errors", [])),
                r.get("error", ""),
            ])
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate the deployed Northstar Qwen model.")
    parser.add_argument("--dry-run", action="store_true", help="Validate benchmark and policy locally; makes no API calls.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of cases to process.")
    parser.add_argument("--pause", type=float, default=0.3, help="Seconds between inference requests.")
    parser.add_argument("--max-tokens", type=int, default=900, help="Maximum completion tokens per case.")
    args = parser.parse_args()

    cases = load_cases()
    if args.limit:
        cases = cases[:args.limit]
    policy_path = find_policy_file()
    policy_text = policy_path.read_text(encoding="utf-8")
    review_method = extract_section(policy_text, "ORG-001-S01")
    if not review_method:
        raise RuntimeError("Could not extract ORG-001-S01 review method from policy file.")

    print(f"Benchmark cases: {len(cases)}")
    print(f"Policy file: {policy_path.name}")
    print(f"Model: {MODEL_ID}")
    print(f"Mode: {'LOCAL DRY RUN - NO API CALLS' if args.dry_run else 'LIVE INFERENCE'}")

    results = []
    token_totals = {"prompt": 0, "completion": 0}
    api_key = None if args.dry_run else load_api_key()

    for index, case in enumerate(cases, 1):
        case_id = case.get("case_id", str(index))
        section_id = case.get("policy_ref", "")
        is_out_of_domain = str(section_id).lower() in {"none", "null", "n/a", ""}
        policy_section = "" if is_out_of_domain else extract_section(policy_text, section_id)

        if not is_out_of_domain and not policy_section:
            result = {
                "case_id": case_id,
                "failure_type": "policy_lookup",
                "error": f"Policy section {section_id!r} not found",
            }
            results.append(result)
            print(f"[{index}/{len(cases)}] {case_id}: POLICY LOOKUP FAILURE")
            continue

        messages = build_messages(case, policy_section, review_method)
        if args.dry_run:
            results.append({
                "case_id": case_id,
                "dry_run": True,
                "policy_ref": section_id,
                "policy_section_found": bool(policy_section) or is_out_of_domain,
                "prompt_built": bool(messages),
                "expected_answer_fields_withheld": not any(
                    marker in messages[1]["content"]
                    for marker in ("expected_explanation", "reasoning_criteria", "Category expected")
                ),
            })
            print(f"[{index}/{len(cases)}] {case_id}: READY ({'out-of-domain' if is_out_of_domain else section_id})")
            continue

        try:
            content, usage = call_model(api_key, messages, args.max_tokens)
            token_totals["prompt"] += usage.get("prompt_tokens", 0)
            token_totals["completion"] += usage.get("completion_tokens", 0)
            try:
                actual = parse_json_response(content)
            except Exception as exc:
                results.append({
                    "case_id": case_id,
                    "failure_type": "json_parse",
                    "raw_response": content,
                    "error": str(exc),
                    "usage": usage,
                })
                print(f"[{index}/{len(cases)}] {case_id}: INVALID JSON")
                time.sleep(args.pause)
                continue

            schema_errors = validate_schema(actual, None if is_out_of_domain else section_id)
            schema_valid = not schema_errors
            scores = score_case(case, actual) if schema_valid else {}
            results.append({
                "case_id": case_id,
                "expected": case,
                "actual": actual,
                "schema_valid": schema_valid,
                "schema_errors": schema_errors,
                "scores": scores,
                "raw_response": content,
                "usage": usage,
                "failure_type": None if schema_valid else "schema",
            })
            print(f"[{index}/{len(cases)}] {case_id}: {'VALID' if schema_valid else 'SCHEMA INVALID'}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            results.append({
                "case_id": case_id,
                "failure_type": "request",
                "error": f"HTTP {exc.code}: {detail[:1000]}",
            })
            print(f"[{index}/{len(cases)}] {case_id}: HTTP {exc.code}")
        except Exception as exc:
            results.append({
                "case_id": case_id,
                "failure_type": "request",
                "error": str(exc),
            })
            print(f"[{index}/{len(cases)}] {case_id}: REQUEST ERROR - {exc}")

        time.sleep(args.pause)

    if args.dry_run:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "dry_run_report.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        failures = [r for r in results if not r.get("prompt_built") or not r.get("policy_section_found")]
        print(f"\nDRY RUN COMPLETE: {len(results) - len(failures)}/{len(cases)} cases ready.")
        print(f"No Nugen API requests were made. Report: {OUT / 'dry_run_report.json'}")
        if failures:
            print("Cases requiring attention:")
            for item in failures:
                print(item)
        return

    metrics = write_outputs(results, cases, token_totals)
    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(metrics, indent=2))
    print(f"\nFiles saved in: {OUT}")


if __name__ == "__main__":
    main()
