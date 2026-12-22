from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nugen.client import NugenClient, NugenIntegrationError, load_env_file

MODEL_ID = "model_01macpvr9rxjhcc2"
POLICY_PATH = ROOT / "data" / "knowledge" / "policies" / "fictional_policy.md"
BENCHMARK_FILES = [
    ROOT / "data" / "benchmarks" / "v2" / "alignment_train.jsonl",
    ROOT / "data" / "benchmarks" / "v2" / "validation.jsonl",
    ROOT / "data" / "benchmarks" / "v2" / "heldout.jsonl",
]
OUTPUT_DIR = ROOT / "outputs" / "northstar_llama_expansion"
ATTEMPTS_PATH = OUTPUT_DIR / "attempts.jsonl"
TRANSACTION_LOG = ROOT / "outputs" / "nugen_transactions_expansion.jsonl"

# Each case combines a benchmark clause with a distinct, explicit commercial
# review context. This creates 500 review tasks from the 160 available clause
# seeds; it does not claim to create 500 independently authored clauses.
AGREEMENT_PROFILES = [
    ("SaaS subscription", "USD 48,000 annual contract value", "US enterprise customer", "production customer data"),
    ("Cloud infrastructure", "USD 240,000 annual contract value", "US mid-market customer", "business-critical workloads"),
    ("Managed services", "USD 125,000 annual contract value", "UK enterprise customer", "regulated operational data"),
    ("Data processing services", "USD 82,000 annual contract value", "EU customer", "personal data and analytics"),
    ("Technology implementation", "USD 175,000 project value", "Indian enterprise customer", "system integration and migration"),
    ("Business process outsourcing", "USD 310,000 annual contract value", "APAC customer", "customer support operations"),
    ("Software licensing", "USD 65,000 annual contract value", "Canadian customer", "proprietary software and documentation"),
    ("Cybersecurity services", "USD 95,000 annual contract value", "US financial-services customer", "security monitoring data"),
    ("Professional consulting", "USD 36,000 project value", "Australian customer", "confidential business information"),
    ("API and platform access", "USD 112,000 annual contract value", "Global enterprise customer", "high-volume API traffic"),
]

REVIEW_OBJECTIVES = [
    "Identify deviations from policy and explain their practical commercial impact.",
    "Check whether obligations are sufficiently specific, measurable, and assignable.",
    "Assess liability allocation, exclusions, caps, and material carve-outs.",
    "Review confidentiality, data protection, permitted use, and security commitments.",
    "Identify missing information, ambiguity, conflicting duties, and items requiring counsel.",
]

SYSTEM_PROMPT = """You are Northstar, a commercial contract review assistant.
Analyze only the supplied contract clause, commercial context, and policy excerpts.
Do not invent facts, policy rules, section identifiers, or quotations. Distinguish
express wording from omissions and inferences. Do not provide legal advice.

Return exactly one JSON object. Do not use Markdown fences or explanatory text.
IMPORTANT: For every enum field, choose ONE allowed value only. Never copy the
allowed-value list into the JSON. Never use the pipe character | in an enum value.

Allowed values:
category: ambiguity, audit, confidentiality, data_protection, dispute_resolution,
force_majeure, indemnity, intellectual_property, liability, missing_information,
out_of_domain, payment, renewal, service_level, subcontracting, termination, warranties.
risk: high, medium, low, uncertain.
obligation_status: present, missing, conflicting, not_applicable.
confidence_band: high, medium, low, uncertain.

The JSON object must contain exactly these keys:
- category: one string from the category values above
- risk: one string from the risk values above
- deviation: boolean
- obligation_status: one string from the obligation_status values above
- obligation: string
- evidence: array of exact short contract phrases (may be [])
- policy_evidence: array of objects, each with exactly document_id, section_id, quote (may be [])
- explanation: string
- recommended_language: string
- human_review: boolean
- confidence_band: one string from the confidence_band values above
- abstain: boolean

Do not copy this specification into the JSON. Return actual values for the current
clause. Every policy_evidence quote must appear verbatim in the supplied policy excerpts.
If the policy does not support a conclusion, state that limitation and set abstain
or human_review appropriately. Boolean fields must be true or false, not strings.
"""

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path.name}:{line_no}") from exc
                if isinstance(value, dict):
                    rows.append(value)
    return rows

def load_seeds() -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in BENCHMARK_FILES:
        for row in read_jsonl(path):
            clause = row.get("input")
            if not isinstance(clause, str) or not clause.strip():
                continue
            # Deduplicate exact clause text so the seed pool is not inflated
            # by the same case appearing in multiple files.
            digest = hashlib.sha256(clause.strip().encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            seeds.append({
                "seed_case_id": str(row.get("case_id", "unknown")),
                "split": str(row.get("split", "unknown")),
                "category_hint": str(row.get("category", "unknown")),
                "clause": clause.strip(),
            })
    if not seeds:
        raise RuntimeError("No usable clause seeds found in the v2 benchmark files.")
    return seeds

def load_policy() -> str:
    if not POLICY_PATH.exists():
        raise FileNotFoundError(f"Policy file not found: {POLICY_PATH}")
    text = POLICY_PATH.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Policy file is empty.")
    return text


def build_cases(total: int, seeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Keep the first 150 case definitions stable: their IDs and inputs have
    # already been used in paid experiments. Supplemental cases are newly
    # authored synthetic clause scenarios, not copies of the original seeds.
    preserved_count = 150

    # Seven materially different fact patterns are paired with three drafting
    # structures per category (21 cases/category). Values alter operative
    # rights, triggers, thresholds, and remedies rather than adding IDs only.
    variants = [
        {"deadline": "5 business days", "threshold": "99.5%", "scope": "production systems", "trigger": "a verified incident", "remedy": "a documented corrective-action plan", "recipient": "the customer's contract manager", "record": "incident and remediation records"},
        {"deadline": "10 business days", "threshold": "99.7%", "scope": "customer-facing services", "trigger": "a written customer request", "remedy": "a service credit calculated under the order form", "recipient": "both parties' designated representatives", "record": "access and change logs"},
        {"deadline": "15 calendar days", "threshold": "99.9%", "scope": "systems processing customer data", "trigger": "a material service interruption", "remedy": "re-performance of the affected service", "recipient": "the customer's security contact", "record": "support tickets and system logs"},
        {"deadline": "20 business days", "threshold": "four consecutive hours", "scope": "the affected deliverables", "trigger": "receipt of a reasonably detailed notice", "remedy": "replacement of the non-conforming deliverable", "recipient": "the project steering committee", "record": "acceptance and test results"},
        {"deadline": "30 calendar days", "threshold": "two severity-one incidents in a month", "scope": "approved subcontracted activities", "trigger": "discovery of the relevant event", "remedy": "reimbursement of reasonable direct costs", "recipient": "the privacy officer and contract manager", "record": "subprocessor and data-transfer registers"},
        {"deadline": "45 calendar days", "threshold": "fees paid in the previous 12 months", "scope": "all services under the statement of work", "trigger": "the end of the applicable service period", "remedy": "termination of the affected service on written notice", "recipient": "the parties' legal notices addresses", "record": "invoices and reconciliation statements"},
        {"deadline": "60 calendar days", "threshold": "material impact on agreed operations", "scope": "the relevant deliverable and its dependencies", "trigger": "a failure to meet an agreed acceptance test", "remedy": "an escalation followed by a mutually agreed remediation schedule", "recipient": "the named service owners", "record": "approval, exception, and remediation records"},
    ]

    # Three independent clause structures for each category. These are
    # deliberately synthetic examples for testing, not legal precedents.
    templates: dict[str, list[str]] = {
        "ambiguity": [
            "The supplier must resolve {trigger} within {deadline}; however, the parties have not defined the severity criteria or the evidence required to confirm resolution.",
            "The supplier will provide support for {scope} when performance is materially affected, but 'materially affected' has no stated measurement method or decision owner.",
            "The parties will review {record} after {trigger}. The clause does not identify who decides whether the response is complete or what happens if the parties disagree.",
        ],
        "audit": [
            "On {deadline} notice, the customer may examine {record} relating to {scope}; the clause does not address audit frequency, sampling, or remediation of findings.",
            "The supplier must make relevant personnel available for an audit following {trigger}, but the permitted auditor qualifications and confidentiality safeguards are not stated.",
            "The customer may verify compliance against the agreed controls once each contract year. The clause does not specify access to underlying evidence or responsibility for audit costs.",
        ],
        "confidentiality": [
            "The receiving party may disclose confidential information to its professional advisers only where they need it for the services and are bound by written confidentiality duties; no equivalent control is stated for temporary personnel.",
            "The receiving party must protect {scope} using safeguards no less protective than those applied to its own comparable information, but the clause sets no minimum access-control or incident-notification requirement.",
            "Upon termination, the receiving party must return or securely destroy confidential material within {deadline}, except for archival copies retained under a documented legal-retention process.",
        ],
        "data_protection": [
            "The provider may process personal data only on documented customer instructions for {scope}; the clause does not specify how conflicting instructions or legally required processing are handled.",
            "The provider must notify the customer of a confirmed personal-data breach within {deadline} after becoming aware of it and provide available impact details and remediation updates.",
            "At the end of the services, the provider must delete or return personal data and certify completion, but the clause does not address backups, legal holds, or deletion from subcontractor systems.",
        ],
        "dispute_resolution": [
            "A dispute not resolved by the operational leads within {deadline} must be referred to the executive sponsors; the clause does not state the next step if executive discussions fail.",
            "The parties must continue undisputed performance while a dispute is escalated, but neither the scope of continued work nor treatment of disputed charges is defined.",
            "Before commencing formal proceedings, each party must attend one good-faith meeting with an authorised representative; the clause does not identify the meeting location or required notice.",
        ],
        "force_majeure": [
            "A party prevented from performing by an event beyond its reasonable control must notify the other party within {deadline}, describe the affected obligations, and provide periodic status updates.",
            "If a qualifying event prevents {scope} for more than {deadline}, either party may terminate the affected services; the clause does not explain refunds for prepaid but unused services.",
            "The affected party must take reasonable steps to mitigate the effects of {trigger}, but the clause does not distinguish preventable supplier failures from qualifying external events.",
        ],
        "indemnity": [
            "The supplier will defend and indemnify the customer against third-party claims alleging that {scope} infringes intellectual-property rights, subject to prompt notice and supplier control of the defence.",
            "The indemnifying party may not settle a claim in a way that admits fault or imposes a continuing obligation on the indemnified party without that party's written consent.",
            "The supplier will reimburse reasonable losses arising from its personnel's wilful misconduct, but the clause does not define claim handling, cooperation duties, or the relationship to the liability cap.",
        ],
        "intellectual_property": [
            "Upon payment of all undisputed project fees, the customer owns the final bespoke deliverables, while the supplier retains its pre-existing tools and grants a licence to embedded materials needed to use those deliverables.",
            "The supplier may use general skills and know-how retained in unaided memory, but may not disclose customer source code, designs, or confidential implementation details.",
            "Each party must identify third-party materials incorporated into a deliverable and obtain the rights needed for the agreed use; the clause does not allocate responsibility for licence fees or renewals.",
        ],
        "liability": [
            "Each party's aggregate liability for ordinary contractual claims is capped at {threshold}; the clause does not state whether the cap is shared across affiliates or applies separately to each statement of work.",
            "The liability cap does not apply to fraud, wilful misconduct, or liabilities that cannot lawfully be limited, but the clause does not expressly address confidentiality or data-protection claims.",
            "Neither party is liable for indirect or consequential loss, including loss of anticipated profit, except to the extent such loss forms part of a third-party claim covered by an express indemnity.",
        ],
        "missing_information": [
            "The supplier will deliver the implementation services described in the project plan, but the clause does not attach the plan or identify milestones, acceptance tests, or accountable owners.",
            "The customer will provide timely access to its systems and personnel; the clause does not identify required access, customer dependencies, or the effect of delayed cooperation on delivery dates.",
            "The parties will agree the applicable fees before work begins, but no rate card, expense rules, invoicing milestones, or approval process is included.",
        ],
        "out_of_domain": [
            "The parties acknowledge a request concerning the customer's internal employee benefits programme, which is outside the technology services described in this agreement and is subject to a separate written engagement.",
            "The supplier is asked to provide tax, investment, and regulatory opinions unrelated to the contracted software services; no professional advisory scope or qualified adviser is identified.",
            "The clause requests a determination of an individual's medical fitness for work, a matter outside the supplier's stated operational services and requiring an appropriately qualified provider.",
        ],
        "payment": [
            "The customer must pay undisputed invoices within {deadline} after receipt; it must notify the supplier of a disputed line item with reasons and pay the undisputed balance by the due date.",
            "Fees increase by the stated annual index on each anniversary, but the clause does not identify the index publisher, reference month, or treatment of a negative index movement.",
            "The supplier may suspend the affected services for overdue undisputed amounts only after written notice and a further cure period; the clause does not specify treatment of emergency access or data export.",
        ],
        "renewal": [
            "The agreement renews for successive one-year terms unless either party gives at least {deadline} written notice before the current term expires.",
            "The customer may elect a further renewal term by written notice, but the clause does not state whether pricing, service levels, or scope will remain unchanged during that term.",
            "Either party may decline renewal following a material service failure during the final quarter, provided the failure and supporting evidence are notified before the renewal decision date.",
        ],
        "service_level": [
            "The provider must maintain monthly availability of at least {threshold}, measured across {scope}; the clause does not define excluded maintenance windows or the source of measurement data.",
            "For each qualifying service-level failure, the customer may claim {remedy}; the clause does not state whether credits are the exclusive remedy or how claims must be submitted.",
            "The provider must acknowledge a severity-one incident within {deadline} and provide updates until service is restored, but restoration targets and escalation contacts are not specified.",
        ],
        "subcontracting": [
            "The provider may appoint a subcontractor for {scope} only after giving the customer advance written notice and remaining responsible for the subcontractor's acts and omissions.",
            "Before a subcontractor receives customer information, the provider must impose written confidentiality, security, and data-protection obligations no less protective than those in this agreement.",
            "The customer may object to a proposed subcontractor on reasonable, documented security grounds; the clause does not state the process or consequences if no acceptable replacement is available.",
        ],
        "termination": [
            "Either party may terminate for a material breach that remains uncured {deadline} after written notice describing the breach and the steps reasonably required to remedy it.",
            "The customer may terminate the affected services if {trigger} continues after the agreed remediation period, but the clause does not address transition support or return of customer materials.",
            "On expiry or termination, the supplier must provide reasonable data-export assistance for {scope}; the clause does not specify format, charges, or the period for which assistance is available.",
        ],
        "warranties": [
            "The supplier warrants that the services will materially conform to the agreed specification for {deadline} after acceptance and will correct reproducible non-conformities at no additional charge.",
            "The supplier warrants that its personnel will perform the services with reasonable skill and care, but the clause does not state whether re-performance is the sole remedy for breach.",
            "The supplier warrants that deliverables will not knowingly contain malicious code when supplied; the clause does not describe testing evidence, notification, or remediation obligations.",
        ],
    }

    category_order = list(templates)
    supplemental: list[dict[str, Any]] = []
    for category_index, category in enumerate(category_order):
        category_templates = templates[category]
        category_target = 21 if category_index < 10 else 20
        category_added = 0
        for template_index, template in enumerate(category_templates):
            for variant_index, values in enumerate(variants):
                if category_added >= category_target:
                    break
                # 3 clause structures x 7 fact patterns = 21 per category.
                clause = template.format(**values)
                clause += (
                    f" The responsible party must document {values['trigger']} in "
                    f"{values['record']} and provide the record to {values['recipient']} "
                    f"within {values['deadline']}; the stated response is "
                    f"{values['remedy']} where {values['threshold']} applies."
                )
                supplemental.append({
                    "seed_case_id": f"SUP-{category}-{template_index + 1}-{variant_index + 1:02d}",
                    "split": "supplemental_synthetic",
                    "category_hint": category,
                    "clause": clause,
                })
                category_added += 1
            if category_added >= category_target:
                break

    if len(supplemental) != 350:
        raise RuntimeError(f"Expected 350 base supplemental scenarios, got {len(supplemental)}")

    # Expand to 1,350 supplemental cases with materially different review
    # conditions. These are synthetic test scenarios, not independent real
    # contracts or legal precedents.
    review_modifiers = [
        "The customer requires documented evidence before accepting the supplier's performance; unresolved evidence gaps must be escalated to procurement.",
        "The services support a business-critical workflow; the parties must identify continuity responsibilities and an accountable escalation owner.",
        "The agreement involves a cross-border data transfer; the reviewer must distinguish contractual commitments from assumptions about applicable law.",
        "The customer has requested a change to the scope; the reviewer must identify whether written change control and revised pricing are addressed.",
    ]
    expanded = list(supplemental)
    for modifier_index in range(1000):
        base = supplemental[modifier_index % len(supplemental)]
        modifier = review_modifiers[(modifier_index // len(supplemental)) % len(review_modifiers)]
        # Include a distinct, explicit scenario identifier and review condition.
        # The identifier is not evidence and must not influence clause classification.
        expanded.append({
            "seed_case_id": f"SUPX-{modifier_index + 1:04d}",
            "split": "supplemental_synthetic_expansion",
            "category_hint": base["category_hint"],
            "clause": base["clause"] + " Additional commercial review condition: " + modifier
                      + f" Scenario reference: NX-{modifier_index + 1:04d}.",
        })
    supplemental = expanded
    if len({row["clause"] for row in supplemental}) != len(supplemental):
        raise RuntimeError("Expanded supplemental clause library contains duplicate clause text.")

    cases = []
    for i in range(total):
        if i < preserved_count:
            seed = seeds[i % len(seeds)]
        else:
            supplemental_index = i - preserved_count
            if supplemental_index >= len(supplemental):
                raise RuntimeError(
                    "Supplemental clause library exhausted. "
                    "Add more clause scenarios before increasing --total."
                )
            seed = supplemental[supplemental_index]

        profile = AGREEMENT_PROFILES[i % len(AGREEMENT_PROFILES)]
        objective = REVIEW_OBJECTIVES[i % len(REVIEW_OBJECTIVES)]
        profile_name, deal_value, customer_type, data_context = profile
        case_id = f"NSX-{i + 1:04d}"
        context = (
            f"Agreement type: {profile_name}. Deal context: {deal_value}. "
            f"Customer context: {customer_type}. "
            f"Operational context: {data_context}. "
            f"Review objective: {objective}"
        )
        cases.append({
            "case_id": case_id,
            "seed_case_id": seed["seed_case_id"],
            "seed_split": seed["split"],
            "category_hint": seed["category_hint"],
            "contract_clause": seed["clause"],
            "commercial_context": context,
        })
    return cases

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
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""

def _has_exactly_one_missing_object_brace(text: str) -> bool:
    stack = []
    in_string = False
    escaped = False

    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                return False
            expected = "{" if char == "}" else "["
            if stack[-1] != expected:
                return False
            stack.pop()

    return (
        not in_string
        and not escaped
        and stack == ["{"]
    )


def _validate_output_schema(value: dict[str, Any]) -> bool:
    required = {
        "category", "risk", "deviation", "obligation_status",
        "obligation", "evidence", "policy_evidence", "explanation",
        "recommended_language", "human_review", "confidence_band", "abstain"
    }
    if set(value) != required:
        return False

    enums = {
        "category": {
            "ambiguity", "audit", "confidentiality", "data_protection",
            "dispute_resolution", "force_majeure", "indemnity",
            "intellectual_property", "liability", "missing_information",
            "out_of_domain", "payment", "renewal", "service_level",
            "subcontracting", "termination", "warranties"
        },
        "risk": {"high", "medium", "low", "uncertain"},
        "obligation_status": {"conflicting", "missing", "not_applicable", "present"},
        "confidence_band": {"high", "medium", "low", "uncertain"}
    }
    for key, allowed in enums.items():
        if value[key] not in allowed:
            return False

    for key in ("deviation", "human_review", "abstain"):
        if type(value[key]) is not bool:
            return False

    for key in ("obligation", "explanation", "recommended_language"):
        if not isinstance(value[key], str) or not value[key].strip():
            return False

    if not isinstance(value["evidence"], list):
        return False
    if not all(isinstance(item, str) for item in value["evidence"]):
        return False

    if not isinstance(value["policy_evidence"], list):
        return False
    for item in value["policy_evidence"]:
        if not isinstance(item, dict):
            return False
        if set(item) != {"document_id", "section_id", "quote"}:
            return False
        if not all(isinstance(item[k], str) and item[k].strip()
                   for k in ("document_id", "section_id", "quote")):
            return False

    return True


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().lower() in {"```", "```json"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    decoder = json.JSONDecoder()

    for index, char in enumerate(text):
        if char != "{":
            continue

        candidate = text[index:]
        try:
            value, _ = decoder.raw_decode(candidate)
            repaired = False
        except json.JSONDecodeError:
            if not _has_exactly_one_missing_object_brace(candidate):
                continue
            try:
                value = json.loads(candidate + "}")
                repaired = True
            except json.JSONDecodeError:
                continue

        if isinstance(value, dict) and _validate_output_schema(value):
            return value, repaired

    return None, False

def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
        handle.flush()

def existing_attempts() -> dict[str, dict[str, Any]]:
    if not ATTEMPTS_PATH.exists():
        return {}
    # Last record wins, which makes any explicit future retry auditable.
    result = {}
    for row in read_jsonl(ATTEMPTS_PATH):
        if isinstance(row.get("case_id"), str):
            result[row["case_id"]] = row
    return result

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the checkpointed Northstar expansion workload against the existing aligned Llama deployment."
    )
    parser.add_argument("--execute", action="store_true", help="Send live paid requests to Nugen.")
    parser.add_argument("--confirm-paid-usage", action="store_true", help="Explicitly approve paid inference.")
    parser.add_argument("--total", type=int, default=1500, help="Total NEW expansion cases (maximum: 1500).")
    parser.add_argument("--batch-size", type=int, default=50, help="Checkpoint interval; maximum: 500. Check the billing dashboard at each checkpoint.")
    args = parser.parse_args()

    if args.total <= 0 or args.total > 1500:
        parser.error("--total must be between 1 and 1500. This is the hard request-count cap for this run.")
    if not 1 <= args.batch_size <= 500:
        parser.error("--batch-size must be between 1 and 500.")
    if args.execute and not args.confirm_paid_usage:
        parser.error("Live execution requires BOTH --execute and --confirm-paid-usage.")
    if args.confirm_paid_usage and not args.execute:
        parser.error("--confirm-paid-usage has no effect without --execute.")

    seeds = load_seeds()
    policy = load_policy()
    cases = build_cases(args.total, seeds)
    completed = existing_attempts()
    pending = [case for case in cases if case["case_id"] not in completed]

    plan = {
        "model_id": MODEL_ID,
        "total_cases": len(cases),
        "unique_clause_seeds": len(seeds),
        "construction": "150 benchmark-seeded cases plus up to 1,350 expanded synthetic review scenarios across 17 categories; synthetic scenarios are not independent real contracts",
        "existing_attempt_records": len(completed),
        "pending_cases": len(pending),
        "batch_size": args.batch_size,
        "max_new_requests_this_run": min(args.total, len(pending)),
        "policy_file": str(POLICY_PATH.relative_to(ROOT)),
        "attempt_log": str(ATTEMPTS_PATH.relative_to(ROOT)),
        "transaction_log": str(TRANSACTION_LOG.relative_to(ROOT)),
        "live_execution": args.execute,
        "hard_request_count_cap": 1500,
        "billing_safeguard_note": "This script caps request count, not Nugen currency charges. Stop manually if dashboard deductions approach the remaining balance; no billing API is available in this script.",
    }
    print(json.dumps(plan, indent=2))

    if not args.execute:
        print("\nPlan only. No API requests were sent.")
        return

    load_env_file()
    client = NugenClient(transaction_log_path=TRANSACTION_LOG)
    run_cases = pending[:args.total]
    successes = 0
    failures = 0

    for offset, case in enumerate(run_cases, 1):
        user_prompt = (
            f"COMMERCIAL CONTEXT\n{case['commercial_context']}\n\n"
            f"CONTRACT CLAUSE\n{case['contract_clause']}\n\n"
            f"POLICY EXCERPTS\n{policy}\n\n"
            "Review this clause using the JSON structure and allowed values in the system "
            "instructions. Independently classify the clause from its wording. Do not treat "
            "commercial context as contract text. Select exactly one enum value for each "
            "enum field; never return pipe-separated alternatives."
        )
        context = {
            "experiment": "northstar-commercial-review-llama-expansion",
            "case_id": case["case_id"],
            "seed_case_id": case["seed_case_id"],
            "seed_split": case["seed_split"],
            "model_id": MODEL_ID,
            "batch_size": args.batch_size,
            "request_number_this_run": offset,
        }

        started = datetime.now(timezone.utc).isoformat()
        try:
            response = client.infer(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=700,
                temperature=0,
                stream=False,
                dry_run=False,
                approved=True,
                transaction_context=context,
            )
            raw_text = completion_text(response)
            parsed, json_repaired = parse_json_object(raw_text)
            usage = response.get("usage", {}) if isinstance(response, dict) else {}
            row = {
                "case_id": case["case_id"],
                "seed_case_id": case["seed_case_id"],
                "model_id": MODEL_ID,
                "status": "ok" if parsed is not None else "malformed_model_json",
                "started_at_utc": started,
                "usage": usage if isinstance(usage, dict) else {},
                "parsed": client._redact(parsed),
                "response": client._redact(response),
            }
            append_jsonl(ATTEMPTS_PATH, row)
            if parsed is not None:
                successes += 1
            else:
                failures += 1
        except NugenIntegrationError as exc:
            append_jsonl(ATTEMPTS_PATH, {
                "case_id": case["case_id"],
                "seed_case_id": case["seed_case_id"],
                "model_id": MODEL_ID,
                "status": "request_failed",
                "started_at_utc": started,
                "error_category": exc.error_category,
                "status_code": exc.status_code,
                "error": str(exc),
            })
            failures += 1
            # No automatic retries: a failed request is recorded and skipped
            # on subsequent runs to avoid duplicate paid calls.
        except Exception as exc:
            append_jsonl(ATTEMPTS_PATH, {
                "case_id": case["case_id"],
                "seed_case_id": case["seed_case_id"],
                "model_id": MODEL_ID,
                "status": "client_error",
                "started_at_utc": started,
                "error": f"{type(exc).__name__}: {exc}",
            })
            failures += 1

        print(f"[{offset}/{len(run_cases)}] {case['case_id']} recorded")
        if offset % args.batch_size == 0 and offset < len(run_cases):
            print(f"\nCHECKPOINT: {offset}/{len(run_cases)} requests completed.")
            print("Check the Nugen billing dashboard now. This script cannot read live currency charges.")
            decision = input(f"Type CONTINUE to run the next batch (up to {args.batch_size} requests), or anything else to stop safely: ").strip()
            if decision != "CONTINUE":
                print("Stopped at checkpoint. Completed requests remain saved; rerun the same command to resume after checking the dashboard.")
                break

    all_records = read_jsonl(ATTEMPTS_PATH)
    latest = existing_attempts()
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for record in latest.values():
        usage = record.get("usage", {})
        if isinstance(usage, dict):
            for key in total_usage:
                value = usage.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    total_usage[key] += value

    summary = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "total_cases": args.total,
        "requests_this_run": len(run_cases),
        "unique_clause_seeds": len(seeds),
        "attempted_cases": len(latest),
        "successful_json_responses": sum(1 for r in latest.values() if r.get("status") == "ok"),
        "failed_or_malformed_cases": sum(1 for r in latest.values() if r.get("status") != "ok"),
        "successful_calls_this_run": successes,
        "failed_calls_this_run": failures,
        "remaining_unattempted": max(0, args.total - len(latest)),
        "recorded_usage_by_latest_case_attempt": total_usage,
        "attempt_log": str(ATTEMPTS_PATH.relative_to(ROOT)),
        "billing_note": "Actual charges must be verified in the Nugen billing dashboard; local token counts are not a bill.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\nBATCH SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nVerify actual charges in the Nugen billing dashboard; local token counts are not a bill.")

if __name__ == "__main__":
    main()

