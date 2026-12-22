"""Explainable local triage rules; this module does not call an LLM or Nugen."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
POLICY_MANIFEST = ROOT / "data" / "knowledge" / "manifest.json"
DISCLAIMER = (
    "Synthetic policy demonstration only. Heuristic triage is not legal advice, "
    "does not replace counsel, and requires human verification."
)

POLICY_SECTION_BY_CATEGORY = {
    "liability": "ORG-001-S02",
    "indemnity": "ORG-001-S03",
    "termination": "ORG-001-S04",
    "renewal": "ORG-001-S04",
    "confidentiality": "ORG-001-S05",
    "data_protection": "ORG-001-S06",
    "intellectual_property": "ORG-001-S07",
    "payment": "ORG-001-S08",
    "service_level": "ORG-001-S09",
    "warranties": "ORG-001-S10",
    "dispute_resolution": "ORG-001-S11",
    "audit": "ORG-001-S12",
    "subcontracting": "ORG-001-S13",
    "force_majeure": "ORG-001-S14",
}

CATEGORY_CUES = {
    "data_protection": ("customer data", "personal data", "security incident", "subprocessor", "data processing", "delete data"),
    "confidentiality": ("confidential", "confidentiality", "disclosure", "recipient"),
    "liability": ("liability", "liable", "damages", "cap", "uncapped"),
    "indemnity": ("indemnif", "third-party claim", "defend claims"),
    "termination": ("terminat", "material breach", "cure period"),
    "renewal": ("renew", "non-renewal", "renewal date"),
    "intellectual_property": ("intellectual property", "background technology", "deliverable", "ownership", "license"),
    "payment": ("invoice", "payment", "late fee", "net 30", "disputed charge"),
    "service_level": ("availability", "service level", "uptime", "service credit", "response time", "restoration"),
    "warranties": ("warrant", "conform", "as-is", "reperformance"),
    "dispute_resolution": ("governing law", "venue", "arbitration", "court", "dispute escalation"),
    "audit": ("audit", "records", "inspection"),
    "subcontracting": ("subcontract", "subprocessor", "delegate"),
    "force_majeure": ("force majeure", "beyond reasonable control", "interruption"),
}

HIGH_RISK_CUES = (
    "uncapped",
    "unlimited liability",
    "all losses",
    "without limit",
    "no liability",
    "without consent",
    "waives the right",
    "no right to terminate",
    "indefinitely",
    "train general models",
    "unrelated model training",
    "any purpose",
    "every provider system",
    "no duty to notify",
    "at its sole discretion",
)

UNCERTAINTY_CUES = (
    "does not state",
    "does not specify",
    "not provided",
    "not included",
    "no priority rule",
    "no precedence",
    "conflict",
    "contradict",
    "undefined",
    "not defined",
    "silent on",
    "unclear",
    "promptly",
    "commercially reasonable",
)

COMPLIANT_CUES = {
    "liability": ("mutual aggregate liability", "preceding 12 months"),
    "indemnity": ("third-party claims caused by its own", "written settlement consent"),
    "termination": ("either party may terminate for convenience", "30 days' written notice"),
    "renewal": ("at least 60 days before expiry",),
    "confidentiality": ("only to perform the agreement", "reasonable safeguards"),
    "data_protection": ("only to provide the contracted service", "documented instructions"),
    "intellectual_property": ("retains its background", "upon full payment"),
    "payment": ("itemized invoices", "net 30", "undisputed amounts"),
    "service_level": ("monthly availability", "measurement"),
    "warranties": ("materially conform", "correct"),
    "dispute_resolution": ("governed by the laws", "court"),
    "audit": ("once annually", "business days' notice"),
    "subcontracting": ("remains responsible", "written privacy and security terms"),
    "force_majeure": ("beyond reasonable control", "mitigate"),
}

RECOMMENDATIONS = {
    "liability": "Clarify a mutual aggregate cap, its measurement period, and each carve-out; obtain business approval for any exception.",
    "indemnity": "Limit indemnity to specified third-party claims caused by the responsible party and define defense and settlement procedures.",
    "termination": "State mutual exit rights, objective triggers, written notice, and a defined cure period.",
    "renewal": "State the renewal term, notice method, and deadline; consider at least 60 days' notice.",
    "confidentiality": "Limit use to performing the agreement and require need-to-know recipients with written protections.",
    "data_protection": "Define permitted processing, safeguards, incident notice, approved subprocessors, and return or deletion.",
    "intellectual_property": "Preserve background ownership and define paid-deliverable rights and embedded third-party licenses.",
    "payment": "Define invoice delivery and due-date triggers, permit good-faith disputes, and keep undisputed amounts payable.",
    "service_level": "Specify a measurable target, calculation, exclusions, response targets, and credit process.",
    "warranties": "State measurable commitments, duration, a notice process, and a correction or refund remedy.",
    "dispute_resolution": "State the governing law, forum, and escalation sequence; route jurisdiction-specific questions to counsel.",
    "audit": "Limit access to relevant records, define notice and frequency, and protect unrelated confidential information.",
    "subcontracting": "Require notice, written flow-down protections, provider responsibility, and a change objection process.",
    "force_majeure": "Narrow the event trigger, require notice and mitigation, preserve continuing safeguards, and define prolonged-event exit rights.",
}

_PREFIX_CUES = {"indemnif", "terminat", "renew", "warrant", "subcontract"}
_OBLIGATION_PATTERN = re.compile(
    r"\b(?:shall\s+not|must\s+not|will\s+not|shall|must|will|may|is\s+required\s+to|agrees?\s+to)\b",
    re.IGNORECASE,
)


def _contains_category_cue(text: str, cue: str) -> bool:
    suffix = r"\w*" if cue in _PREFIX_CUES else ""
    return re.search(rf"\b{re.escape(cue)}{suffix}\b", text) is not None


def _extract_obligation(text: str) -> str:
    match = _OBLIGATION_PATTERN.search(text)
    if match is None:
        return ""
    starts = [text.rfind(mark, 0, match.start()) for mark in ".!?;"]
    start = max(starts) + 1
    ends = []
    for mark in ".!?;":
        position = text.find(mark, match.end())
        if position >= 0:
            ends.append(position)
    end = min(ends) if ends else len(text)
    return text[start:end].strip()


def extract_clauses(text: str) -> list[str]:
    """Split pasted/uploaded text into reviewable paragraphs or sentence fragments."""
    clauses: list[str] = []
    for paragraph in re.split(r"\r?\n+", text):
        paragraph = paragraph.strip()
        if not paragraph or paragraph.startswith("#"):
            continue
        parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9\"'])", paragraph)
        clauses.extend(part.strip() for part in parts if part.strip())
    return clauses


@lru_cache(maxsize=1)
def _policy_sections() -> dict[str, tuple[str, str]]:
    manifest = json.loads(POLICY_MANIFEST.read_text(encoding="utf-8"))
    result: dict[str, tuple[str, str]] = {}
    for document in manifest["documents"]:
        if document["document_id"] != "ORG-001":
            continue
        text = (POLICY_MANIFEST.parent / document["path"]).read_text(encoding="utf-8")
        for section_id in document["sections"]:
            start = text.find(f"## {section_id} ")
            end = text.find("\n## ", start + 1)
            section = text[start:] if end < 0 else text[start:end]
            body = "\n".join(line for line in section.splitlines()[1:] if line.strip() and not line.startswith("### "))
            quote = next((line.lstrip("- ").strip() for line in body.splitlines() if not line.startswith("#")), "")
            result[section_id] = (section, quote)
    return result


def analyze_clause(clause: str) -> dict[str, Any]:
    """Return a cautious local heuristic result with exact source and policy citations."""
    text = clause.strip()
    if not text:
        raise ValueError("Clause text must not be empty")
    folded = text.casefold()
    scores = {
        category: sum(_contains_category_cue(folded, cue) for cue in cues)
        for category, cues in CATEGORY_CUES.items()
    }
    positive = [(score, category) for category, score in scores.items() if score]
    if not positive:
        return {
            "clause": text,
            "obligation": "No in-scope obligation can be extracted from this input.",
            "category": "out_of_domain",
            "risk": "uncertain",
            "deviation": False,
            "obligation_status": "not_applicable",
            "evidence": [],
            "policy_evidence": [],
            "explanation": "No supported contract-policy topic was identified; this heuristic abstains.",
            "recommended_language": "Provide an in-scope contract clause for review.",
            "human_review": True,
            "confidence_band": "low",
            "abstain": True,
            "disclaimer": DISCLAIMER,
        }
    positive.sort(reverse=True)
    obligation = _extract_obligation(text)
    if len(positive) > 1 and positive[0][0] == positive[1][0]:
        category = "ambiguity"
        cited_categories = [category for score, category in positive if score == positive[0][0]]
        risk = "uncertain"
        deviation = False
        explanation = "Several policy topics match equally; separate the obligations before drawing a conclusion."
        recommendation = "Separate the topics into distinct review findings and confirm the applicable clause context."
        confidence = "low"
    else:
        category = positive[0][1]
        cited_categories = [category]
        high_risk = any(cue in folded for cue in HIGH_RISK_CUES)
        uncertain = any(cue in folded for cue in UNCERTAINTY_CUES)
        compliant = all(cue in folded for cue in COMPLIANT_CUES[category])
        if high_risk:
            risk, deviation, confidence = "high", True, "medium"
            explanation = "A high-impact risk phrase matched the local rule set; verify its scope and surrounding exceptions."
        elif uncertain:
            risk, deviation, confidence = "uncertain", True, "low"
            explanation = "The clause contains an ambiguity or missing-term cue; the full agreement may change this assessment."
        elif compliant:
            risk, deviation, confidence = "low", False, "medium"
            explanation = "The clause contains the local rule set's preferred-term indicators; verify that no other section conflicts."
        else:
            risk, deviation, confidence = "medium", True, "low"
            explanation = "A policy topic is present, but the local rule set found no complete preferred-term pattern."
        recommendation = RECOMMENDATIONS[category]
    obligation_status = (
        "conflicting" if any(cue in folded for cue in ("conflict", "contradict"))
        else "ambiguous" if risk == "uncertain" or category == "ambiguity"
        else "missing" if not obligation or any(cue in folded for cue in ("not provided", "not included", "does not state", "does not specify"))
        else "present"
    )
    if not obligation:
        explanation = f"{explanation} No explicit shall/must/will/may obligation phrase was detected; check the surrounding agreement."
        recommendation = f"{recommendation} State the responsible party and required action explicitly."
    citations: list[dict[str, str]] = []
    section_texts: list[str] = []
    for cited_category in cited_categories:
        section_id = POLICY_SECTION_BY_CATEGORY[cited_category]
        section, quote = _policy_sections()[section_id]
        document_id = "ORG-001"
        citations.append({"document_id": document_id, "section_id": section_id, "quote": quote})
        section_texts.append(section)
    if citations:
        references = ", ".join(item["section_id"] for item in citations)
        explanation = f"{explanation} Policy reference: {references}."
    return {
        "clause": text,
        "category": category,
        "risk": risk,
        "deviation": deviation,
        "obligation_status": obligation_status,
        "evidence": [text],
        "policy_evidence": citations,
        "explanation": explanation,
        "recommended_language": recommendation,
        "human_review": risk in {"high", "uncertain"} or obligation_status in {"missing", "ambiguous", "conflicting"},
        "confidence_band": confidence,
        "abstain": False,
        "disclaimer": DISCLAIMER,
        "obligation": obligation or "No explicit obligation verb detected by local rules.",
        "policy_section_text": "\n\n".join(section_texts),
    }


def analyze_contract(text: str) -> list[dict[str, Any]]:
    if not text.strip():
        raise ValueError("Contract text must not be empty")
    return [analyze_clause(clause) for clause in extract_clauses(text)]
