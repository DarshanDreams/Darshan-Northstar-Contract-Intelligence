"""Northstar contract review UI with local rules and deployed Nugen Llama inference."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.contract_intel.evaluation import compare_model_summaries, score_outputs
from src.contract_intel.local import load_jsonl, validate_benchmark_splits
from src.contract_intel.review import DISCLAIMER, analyze_contract
from src.nugen.client import NugenClient, NugenIntegrationError


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "benchmarks" / "v2"
HELDOUT = load_jsonl(SPLIT_DIR / "heldout.jsonl")

LLAMA_MODEL_ID = "model_01macpvr9rxjhcc2"
POLICY_PATH = ROOT / "data" / "knowledge" / "policies" / "fictional_policy.md"
TRANSACTION_LOG = ROOT / "outputs" / "nugen_transactions.jsonl"


def analyze_with_nugen(contract_text: str) -> dict[str, Any]:
    """Send one user-approved contract review request to the deployed aligned Llama model."""
    if not contract_text.strip():
        raise ValueError("Enter contract text before running the review.")
    if not POLICY_PATH.exists():
        raise ValueError(f"Synthetic policy file not found: {POLICY_PATH}")
    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    system_prompt = (
        "You are Northstar Contract Intelligence, a contract-review decision-support assistant. "
        "Use ONLY the supplied synthetic policy and contract text. Do not provide legal advice. "
        "Do not invent facts, clauses, citations, or policy requirements. If evidence is absent or "
        "ambiguous, say so and set risk to uncertain. Distinguish what the contract says from what "
        "the policy prefers. Cite exact contract quotations and exact policy section IDs. "
        "A missing mutuality statement does not by itself prove liability is uncapped. "
        "Return valid JSON only, with this shape: "
        '{"overall_summary": string, "findings": [{"category": string, "risk": "high|medium|low|uncertain", '
        '"contract_quote": string, "policy_section": string, "policy_quote": string, '
        '"deviation": "yes|no|uncertain", "explanation": string, "recommended_action": string, '
        '"human_review": boolean}], "limitations": [string]}. '
        "Use an empty string where a citation is unavailable; never fabricate a section."
    )
    user_prompt = (
        "SYNTHETIC POLICY\n"
        + policy_text
        + "\n\nCONTRACT TEXT TO REVIEW\n"
        + contract_text
        + "\n\nReview the contract against the synthetic policy. Return JSON only."
    )
    try:
        api_key = st.secrets["NUGEN_API_KEY"]
    except Exception as exc:
        raise NugenIntegrationError("NUGEN_API_KEY is not configured in Streamlit secrets.") from exc
    client = NugenClient(api_key=api_key, transaction_log_path=TRANSACTION_LOG)
    response = client.infer(
        model=LLAMA_MODEL_ID,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=1800,
        temperature=0.1,
        dry_run=False,
        approved=True,
        transaction_context={"product": "Northstar Contract Intelligence", "workflow": "full_contract_review"},
    )
    if not isinstance(response, dict):
        raise NugenIntegrationError("Nugen returned an unexpected response format.")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise NugenIntegrationError("Nugen response did not contain a chat completion choice.")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise NugenIntegrationError("Nugen returned an empty model response.")
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = None
    return {
        "raw_content": content,
        "parsed": parsed,
        "usage": response.get("usage", {}),
        "model": response.get("model", LLAMA_MODEL_ID),
        "response_id": response.get("id", ""),
    }
st.set_page_config(page_title="Northstar Contract Intelligence", page_icon="N", layout="wide")
st.title("Northstar Contract Intelligence")
st.caption("Synthetic-policy contract review · local rules or deployed Nugen-aligned Llama inference")
st.warning(DISCLAIMER)


def parse_uploaded_jsonl(uploaded: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        content = uploaded.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Prediction file must be UTF-8 encoded JSONL") from exc
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number} must contain a JSON object")
        rows.append(row)
    if not rows:
        raise ValueError("Prediction file contains no JSON objects")
    return rows


def clear_review_results() -> None:
    if st.session_state.get("local_review_results"):
        st.session_state["local_review_needs_refresh"] = True
    st.session_state.pop("local_review_results", None)
    st.session_state.pop("local_review_source_text", None)
    st.session_state.pop("local_review_error", None)


def analyze_current_contract() -> None:
    contract_text = st.session_state.get("contract_text", "")
    try:
        st.session_state["local_review_results"] = analyze_contract(contract_text)
        st.session_state["local_review_source_text"] = contract_text
        st.session_state.pop("local_review_needs_refresh", None)
    except ValueError as exc:
        st.session_state["local_review_error"] = str(exc)

def show_evaluation(label: str, summary: dict[str, Any]) -> None:
    st.subheader(label)
    metric_columns = st.columns(6)
    for column, title, value in zip(
        metric_columns,
        ("Category accuracy", "Risk accuracy", "Confidence accuracy", "Deviation F1", "Evidence exact", "Review accuracy"),
        (
            summary["category"]["accuracy"],
            summary["risk"]["accuracy"],
            summary["confidence_band"]["accuracy"],
            summary["deviation"]["f1"],
            summary["evidence_citation_correctness"],
            summary["human_review"]["accuracy"],
        ),
    ):
        column.metric(title, f"{value:.3f}")
    st.caption(
        f"Cases: {summary['n_evaluated']}/{summary['n_cases']} · "
        f"policy citation exact match: {summary['policy_citation_exact_match_rate']:.3f} · "
        f"groundedness proxy: {summary['groundedness_proxy'] if summary['groundedness_proxy'] is not None else 'unavailable'} · "
        f"hallucination proxy: {summary['hallucination_rate_proxy'] if summary['hallucination_rate_proxy'] is not None else 'unavailable'}"
    )
    st.caption(
        "Deviation: "
        f"precision {summary['deviation']['precision']:.3f}, "
        f"recall {summary['deviation']['recall']:.3f}, "
        f"FPR {summary['deviation']['false_positive_rate'] if summary['deviation']['false_positive_rate'] is not None else 'unavailable'}, "
        f"FNR {summary['deviation']['false_negative_rate'] if summary['deviation']['false_negative_rate'] is not None else 'unavailable'}."
    )
    st.markdown("**Per category**")
    st.dataframe(summary["per_category"], use_container_width=True)
    st.markdown("**Per risk severity**")
    st.dataframe(summary["per_risk_severity"], use_container_width=True)


review_tab, evaluation_tab, usage_tab, about_tab = st.tabs(
    ["Contract review", "Base vs. aligned evaluation", "Usage ledger", "Benchmark & safeguards"]
)

with review_tab:
    st.header("Review contract text")
    st.caption("Upload a UTF-8 .txt/.md file or paste text. Content is processed in this app only.")
    contract_file = st.file_uploader("Contract text file", type=["txt", "md"], key="contract_upload")
    uploaded_text = ""
    if contract_file is not None:
        try:
            uploaded_text = contract_file.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            st.error("The uploaded file is not valid UTF-8 text.")
            uploaded_text = ""
        upload_hash = hashlib.sha256(uploaded_text.encode("utf-8")).hexdigest()
        if st.session_state.get("contract_upload_hash") != upload_hash:
            st.session_state["contract_text"] = uploaded_text
            st.session_state["contract_upload_hash"] = upload_hash
            clear_review_results()
    contract_text = st.text_area(
        "Contract text",
        value=uploaded_text,
        height=240,
        placeholder="Paste synthetic or authorized contract text here...",
        key="contract_text",
        on_change=clear_review_results,
    )
    contract_text = st.session_state.get("contract_text", contract_text)
    analysis_mode = st.radio(
        "Analysis mode",
        ["Local rules (no Nugen charge)", "Deployed aligned Llama (Nugen inference)"],
        horizontal=True,
        key="analysis_mode",
    )
    if analysis_mode == "Local rules (no Nugen charge)":
        st.button(
            "Analyze locally",
            type="primary",
            disabled=not contract_text.strip(),
            on_click=analyze_current_contract,
        )
    else:
        st.warning(
            "This sends the contract text and synthetic policy to your deployed Nugen Llama model. "
            "One inference request will be made when you confirm. Usage details are available in the Nugen dashboard."
        )
        live_approved = st.checkbox(
            "I approve sending this contract text to Nugen for one paid aligned-model inference request.",
            key="live_inference_approved",
        )
        if st.button(
            "Review with aligned Llama",
            type="primary",
            disabled=not contract_text.strip() or not live_approved,
        ):
            with st.spinner("Sending one contract review request to Nugen..."):
                try:
                    st.session_state["nugen_review_result"] = analyze_with_nugen(contract_text)
                    st.session_state["nugen_review_source_text"] = contract_text
                    st.session_state.pop("nugen_review_error", None)
                except (ValueError, NugenIntegrationError, OSError) as exc:
                    st.session_state["nugen_review_error"] = str(exc)
        if st.session_state.get("nugen_review_error"):
            st.error(st.session_state["nugen_review_error"])
        live_result = (
            st.session_state.get("nugen_review_result")
            if st.session_state.get("nugen_review_source_text") == contract_text else None
        )
        if live_result:
            st.subheader("Deployed aligned Llama result")
            st.caption(f"Model: {live_result['model']} · Response ID: {live_result['response_id'] or 'not supplied'}")
            usage = live_result.get("usage") or {}
            usage_cols = st.columns(3)
            usage_cols[0].metric("Prompt tokens", usage.get("prompt_tokens", usage.get("input_tokens", "—")))
            usage_cols[1].metric("Completion tokens", usage.get("completion_tokens", usage.get("output_tokens", "—")))
            usage_cols[2].metric("Total tokens", usage.get("total_tokens", "—"))
            if live_result["parsed"] is not None:
                st.json(live_result["parsed"])
            else:
                st.warning("The model response was not valid JSON; displaying the raw response for inspection.")
                st.code(live_result["raw_content"])
            st.caption(
                "Usage details returned by Nugen are also recorded in the local transaction log."
            )
    if st.session_state.get("local_review_error"):
        st.error(st.session_state["local_review_error"])
    results = (
        st.session_state.get("local_review_results")
        if st.session_state.get("local_review_source_text") == contract_text else None
    )
    if st.session_state.get("local_review_needs_refresh") and not results:
        st.info("Contract text changed. Run local analysis again to refresh these findings.")
    if results:
        high = sum(row["risk"] == "high" for row in results)
        medium = sum(row["risk"] == "medium" for row in results)
        uncertain = sum(row["risk"] == "uncertain" for row in results)
        metrics = st.columns(4)
        metrics[0].metric("Clauses", len(results))
        metrics[1].metric("High", high)
        metrics[2].metric("Medium", medium)
        metrics[3].metric("Uncertain / abstained", uncertain)
        st.info("These findings come from transparent local keyword rules, not an AI model or legal analysis.")
        for index, result in enumerate(results, start=1):
            heading = f"{index}. {result['category'].replace('_', ' ').title()} · {result['risk'].upper()}"
            with st.expander(heading, expanded=result["human_review"]):
                st.markdown("**Clause text**")
                st.write(result["clause"])
                st.markdown("**Finding**")
                st.write(result["explanation"])
                st.markdown("**Obligation signal**")
                st.write(result["obligation"])
                st.write(
                    f"Deviation: {'Yes' if result['deviation'] else 'No / not established'} · "
                    f"Obligation status: {result['obligation_status']} · "
                    f"Rule-signal confidence: {result['confidence_band']}"
                )
                if result["human_review"]:
                    st.error("Escalate for human review.")
                st.markdown("**Contract evidence**")
                st.code("\n".join(result["evidence"]) if result["evidence"] else "No contract evidence; abstained.")
                st.markdown("**Synthetic policy evidence**")
                if result["policy_evidence"]:
                    for citation in result["policy_evidence"]:
                        st.markdown(
                            f"`{citation['document_id']} / {citation['section_id']}` — "
                            f"> {citation['quote']}"
                        )
                    with st.expander("Full relevant policy section"):
                        st.markdown(result["policy_section_text"])
                else:
                    st.write("No policy rule cited.")
                st.markdown("**Negotiation language for counsel to consider**")
                st.write(result["recommended_language"])

with evaluation_tab:
    st.header("Held-out comparison")
    st.caption(
        f"Fresh held-out benchmark: {len(HELDOUT)} cases · base "
        "`meta-llama/Llama-3.2-3B-Instruct` · aligned `model_01macpvr9rxjhcc2`"
    )
    st.info("Upload completed prediction JSONL files. This page scores supplied outputs only; it does not call either model.")
    base_file = st.file_uploader("Base model predictions (.jsonl)", type=["jsonl"], key="base_outputs")
    aligned_file = st.file_uploader("Aligned model predictions (.jsonl)", type=["jsonl"], key="aligned_outputs")
    summaries: dict[str, dict[str, Any]] = {}
    for label, uploaded in (("Base model", base_file), ("Aligned model", aligned_file)):
        if uploaded is None:
            continue
        try:
            summaries[label] = score_outputs(
                HELDOUT,
                parse_uploaded_jsonl(uploaded),
                policy_manifest=ROOT / "data" / "knowledge" / "manifest.json",
            )
        except (ValueError, OSError) as exc:
            st.error(f"{label} predictions were rejected: {exc}")
    for label, summary in summaries.items():
        show_evaluation(label, summary)
    if len(summaries) == 2:
        try:
            comparison = compare_model_summaries(summaries["Base model"], summaries["Aligned model"])
        except ValueError as exc:
            st.error(f"Paired comparison unavailable: {exc}")
        else:
            st.subheader("Paired comparison")
            st.json(comparison["metrics"])
            st.caption(comparison["case_comparison_method"])
            for label, key in (
                ("Aligned better", "aligned_better"),
                ("Equal rubric score", "equal"),
                ("Aligned worse", "aligned_worse"),
            ):
                examples = comparison["representative_examples"][key]
                st.markdown(f"**Representative cases — {label}**")
                if not examples:
                    st.write("None.")
                for example in examples:
                    st.write(
                        f"`{example['case_id']}` — base "
                        f"{example['base_correct_dimensions']}/10, aligned "
                        f"{example['aligned_correct_dimensions']}/10."
                    )
                    st.write(example["input"])
    elif not summaries:
        st.info("No predictions supplied. Metrics are unavailable; no results are inferred.")
    st.caption(
        "Evidence and hallucination scores are exact-text proxies, not semantic entailment checks. "
        "The benchmark is synthetic and not a representative legal dataset."
    )

with usage_tab:
    st.header("Nugen usage & cost")
    st.caption("Only verified ledger entries are shown. Blank amounts are not estimated or inferred.")
    ledger_path = ROOT / "costs" / "usage_ledger.csv"
    if ledger_path.exists():
        with ledger_path.open(newline="", encoding="utf-8") as handle:
            ledger = list(csv.DictReader(handle))
    else:
        ledger = []
    if ledger:
        st.dataframe(ledger, use_container_width=True)
        total_tokens = sum(int(row["token_volume"] or 0) for row in ledger)
        verified_costs = [float(row["actual_cost_inr"]) for row in ledger if row["actual_cost_inr"]]
        columns = st.columns(3)
        columns[0].metric("Ledger entries", len(ledger))
        columns[1].metric("Recorded tokens", total_tokens)
        columns[2].metric(
            "Verified actual cost (INR)",
            f"INR {sum(verified_costs):,.2f}" if verified_costs else "Not recorded",
        )
    else:
        st.info("No usage records are present. No Nugen operations were initiated by this app.")
    st.info(
        "Live inference is initiated only after explicit in-app approval. This app does not perform model alignment or deployment."
    )

with about_tab:
    st.header("Benchmark, policy & safeguards")
    validation = validate_benchmark_splits(SPLIT_DIR)
    st.write(
        f"**{validation['total_cases']} authored synthetic cases** · "
        f"{validation['split_counts']['alignment_train']} alignment-train · "
        f"{validation['split_counts']['validation']} validation · "
        f"{validation['split_counts']['heldout']} held-out"
    )
    st.write("Train, validation, and held-out cases are isolated; the original 52-case dataset remains separate.")
    st.write("The policy covers liability, indemnity, termination/renewal, confidentiality, data, IP, payment, SLAs, warranties, disputes, audit, subcontracting, and force majeure.")
    st.write("Contract text is sent to Nugen only when the deployed aligned-Llama mode is selected and the approval checkbox is confirmed. The API key is read locally from .env by NugenClient and is never displayed.")
    st.write(DISCLAIMER)
