# Architecture

## System boundary

```text
Synthetic policy + authored benchmark
        |                     |
        v                     v
Local clause triage      Strict evaluator
        |                     |
        +----------+----------+
                   v
       Streamlit review / metrics / ledger

Nugen client boundary (separate, approval-gated)
  - dry-run planning
  - approved knowledge, alignment, evaluation and inference operations
  - embeddings and reranking with the aligned model
  - sanitized request/response, latency and usage records
```

The Streamlit app is local-only. It does not import the Nugen client, read `.env`, or send uploaded contract text or prediction files outside the process. Its local analyzer is a transparent keyword heuristic, not model inference or a legal classifier. Each result includes the original clause span, a synthetic-policy section citation, a cautious explanation, a recommendation for counsel to consider, a rule-signal confidence band, and a human-review flag. Out-of-domain content abstains.

## Data and leakage controls

- `data/knowledge/` contains 29 fictional documents with stable IDs and section references. `fictional_policy.md` defines the controlling synthetic review policy.
- `data/benchmarks/v2/alignment_train.jsonl`, `validation.jsonl`, and `heldout.jsonl` contain 80/32/48 authored cases respectively. IDs and normalized clause text are unique across splits and against the separate historical 52-case benchmark.
- Every v2 row carries the expected category, severity, deviation, obligation status, contract evidence, exact policy evidence, explanation, recommendation, confidence band, abstention, and escalation label.
- `validate_benchmark_splits` verifies split counts, policy section IDs and quote substrings, clause evidence substrings, field types, category/risk coverage, split isolation, explicit-label leakage markers, and near-duplicate inputs using a Jaccard threshold of 0.85.
- The legacy `outputs/nugen_benchmark.json` and historical case set are not used as evidence of generalization on v2.

The benchmark is synthetic and relatively small. Fixed authored allocation is deterministic rather than randomized. It is not a representative legal test set; results require expert review and replication.

## Evaluation

`src/contract_intel/evaluation.py` accepts supplied JSONL predictions only. It rejects malformed, duplicate, unknown, and incomplete outputs and requires exact case-ID pairing for base/aligned comparison. It computes classification metrics, confusion rates, evidence and citation matches, escalation/abstention, category/severity slices, and literal-text grounding proxies. It does not make inference calls.

`scripts/evaluate_benchmark.py` writes the reproducible report and JSON metrics only when complete outputs are provided. With no outputs, it writes a not-run report. `scripts/run_nugen_heldout_experiment.py` uses only the 48 v2 held-out clauses for direct inference, and never sends expected labels or policy references to Nugen. It uses embeddings for the retrieval baseline, attempts documented reranking, then gives the same selected context to the base and deployed model for paired analysis. The transaction log preserves API responses after secret redaction; the experiment runner stores the response and parsed prediction separately. A failed reranker request is recorded and is not retried; a separate `fast` reranking ablation is available to test the published method.

## Nugen client and approvals

`src/nugen/client.py` is a separate dry-run-first boundary. Documented Nugen operations include knowledge upload/status, alignment creation/status, benchmark generation, evaluation, deployment, chat completions, embeddings, and reranking. Live calls require explicit approval flags, use `contract-intelligence/1.0`, save sanitized transaction records, record response usage where present, and do not retry. The client computes provisional INR estimates from the Pricing UI's approximate conversions; actual cost is not populated from these rates, and the UI does not specify whether embeddings/reranking use the same per-token rate.

The knowledge-document workflow accepts `document_ids`; Nugen says it generates a synthetic training dataset from the knowledge. The 80-row `prompt`/`answer`/`split` projection was uploaded as a knowledge item, not through an independently verified supervised-dataset registration operation. The create-alignment body has no prompt/answer field selectors. Auto-Align documents dataset selectors and JSONL formats, but it is an Enterprise-only feature; the account is Developer, so no Auto-Align request was made. Two alignment attempts failed at progress 0 with a generic training error. Their candidate IDs were not deployed, and the existing deployment remains untouched.

The direct native comparison evaluation against the 87-sample Nugen-generated benchmark remained `PROCESSING` with no exposed samples or metrics at the last check. This result is not used as a model score. The dashboard snapshot showed ₹13,851.98 credited, ₹13,817.79 available, and ₹34.20 total used, but its account-level usage rows have no request identifiers and are not attributed to this run. The verified balance/history snapshot and complete operation details are in `outputs/nugen_dashboard_usage_snapshot.json` and `docs/NUGEN_API_RESEARCH.md`.

## Usage and privacy

`costs/usage_ledger.csv` records token counts returned by Nugen and provisional estimates; actual cost stays blank unless Nugen confirms it. Account usage cannot be attributed to individual API requests from the dashboard. Credentials remain in the project-root `.env`, are loaded only by the Nugen client, and are not read by the Streamlit app or printed. Local review/evaluation does not make network calls. Nugen calls are not automatically retried.

## Product limitations

This application is decision support, not legal advice. Local heuristic confidence is not calibrated probability. Exact quote checks do not prove relevance or legal entailment. Human review is required for high-risk, ambiguous, uncertain, and out-of-domain outcomes; reviewers remain responsible for context, exceptions, and the full contract.
