# Decisions

## 2026-12-21 — Preparation scope

- Dashboard account, balance, model status, file limits, rates and duration are recorded as user-provided observations, not API facts.
- Preserve base model `meta-llama/Llama-3.2-3B-Instruct` and aligned model `model_01macpvr9rxjhcc2`; do not replace either while evaluating local improvements.
- Local synthetic data and evaluation are implemented before network integration.
- Dry run must make zero Nugen requests and work without credentials.
- Do not infer request schemas or routes from workflow prose. The supplied OpenAPI excerpt does not define base-model listing or alignment-creation request schemas.
- Any paid Nugen operation requires a displayed token-volume and cost estimate followed by explicit user approval.
- Credentials stay in `.env`, which must be ignored by Git and redacted from logs.

## 2026-12-21 — Documented chat inference

- Implement chat completions at `POST /api/v3/inference/chat/completions`, with the model ID in the JSON body, per the official Generate Chat Completions documentation.
- Use the documented JSON response and server-sent event shapes; persist returned token usage without calculating cost when the applicable model rate is unverified.
- Keep inference dry-run by default, require explicit approval for live calls, and do not modify inference-capture settings.
- The aligned model ID was listed as deployed in a prior authenticated GET; this is a historical observation, not a current availability guarantee.
- Do not consume the assignment credit threshold without a user-approved spend scope and model-specific cost basis.

## 2026-12-22 — Policy and evaluation

- Keep the 160-case synthetic benchmark split into alignment-train, validation, and held-out files; retain the historical 52-case dataset separately.
- Never label a comparison as evaluated without complete base and aligned outputs for the same held-out case IDs.
- The local app uses transparent heuristics and must identify those results as non-model, non-legal triage.
- Leave actual usage cost blank unless confirmed by platform records. The current usage ledger is empty; promotional-credit spend is unverified.
