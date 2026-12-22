# Nugen API Research and Live Experiment Status

## Evidence and scope

This note uses the checked-in Nugen reference at `docs/reference/nugen_api_reference.txt`, Nugen's version `26.12.18` API documentation, the existing client and sanitized transaction log, and the authenticated platform dashboard. The deployed Northstar model remains `model_01macpvr9rxjhcc2` (`meta-llama/Llama-3.2-3B-Instruct`).

No API key or confidential contract data is stored in this report. All uploaded policy, benchmark, and inference inputs are synthetic. The API client uses `Authorization: Bearer ...`, `User-Agent: contract-intelligence/1.0`, records sanitized request/response data and latency, records returned usage, and does not retry failed requests.

## Verified endpoint capabilities

| Operation | Supported request/schema | Result in this run |
|---|---|---|
| List base models | `GET /api/v3/models/base`; documented filters include `alignment_ready`, `inference_ready`, `type`, `limit`, and `offset` | Existing base model was known; no new model listing was needed for the experiments below |
| List aligned models | `GET /api/v3/models/aligned` | Earlier authenticated GET returned HTTP 200 and showed `model_01macpvr9rxjhcc2` as deployed |
| Knowledge upload/status | `POST /api/v3/knowledge/upload`, then `GET /api/v3/knowledge/{document_id}/status` | Policy and 80-row SFT projection are READY as knowledge documents |
| Create alignment | `POST /api/v3/alignment-projects/create` with `alignment_name`, `base_model_id`, `document_ids`; optional `benchmark_id`, `description`, `workflow_id` | Two separate candidates were created; both reached `FAILED` at progress 0 with `Train-time alignment failed, please retry or raise a support ticket` |
| Alignment detail | `GET /api/v3/alignment-projects/{alignment_id}` | Polled both candidate statuses; no detailed training exception was supplied |
| Generate benchmark | `POST /api/v3/benchmarks/create` with `document_ids`, `n_samples`, optional `benchmark_name` | A request for 512 samples was rejected with HTTP 422 because this account caps `n_samples` at 100. A corrected request returned 87 unique samples; benchmark `benchmark_01mad7spwde7v5mg` is READY |
| Create evaluation | `POST /api/v3/evaluations/create` with `model_id`, `benchmark_id`, optional `baseline_model_id`, `custom_metrics`, `evaluation_name` | Comparison `evaluation_01mad7ydcf9kwy5j` was created for the existing aligned model vs. the Llama base on the 87-sample generated benchmark |
| Read evaluation | `GET /api/v3/evaluations/{evaluation_id}` and `GET /api/v3/evaluations/{evaluation_id}/results` | At last check the comparison remained `PROCESSING`, with zero reported completed samples and no metrics; `/results` returned HTTP 400, `Evaluation is not completed yet` |
| Chat inference | `POST /api/v3/inference/chat/completions`; OpenAI-compatible body with `model`, `messages`, `max_tokens`, `temperature`, `stream` | The approved 48-case base-versus-deployed experiment is being run with `max_tokens=512`; per-request details are in the transaction log |
| Embeddings | `POST /api/v3/inference/embeddings` with aligned `model`, string or string-array `input`, optional `dimensions` | One batched held-out/policy request succeeded (HTTP 200, 4,681 reported tokens) |
| Reranking | `POST /api/v3/inference/reranker` with aligned `model`, `query`, `documents`, optional `method`, `top_n`; documented methods include `fast` and `optimal` | The initial `optimal` request returned HTTP 422: the service required `model_cross`, a field omitted from the published request schema. No guessed field was sent and the run fell back to embeddings. The separate ablation uses the documented `fast` method |
| Deployment | `POST /api/v3/models/{model_id}/deployment` | Not called. The deployed model was not changed; failed candidates were not deployed |
| Auto-Align | `POST /api/v3/alignment-projects/{alignment_id}/auto-align`; body supports `target_score`, `benchmark_id`, `max_compute_hours`, and `config` | Not called: Nugen documents Auto-Align as Enterprise-only; the dashboard identifies this account as Developer |
| Billing | Nugen Platform > Billing & Usage > Usage Overview | Dashboard read was available; no billing/usage endpoint or request-level transaction IDs were found |

Official references: [Create Alignment](https://docs.nugen.in/api-reference/alignment-projects/create-alignment), [Start Auto-Align](https://docs.nugen.in/api-reference/alignment-projects/start-auto-align), [Generate Embeddings](https://docs.nugen.in/api-reference/inference/generate-embeddings), and [Rerank Documents](https://docs.nugen.in/api-reference/inference/rerank-documents).

## Knowledge documents versus supervised training data

The local projection `data/nugen/alignment_train_sft.jsonl` has 80 unique rows with `prompt`, `answer`, and `split: "train"`. It contains no validation or held-out rows. The file was uploaded through the **knowledge-document** endpoint and returned READY with a Nugen-reported token count of 27,137.

The documented create-alignment request accepts `document_ids`; Nugen says it generates a synthetic training dataset from those knowledge items. That endpoint has no `prompt_field`, `answer_field`, or training-file selector. Therefore, uploading the JSONL as a knowledge document does **not** prove that the 80 rows were consumed as supervised prompt/answer examples; it proves only that the file was accepted and processed as a knowledge item. The two failed alignment runs do not establish training benefit or even successful use of the projected pairs.

Auto-Align's documented `config.dataset` schema includes `name`, `split`, `prompt_field`, `answer_field`, `completion_field`, `format` (`chat` or `completion`), `file_type` (`jsonl`, `json`, or `parquet`), `max_examples`, and a synthetic-data configuration. However, the available docs do not identify a separate dataset-upload/registration endpoint that would make this local file available by `dataset.name`; Auto-Align is also Enterprise-only. No guessed upload or Auto-Align request was sent.

## Live experiment IDs and outcomes

| Experiment | ID | Status / outcome |
|---|---|---|
| Nugen-generated benchmark | `benchmark_01mad7spwde7v5mg` | READY; 87 unique instructions |
| Llama 3.2 candidate alignment | `alignment_01mad7w5xzx4rg40` | FAILED at progress 0; returned candidate model ID `model_01mad7z2ar2qgs98`; not deployed |
| Qwen 2.5 1.5B candidate alignment | `alignment_01mad84w7rx7c02h` | FAILED at progress 0; returned candidate model ID `model_01mad86s4hyfb4sw`; not deployed |
| Existing aligned-vs-base platform evaluation | `evaluation_01mad7ydcf9kwy5j` | PROCESSING at last check; zero samples/metrics exposed |
| Existing deployed model | `model_01macpvr9rxjhcc2` | Preserved; no deployment operation was made |

The generated benchmark is distinct from the 48-case held-out v2 benchmark. The prior 52-case evaluation is historical and is not used as evidence for held-out generalization. Candidate alignment failures are reported as failures, not silently retried. The training error did not include enough detail to diagnose or fix locally; another equivalent alignment attempt is not justified without platform support or a clarified error.

## Dashboard balance and actual billing evidence

The authenticated Billing & Usage page showed:

- Credits added: **₹13,851.98**
- Available balance: **₹13,817.79**
- UI-reported total used: **₹34.20**
- Invoice history: **none**

The dashboard listed four account-level usage rows (₹0.14 Qwen base; ₹8.39 training model; ₹8.14 Llama base; ₹17.53 existing aligned model). It provided no request identifiers, so these rows cannot be confidently attributed to the experiments in this run. The dashboard snapshot is stored in `outputs/nugen_dashboard_usage_snapshot.json`. The display has a ₹0.01 arithmetic rounding difference: credits less available balance is ₹34.19.

The authenticated Pricing page displays approximate INR conversions (all billing is processed in USD). For the small 1B–10B tier used by the base and deployed models, the displayed rates are ₹462 general inference, ₹923 domain-aligned inference, and ₹4,617 alignment training per million tokens. The matching snapshot is `outputs/nugen_pricing_snapshot.json`. Nugen does not specify in that table whether embeddings and reranking use the same domain-aligned inference rate. The usage ledger's estimated amounts are not actual charges; `actual_cost_inr` stays blank without transaction-level billing confirmation. The ₹11,000 consumption target is **not verified** and the captured dashboard balance/history is far below it.

The held-out experiment process was started before the Pricing page was inspected, so its in-memory provisional calculation may use the earlier repository-rounded rates (₹924 aligned inference and ₹4,618 training). This affects estimates only, not request payloads or actual charges; the code now uses the displayed approximate rates for new processes.

## Logs and reproducibility

- Sanitized request/response bodies, safe response headers, HTTP status, latency, request context, and returned usage: `outputs/nugen_transactions.jsonl`.
- Token usage and clearly provisional estimates: `costs/usage_ledger.csv`.
- Dashboard balance/history snapshot: `outputs/nugen_dashboard_usage_snapshot.json`.
- Train-only JSONL projection: `data/nugen/alignment_train_sft.jsonl`.
- Held-out experiment runner: `scripts/run_nugen_heldout_experiment.py` (plan-only by default; `--execute` performs live requests).
- Fresh benchmark: `data/benchmarks/v2/heldout.jsonl`; only its 48 held-out cases are included in the direct model comparison.

Every live inference request explicitly records the model ID, case ID, `max_tokens=512`, response, latency, and returned usage when Nugen supplies it. API failures are logged and not automatically retried. If a model fails during a run, the runner stops additional calls to that model and does not generate a complete paired score.
