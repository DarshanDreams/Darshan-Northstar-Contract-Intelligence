# Northstar Contract Intelligence

### Domain-Aligned AI for Commercial Contract Risk & Compliance

Northstar Contract Intelligence is an AI-powered contract review system designed to identify contractual risks, policy deviations, missing obligations, and compliance issues in commercial agreements.

Built using Nugen's Domain-Aligned AI platform, the project explores how domain-specific model alignment can improve AI performance in specialized enterprise workflows.

## 1. Project Overview

Commercial contract reviews involve examining complex clauses, identifying potential risks, and checking whether contractual terms comply with internal policies.

Northstar aims to make this process more structured by analyzing contract clauses against a defined policy knowledge base and generating evidence-supported review findings.

The system focuses on identifying potential issues in areas such as liability, indemnification, termination, confidentiality, data protection, intellectual property, and payment obligations.

## 2. Key Features

- **Contract Risk Identification:** Identifies potentially risky contractual clauses.
- **Policy Deviation Detection:** Compares contract language against defined policy requirements.
- **Obligation Analysis:** Identifies missing, incomplete, or unclear obligations.
- **Evidence-Based Review:** Provides supporting contract and policy evidence.
- **Risk Classification:** Categorizes findings by risk level.
- **Recommended Actions:** Suggests areas requiring clarification, negotiation, or human review.
- **Structured Responses:** Generates structured outputs for downstream processing.

## 3. System Workflow

1. Contract clauses are extracted and prepared for analysis.
2. Relevant policy requirements are provided as context.
3. The deployed Nugen domain-aligned model analyzes the clause.
4. The model identifies potential risks, deviations, obligations, and supporting evidence.
5. Results are structured for review by a human analyst.

## 4. Technology Stack

- Python
- Nugen Domain-Aligned AI
- Meta Llama 3.2 3B Instruct
- Qwen 2.5 0.5B Instruct
- REST API / OpenAI-compatible inference
- JSON-based structured outputs
- Streamlit (application interface, where integrated)

## 5. Nugen Model Deployment

**Primary model:** Northstar Contract Intelligence – Llama 3.2 3B

| Property          | Details                          |
| ----------------- | -------------------------------- |
| Platform          | Nugen                            |
| Base model        | meta-llama/Llama-3.2-3B-Instruct |
| Model ID          | `model_01macpvr9rxjhcc2`         |
| Deployment status | Deployed                         |

An additional Qwen 2.5 0.5B aligned model was deployed for experimentation and comparison.

### Deployed Models

**Primary model: Northstar Llama 3.2 3B Aligned**

- Base model: `meta-llama/Llama-3.2-3B-Instruct`
- Model ID: `model_01macpvr9rxjhcc2`
- Purpose: Primary inference model for contract risk analysis and policy-grounded recommendations.

**Secondary model: Northstar Qwen 2.5 0.5B Aligned**

- Base model: `Qwen2.5-0.5B-Instruct`
- Model ID: `model_01maejpa3fhpe8wa`
- Purpose: Additional experimental aligned model retained for comparison.

Llama 3.2 3B is the primary model used by the Northstar application. Qwen is retained as a secondary deployed model and is not part of the default application workflow.

## 6. Policy Knowledge Base

The project uses a fictional commercial contract policy covering 14 policy areas, including:

- Limitation of liability
- Indemnification
- Termination and renewal
- Confidentiality
- Data protection
- Intellectual property
- Payment terms
- Service-level agreements
- Warranties
- Dispute resolution
- Audit rights
- Subcontracting
- Force majeure

The knowledge base provides domain-specific context for contract analysis and policy comparison.

## 7. Inference Testing and Evaluation

A total of **2,000 inference cases** were processed using the deployed Northstar Llama model.

| Workload                  |     Cases |
| ------------------------- | --------: |
| Initial workload          |       500 |
| Expansion workload        |     1,500 |
| **Total inference cases** | **2,000** |

### Initial 500-case workload results

| Metric                        |    Result |
| ----------------------------- | --------: |
| Total attempted cases         |       500 |
| Valid JSON responses          |       345 |
| Failed or malformed responses |       155 |
| JSON validity rate            |       69% |
| Recorded tokens               | 1,717,177 |

The initial workload results are reported separately. The 69% JSON validity rate should not be interpreted as the overall accuracy of the model or as the aggregate result across all 2,000 cases.

Evaluation focuses on response structure and provides a foundation for further assessment of analytical correctness, evidence grounding, risk classification, and policy compliance.

## 8. Responsible AI and Security

- API credentials are stored in environment variables.
- Contract information should be handled with appropriate privacy safeguards.
- AI-generated findings should be reviewed by qualified human reviewers.
- The system is intended to assist contract review, not replace legal professionals.
- The included policy is fictional and is not legal advice.

## 9. Project Objective

The objective of Northstar Contract Intelligence is to demonstrate a practical application of domain-aligned AI in enterprise contract review.

By combining domain-specific alignment, policy-grounded analysis, structured inference, and human oversight, the project explores how specialized AI systems can support more consistent and explainable decision-making.

---

**Built using Nugen Domain-Aligned AI.**
