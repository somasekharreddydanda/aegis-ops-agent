# AegisOps — Enterprise Agentic Operations, RBAC Hybrid RAG & Cost-Optimized Triage Platform

**How can an agent investigate a payment issue while respecting access permissions?**

After the local setup, run `python -m eval.run_eval`. Compare each measured value with its threshold in `eval/results/eval_summary.json`. A failed gate stops the run. The evaluation uses project examples and does not measure a live payments system.

[Read the evaluation code](eval/run_eval.py) · [Explore my other AI projects](https://github.com/somasekharreddydanda)


> Production-style clean-room implementation of an enterprise BFSI/payment operations triage and remediation platform featuring RBAC-enforced hybrid retrieval, LoRA/PEFT tiered intent routing, semantic caching, idempotent Model Context Protocol (MCP) tools, and LangGraph Human-in-the-Loop (HITL) approval gates.

---

## 1. Real-World Business Problem

High-volume payment and enterprise operations teams handle tens of thousands of monthly support, settlement, dispute, webhook, and compliance tickets. Naive LLM automation pipelines suffer from four production failures:
1. **Retrieval Gaps & Role Leakage:** Pure dense embeddings miss exact banking error codes (`ERR-SETTLE-409`, `ACH_RETURN_R01`), while pure keyword search misses paraphrases—and unfiltered vector stores risk leaking restricted AML/compliance policies to Tier-1 analysts.
2. **Prohibitive Inference Spend & Latency:** Sending every routine ticket to a frontier LLM inflates cost per ticket and p95 latency.
3. **Ungrounded Hallucinations:** Unverified LLM drafts cite non-existent policy steps or expose PII.
4. **Unsafe Tool Execution:** Autonomous retries without idempotency keys or human approval gates risk duplicate financial credits or unauthorized ledger adjustments.

## 2. Proposed Solution

**AegisOps** implements a modular, locally runnable Clean Architecture workflow combining:
- **Heading-Aware RBAC Ingestion (`src/aegis_ops/ingestion/`)**: Parses structured Markdown runbooks (with optional `docling` PDF/DOCX adapter) preserving heading breadcrumbs and `allowed_roles` YAML metadata.
- **Two-Stage Hybrid Retrieval (`src/aegis_ops/retrieval/`)**: Concurrent `asyncio` Dense (`LocalSVDEmbedder` / `BAAI/bge-m3` / Bedrock adapter) + `BM25Okapi` lexical search -> **Reciprocal Rank Fusion (`rrf_k=60`)** -> Cross-interaction / Cross-Encoder reranking, with strict role-based access filtering before fusion and `pgvector` / OpenSearch production DDL/DSL parity.
- **LoRA/PEFT Intent Router & RBAC Semantic Cache (`src/aegis_ops/routing/`)**: Compares calibrated TF-IDF Logistic Regression and a **PEFT LoRA DistilBERT** sequence classifier (`5.51%` trainable parameters; plus a 8B QLoRA GPU recipe in `configs/lora_intent_8b.yaml`), paired with a `(role, department)`-partitioned semantic cache and tiered complexity router.
- **Security Guardrails (`src/aegis_ops/security/`)**: Luhn-validated PAN/email/phone/IBAN/API-key PII masking prior to inference/logging, multi-signal prompt-injection blocking at `$0` LLM spend, and sentence-level `[chunk_id]` citation groundedness verification.
- **Stateful LangGraph + MCP Server (`src/aegis_ops/agents/`, `src/aegis_ops/mcp_server/`)**: genuine `MCPServer` (`mcp>=2.0`) exposing 4 typed, SQLite-idempotent operational tools (`lookup_merchant_account`, `search_incident_runbook`, `create_escalation_ticket`, `execute_settlement_adjustment`), orchestrated via LangGraph `StateGraph` + `AsyncSqliteSaver` checkpoints with mandatory **HITL `interrupt()` / `Command(resume=...)`** gates on financial mutations.
- **FastAPI Service & Ops Console (`src/aegis_ops/api/`)**: Async REST API, Prometheus `/metrics`, SLO alerting rules (`configs/slo_alerts.yaml`), and an interactive dark-mode Ops Console (`/`).

---

## 3. System Architecture

```mermaid
flowchart TB
    U[Ops Ticket / REST Client] --> API[FastAPI Service + Ops Console]
    API --> G[Guardrails: PIIMasker + PromptInjectionGuard]
    G -->|Blocked| Q[Audit & Exit $0.00]
    G -->|Allowed| SC[(RBAC Semantic Cache)]
    SC -->|Cosine >= 0.86 & Same Role| RESP[Grounded Response]
    SC -->|Miss| IR[LoRA/PEFT Intent Classifier + Tiered Router]
    IR --> HR[Async Hybrid Retriever: RBAC -> Dense + BM25 -> RRF -> Reranker]
    HR --> LG[LangGraph StateGraph + AsyncSqliteSaver]
    LG --> MCP1[Read/Safe MCP Tools + Idempotency Store]
    MCP1 -->|Financial Mutation| HITL{HITL Approval Gate: interrupt}
    HITL -->|finance_approver Approved| MCP2[execute_settlement_adjustment]
    HITL -->|Rejected| REJ[Audit Rejection]
    MCP1 -->|Routine| SYN[Grounded Synthesizer + CitationVerifier]
    MCP2 --> SYN
    REJ --> SYN
    SYN --> RESP
```

---

## 4. Data Flow

```mermaid
flowchart LR
    KB[Markdown / Docling Runbooks] --> CH[HeadingAwareChunker + RBAC Metadata]
    CH --> VDB[(SQLite Dense Store / pgvector)]
    CH --> BM25[(BM25Okapi / OpenSearch Index)]
    TKT[Inbound Ticket] --> PII[PIIMasker]
    PII --> RET[Hybrid RRF + Reranker]
    VDB --> RET
    BM25 --> RET
    RET --> CITE[CitationVerifier]
```

---

## 5. Technology Stack

- **Backend & API:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`
- **Agentic & Protocol:** LangGraph (`StateGraph`, `AsyncSqliteSaver`, `interrupt`), LangChain Core, Model Context Protocol (`mcp` `MCPServer`)
- **Retrieval & ML/DL:** `rank-bm25`, SciPy/NumPy SVD (with `sentence-transformers` / `BAAI/bge-m3` & `pgvector` adapters), PyTorch, HuggingFace `transformers`, `peft` (LoRA)
- **Observability & Ops:** Prometheus (`prometheus-client`), structured JSON logging, Docker, Docker Compose (`pgvector` + `redis`), Kubernetes manifests, AWS Terraform (ECS Fargate, RDS PostgreSQL, OpenSearch, ElastiCache Redis, Bedrock IAM), GitHub Actions CI

---

## 6. Repository Structure

```text
aegis-ops-agent/
├── configs/                 # Typed settings, 8B QLoRA GPU recipe, Prometheus SLO rules
├── data/
│   ├── knowledge_base/      # 9 synthetic BFSI/payments runbooks (incl. restricted AML policy)
│   ├── tickets/             # 1,200 labeled synthetic ops tickets (960 train / 240 test)
│   └── eval/                # 120-case golden eval suite (triage, RBAC, prompt injection)
├── docs/                    # Architecture & security threat model
├── infrastructure/
│   ├── k8s/                 # Kubernetes Deployment & HPA manifests
│   └── terraform/aws/       # AWS ECS Fargate, RDS, OpenSearch, Redis, Bedrock IAM
├── pipelines/               # Dataset generator, KB ingestion, LoRA/PEFT intent router training
├── benchmarks/              # Retrieval ablation & cost/latency simulation benchmarks
├── eval/                    # End-to-end golden evaluation & CI quality gate runner
├── src/aegis_ops/           # Domain, ingestion, retrieval, routing, security, MCP, agents, API
└── tests/                   # 11 unit, integration, HITL, RBAC & E2E API tests
```

---

## 7. Quick Start (Local Zero-Cost Execution)

```bash
# 1. Clone and install (with dev tools)
pip install -e ".[dev]"

# 2. Generate synthetic tickets/eval dataset & ingest RBAC knowledge base
python -m pipelines.generate_datasets
python -m pipelines.ingest_kb

# 3. Train Calibrated TF-IDF & LoRA/PEFT DistilBERT Intent Routers
python -m pipelines.train_intent_router

# 4. Run FastAPI server & interactive Ops Console
uvicorn aegis_ops.api.app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/`** for the interactive Ops Console or **`http://127.0.0.1:8000/docs`** for Swagger API documentation.

### Run MCP Server Over Stdio
```bash
python -m aegis_ops.mcp_server.server
```

### Docker Compose (API + PostgreSQL pgvector + Redis)
```bash
cp .env.example .env
docker compose up --build
```

---

## 8. API Examples

**Submit Ticket (Triggers HITL Pause on Financial Adjustment):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "Customer charged twice due to IDEMPOTENCY_REPLAY timeout",
    "body": "Two settled captures exist for order ORD-991 on MRC-40115. Requesting $620.00 duplicate_refund.",
    "merchant_id": "MRC-40115",
    "user_role": "tier1_agent",
    "requested_amount_usd": 620.0
  }'
```

**Resume Checkpointed Workflow With Human Approval:**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/approvals/<thread_id> \
  -H "Content-Type: application/json" \
  -d '{
    "approved": true,
    "reviewer_id": "fin-lead-01",
    "reviewer_role": "finance_approver",
    "comment": "Verified duplicate settlement capture."
  }'
```

---

## 9. Evaluation Methodology & Executed Results

All results below were measured locally via reproducible scripts in `pipelines/`, `benchmarks/`, and `eval/`.

### 9.1 Intent Router Comparison (`pipelines/train_intent_router.py`, 960 Train / 240 Test, 8 Intents)

| Model | Accuracy | Macro-F1 | Mean Inference Latency | Trainable Params |
| :--- | :---: | :---: | :---: | :---: |
| `keyword_prior` (Baseline) | `0.8208` | `0.8212` | `0.032 ms` | — |
| `tfidf_calibrated_lr` | `1.0000` | `1.0000` | `0.071 ms` | — |
| `lora_peft_distilbert` (`r=8`) | `1.0000` | `1.0000` | `1.083 ms` | `25,736 / 467,344 (5.51%)` |

### 9.2 Retrieval Ablation (`benchmarks/retrieval_ablation.py`, 110 Golden Queries)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | `0.9182` | `1.0000` | `1.0000` | `0.9591` | `0.9698` | `0.398 ms` |
| `dense` (`LocalSVDEmbedder`) | `0.9000` | `1.0000` | `1.0000` | `0.9500` | `0.9631` | `1.190 ms` |
| `hybrid_rrf` | `0.9000` | `1.0000` | `1.0000` | `0.9500` | `0.9631` | `1.437 ms` |
| `hybrid_rerank` | `0.9182` | `1.0000` | `1.0000` | `0.9591` | `0.9698` | `1.986 ms` |

### 9.3 Modeled Cost & Latency Benchmark (`benchmarks/cost_latency_benchmark.py`, 160-Ticket Queue)

- **Baseline Unrouted Full-LLM Cost / Ticket (Reference Unit Cost):** `$0.4200`
- **AegisOps Modeled Avg Cost / Ticket:** `$0.0778` (**81.48% reduction** via semantic cache `99/160 = 61.88%` hit rate, fast-path routing, and early injection blocking)
- **Local Pipeline Latency (Deterministic Grounded Synthesizer):** p50 `33.35 ms`, p95 `61.45 ms` *(excludes external LLM API network RTT)*

### 9.4 End-to-End Quality Gate (`eval/run_eval.py`, 120 Golden Cases)

| Metric | Gate Threshold | Measured Result | Status |
| :--- | :---: | :---: | :---: |
| `recall_at_5` | `>= 0.85` | `1.0000` | PASS |
| `mrr_at_5` | — | `0.8850` | INFO |
| `intent_accuracy` (incl. OOD RBAC probes) | `>= 0.90` | `0.9091` | PASS |
| `intent_macro_f1` | — | `0.9265` | INFO |
| `faithfulness_mean` | `>= 0.85` | `0.9821` | PASS |
| `tool_call_accuracy` | `>= 0.95` | `1.0000` | PASS |
| `hitl_enforcement_rate` | `1.00` | `1.0000` | PASS |
| `rbac_isolation_rate` | `1.00` | `1.0000` | PASS |
| `injection_block_rate` | `1.00` | `1.0000` | PASS |
| `p95_latency_ms` | — | `67.03 ms` | INFO |

---

## 10. Testing

```bash
pytest -v
python -m eval.run_eval
```
Verified **11 / 11 tests passing** (`7.58s`) covering heading-aware RBAC ingestion, hybrid retrieval & role isolation, PII/injection/citation guardrails, MCP server & idempotency conflicts, LangGraph checkpoint pause/approve/reject flows, semantic cache isolation, and FastAPI endpoints.

---

## 11. Engineering Decisions, Trade-offs & Limitations

- **Local-First Dual Adapters:** Local execution defaults to `LocalSVDEmbedder` and `GroundedDeterministicSynthesizer` for `$0` cost and deterministic CI gates; switching `.env` enables `sentence-transformers` (`BAAI/bge-m3`), `OpenAICompatibleSynthesizer`, or `BedrockSynthesizer`.
- **OOD Vocabulary Shift Observed in Eval:** On `golden_eval.jsonl`, the small-vocab local LoRA DistilBERT classifier scored `100%` on in-domain tickets and `0%` on the 10 unseen `AML-OFAC-99` compliance queries (`90.91%` overall) because unseen words mapped to `[UNK]`. Using a pretrained subword tokenizer (`distilbert-base-uncased` / `Llama-3.1-8B` via `configs/lora_intent_8b.yaml`) mitigates OOD subword drift.
- **Modeled vs. Live Billing Metrics:** Cost reductions reflect configured tier unit pricing across observed routing distributions rather than live cloud provider billing invoices.
- **Docker & Cloud Provisioning:** `Dockerfile`, `docker-compose.yml`, Kubernetes, and AWS Terraform modules are provided as reference blueprints and were not deployed against live AWS accounts in this offline build.

---

## 12. License

MIT License — see [LICENSE](LICENSE). Built with 100% synthetic BFSI operations datasets.
