# AegisOps System & Data Architecture

## 1. End-to-End Request Lifecycle

```mermaid
flowchart LR
    T[Inbound Ops Ticket] --> G[Guardrails: PII Masker + Injection Detector]
    G -->|Blocked| BLK[Quarantine Audit & Exit $0.00]
    G -->|Allowed| C{RBAC Semantic Cache}
    C -->|Hit >= 0.86| OUT[Cached Grounded Response]
    C -->|Miss| R[Intent Classifier + Complexity Tier Router]
    R --> HR[Async Hybrid Retriever: RBAC Filter -> Dense + BM25 -> RRF -> Reranker]
    HR --> P[Typed MCP Tool Planner]
    P --> S[Execute Read/Safe Idempotent Tools]
    S -->|Requires Financial Mutation| HITL[LangGraph SQLite Checkpoint & Interrupt]
    HITL -->|Approved by finance_approver| MUT[Idempotent Settlement Adjustment]
    S -->|Routine| SYN[Citation-Grounded Synthesizer + Faithfulness Verifier]
    MUT --> SYN
    SYN --> OUT
```

## 2. Clean Architecture Layers

- **Domain (`src/aegis_ops/domain/`)**: Framework-agnostic Pydantic contracts (`TriageRequest`, `DocumentChunk`, `RetrievalHit`, `ToolExecutionResult`, `CitationVerification`, `TriageResponse`).
- **Ingestion (`src/aegis_ops/ingestion/`)**: Heading-aware Markdown/Docling chunker emitting hierarchical breadcrumbs and YAML RBAC metadata (`allowed_roles`, `department`, `sensitivity`).
- **Retrieval (`src/aegis_ops/retrieval/`)**: Strategy-patterned dense embedder (`LocalSVDEmbedder`, `SentenceTransformerEmbedder`, `BedrockEmbedder`), `BM25LexicalRetriever`, Reciprocal Rank Fusion (`rrf_k=60`), and second-stage cross-scorer / Cross-Encoder reranking.
- **Routing (`src/aegis_ops/routing/`)**: Dual-backend `IntentRouterClassifier` (Calibrated TF-IDF + LoRA/PEFT Transformer), RBAC-partitioned `RBACSemanticCache`, and `TieredModelRouter`.
- **Agents & MCP (`src/aegis_ops/agents/`, `src/aegis_ops/mcp_server/`)**: `MCPServer` exposing 4 typed tools backed by `IdempotencyStore` and SQLite operational ledger, orchestrated by `AegisOpsOrchestrator` on LangGraph `StateGraph` with `AsyncSqliteSaver`.
- **API & Observability (`src/aegis_ops/api/`, `src/aegis_ops/observability/`)**: Async FastAPI REST endpoints, interactive dark-mode Ops Console UI (`/`), JSON structured logs, and Prometheus metrics (`/metrics`).
