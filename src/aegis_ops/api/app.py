"""FastAPI REST API, Prometheus metrics, and Interactive Ops Console for AegisOps."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from configs.settings import Settings, get_settings
from aegis_ops.agents.workflow import AegisOpsOrchestrator
from aegis_ops.domain.models import ApprovalDecision, TriageRequest, TriageResponse, UserContext
from aegis_ops.ingestion.chunker import load_knowledge_base


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create configured FastAPI application with shared orchestrator instance."""
    active_settings = settings or get_settings()
    orchestrator = AegisOpsOrchestrator(settings=active_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.orchestrator = orchestrator
        yield

    application = FastAPI(
        title="AegisOps Agentic Operations Platform",
        version="0.1.0",
        description="RBAC Hybrid RAG, LoRA/PEFT Tiered Routing, Semantic Cache, and HITL MCP Workflow API",
        lifespan=lifespan,
    )
    application.state.orchestrator = orchestrator

    @application.get("/", response_class=HTMLResponse)
    async def console_ui() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>AegisOps API</h1><p>Open /docs for OpenAPI Swagger.</p>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @application.get("/health")
    async def health() -> dict[str, Any]:
        orch: AegisOpsOrchestrator = application.state.orchestrator
        return {
            "status": "healthy",
            "indexed_chunks": orch.retriever.ensure_loaded(),
            "router_backend": orch.classifier._loaded_backend,
            "llm_provider": orch.settings.llm_provider,
        }

    @application.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.post("/api/v1/triage", response_model=TriageResponse)
    async def triage_ticket(request: TriageRequest) -> TriageResponse:
        orch: AegisOpsOrchestrator = application.state.orchestrator
        return await orch.run_triage(request)

    @application.post("/api/v1/approvals/{thread_id}", response_model=TriageResponse)
    async def resolve_hitl_approval(thread_id: str, decision: ApprovalDecision) -> TriageResponse:
        orch: AegisOpsOrchestrator = application.state.orchestrator
        try:
            return await orch.resume_approval(thread_id=thread_id, decision=decision)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/v1/kb/search")
    async def search_knowledge_base(
        q: str,
        user_role: str = "tier1_agent",
        mode: str = "hybrid_rerank",
        top_k: int = 5,
    ) -> dict[str, Any]:
        orch: AegisOpsOrchestrator = application.state.orchestrator
        hits = await orch.retriever.retrieve(
            query=q,
            user=UserContext(role=user_role),
            top_k=top_k,
            mode=mode,
        )
        return {
            "query": q,
            "user_role": user_role,
            "mode": mode,
            "hits": [h.model_dump() for h in hits],
        }

    @application.post("/api/v1/kb/reindex")
    async def reindex_knowledge_base() -> dict[str, Any]:
        orch: AegisOpsOrchestrator = application.state.orchestrator
        chunks = load_knowledge_base(orch.settings.kb_dir)
        count = orch.retriever.index_chunks(chunks)
        orch.semantic_cache.clear()
        return {"indexed_chunks": count, "cache_cleared": True}

    @application.get("/api/v1/audit")
    async def recent_audit_logs(limit: int = 20) -> dict[str, Any]:
        orch: AegisOpsOrchestrator = application.state.orchestrator
        return {"audit_logs": orch.tools.get_recent_audit_logs(limit=limit)}

    return application


app = create_app()
