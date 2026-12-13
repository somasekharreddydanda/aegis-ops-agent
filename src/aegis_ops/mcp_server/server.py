"""Genuine Model Context Protocol (MCP v2) tool server exposing AegisOps tools."""

from typing import Any
from mcp.server.mcpserver import MCPServer
from configs.settings import get_settings
from aegis_ops.mcp_server.tools import OperationsToolRegistry
from aegis_ops.retrieval.embeddings import create_embedder
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.reranker import create_reranker


def create_mcp_server(registry: OperationsToolRegistry | None = None) -> MCPServer:
    """Create and configure MCPServer exposing all 4 typed operational tools."""
    if registry is None:
        settings = get_settings()
        embedder = create_embedder(settings.embedding_backend, settings.embedding_model, settings.embedding_dim)
        reranker = create_reranker(settings.reranker_backend, settings.reranker_model)
        retriever = HybridRetriever(db_path=settings.db_path, embedder=embedder, reranker=reranker, rrf_k=settings.rrf_k)
        registry = OperationsToolRegistry(
            db_path=settings.db_path,
            retriever=retriever,
            max_settlement_adjustment_usd=settings.max_settlement_adjustment_usd,
        )

    mcp = MCPServer(
        name="aegis-ops-mcp",
        description="Typed, idempotent, HITL-governed enterprise payment operations tools.",
    )

    @mcp.tool()
    def lookup_merchant_account(merchant_id: str, user_role: str = "tier1_agent") -> dict[str, Any]:
        """Look up masked merchant payout status, risk tier, and compliance hold reason."""
        return registry.lookup_merchant_account(merchant_id=merchant_id, user_role=user_role).model_dump()

    @mcp.tool()
    def search_incident_runbook(query: str, user_role: str = "tier1_agent", top_k: int = 3) -> dict[str, Any]:
        """Search RBAC-filtered payment operations runbooks and escalation policies."""
        return registry.search_incident_runbook(query=query, user_role=user_role, top_k=top_k).model_dump()

    @mcp.tool()
    def create_escalation_ticket(
        merchant_id: str,
        category: str,
        severity: str,
        summary: str,
        idempotency_key: str,
        user_role: str = "tier1_agent",
    ) -> dict[str, Any]:
        """Create an idempotent P1-P4 internal escalation ticket."""
        return registry.create_escalation_ticket(
            merchant_id=merchant_id,
            category=category,
            severity=severity,
            summary=summary,
            idempotency_key=idempotency_key,
            user_role=user_role,
        ).model_dump()

    @mcp.tool()
    def execute_settlement_adjustment(
        merchant_id: str,
        amount_usd: float,
        adjustment_type: str,
        reason: str,
        idempotency_key: str,
        approved_by: str,
        approver_role: str,
    ) -> dict[str, Any]:
        """Execute an idempotent financial settlement adjustment (requires human approval)."""
        return registry.execute_settlement_adjustment(
            merchant_id=merchant_id,
            amount_usd=amount_usd,
            adjustment_type=adjustment_type,
            reason=reason,
            idempotency_key=idempotency_key,
            approved_by=approved_by,
            approver_role=approver_role,
        ).model_dump()

    return mcp


def main() -> None:
    """Run MCP server over stdio transport."""
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
