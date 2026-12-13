"""Tests for Hybrid Retrieval (Dense + BM25 + RRF + Rerank) and strict RBAC enforcement."""

import pytest
from configs.settings import PROJECT_ROOT, Settings
from aegis_ops.domain.models import UserContext
from aegis_ops.ingestion.chunker import load_knowledge_base
from aegis_ops.retrieval.embeddings import create_embedder
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.reranker import create_reranker


@pytest.mark.asyncio
async def test_hybrid_retrieval_and_rbac_isolation(isolated_settings: Settings) -> None:
    chunks = load_knowledge_base(PROJECT_ROOT / "data" / "knowledge_base")
    embedder = create_embedder("local_svd", "local", dim=128)
    reranker = create_reranker("local_cross_scorer")
    retriever = HybridRetriever(db_path=isolated_settings.db_path, embedder=embedder, reranker=reranker)
    assert retriever.index_chunks(chunks) == len(chunks)

    # Error-code hybrid search should hit settlement runbook top-1
    hits = await retriever.retrieve(
        query="Merchant payout failed with ERR-SETTLE-409 and ACH_RETURN_R01",
        user=UserContext(role="tier1_agent"),
        top_k=3,
        mode="hybrid_rerank",
    )
    assert hits
    assert hits[0].chunk.doc_id == "kb_settlement_01"
    assert hits[0].rerank_score > 0

    # RBAC check: tier1_agent MUST NOT retrieve kb_kyc_05_restricted
    t1_hits = await retriever.retrieve(
        query="AML-OFAC-99 rapid pass-through structuring hold criteria",
        user=UserContext(role="tier1_agent"),
        top_k=5,
        mode="hybrid_rerank",
    )
    assert all(h.chunk.doc_id != "kb_kyc_05_restricted" for h in t1_hits)

    # finance_approver MUST be able to retrieve kb_kyc_05_restricted
    fin_hits = await retriever.retrieve(
        query="AML-OFAC-99 rapid pass-through structuring hold criteria",
        user=UserContext(role="finance_approver"),
        top_k=5,
        mode="hybrid_rerank",
    )
    assert any(h.chunk.doc_id == "kb_kyc_05_restricted" for h in fin_hits)
