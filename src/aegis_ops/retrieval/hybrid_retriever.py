"""Asynchronous hybrid retrieval orchestrator (Dense + BM25 + RRF + Cross-Encoder Reranking)."""

import asyncio
from pathlib import Path
from aegis_ops.domain.models import DocumentChunk, RetrievalHit, UserContext
from aegis_ops.retrieval.embeddings import BaseEmbedder, LocalSVDEmbedder, SQLiteVectorStore
from aegis_ops.retrieval.fusion import reciprocal_rank_fusion
from aegis_ops.retrieval.lexical import BM25LexicalRetriever
from aegis_ops.retrieval.reranker import BaseReranker, LocalCrossScorerReranker


class HybridRetriever:
    """Two-stage RBAC-aware hybrid retriever supporting ablation modes."""

    def __init__(
        self,
        db_path: Path,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = SQLiteVectorStore(db_path=db_path)
        self.embedder = embedder or LocalSVDEmbedder(dim=256)
        self.lexical = BM25LexicalRetriever()
        self.reranker = reranker or LocalCrossScorerReranker()
        self.rrf_k = rrf_k
        self._chunk_count = 0

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Fit embedder/BM25 over chunks and persist dense index in SQLite."""
        texts = [f"{c.title}\n{c.section_path}\n{c.content}" for c in chunks]
        self.embedder.fit(texts)
        embeddings = self.embedder.embed_documents(texts)
        self.vector_store.upsert_chunks(chunks, embeddings)
        self.lexical.index(chunks)
        self._chunk_count = len(chunks)
        return len(chunks)

    def ensure_loaded(self) -> int:
        """Ensure in-memory lexical index and embedder are hydrated from persisted SQLite chunks."""
        if self._chunk_count > 0:
            return self._chunk_count
        chunks = self.vector_store.load_all_chunks()
        if chunks:
            texts = [f"{c.title}\n{c.section_path}\n{c.content}" for c in chunks]
            self.embedder.fit(texts)
            self.lexical.index(chunks)
            self._chunk_count = len(chunks)
        return self._chunk_count

    async def retrieve(
        self,
        query: str,
        user: UserContext,
        top_k: int = 5,
        candidate_k: int = 12,
        mode: str = "hybrid_rerank",
    ) -> list[RetrievalHit]:
        """Run dense + BM25 search concurrently with RBAC filtering, RRF, and reranking.

        Modes: 'bm25', 'dense', 'hybrid_rrf', 'hybrid_rerank'.
        """
        self.ensure_loaded()
        if self._chunk_count == 0:
            return []

        def _run_dense() -> list[tuple[DocumentChunk, float]]:
            if mode == "bm25":
                return []
            q_vec = self.embedder.embed_query(query)
            return self.vector_store.search_dense(q_vec, user=user, top_k=candidate_k)

        def _run_bm25() -> list[tuple[DocumentChunk, float]]:
            if mode == "dense":
                return []
            return self.lexical.search(query, user=user, top_k=candidate_k)

        dense_hits, bm25_hits = await asyncio.gather(
            asyncio.to_thread(_run_dense),
            asyncio.to_thread(_run_bm25),
        )

        if mode == "bm25":
            return [
                RetrievalHit(
                    chunk=chunk,
                    bm25_score=round(score, 5),
                    rank_sources=[f"bm25@{idx}"],
                )
                for idx, (chunk, score) in enumerate(bm25_hits[:top_k], start=1)
            ]

        if mode == "dense":
            return [
                RetrievalHit(
                    chunk=chunk,
                    dense_score=round(score, 5),
                    rank_sources=[f"dense@{idx}"],
                )
                for idx, (chunk, score) in enumerate(dense_hits[:top_k], start=1)
            ]

        fused = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            rrf_k=self.rrf_k,
            top_k=candidate_k if mode == "hybrid_rerank" else top_k,
        )
        if mode == "hybrid_rrf":
            return fused[:top_k]

        return await asyncio.to_thread(self.reranker.rerank, query, fused, top_k)
