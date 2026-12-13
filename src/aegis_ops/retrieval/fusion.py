"""Reciprocal Rank Fusion (RRF) for combining heterogeneous retrieval rankers."""

from collections import defaultdict
from aegis_ops.domain.models import DocumentChunk, RetrievalHit


def reciprocal_rank_fusion(
    dense_hits: list[tuple[DocumentChunk, float]],
    bm25_hits: list[tuple[DocumentChunk, float]],
    rrf_k: int = 60,
    top_k: int = 12,
) -> list[RetrievalHit]:
    """Fuse dense and BM25 rankings using RRF score = sum(1 / (k + rank))."""
    scores: dict[str, float] = defaultdict(float)
    dense_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}
    rank_sources: dict[str, list[str]] = defaultdict(list)
    chunk_lookup: dict[str, DocumentChunk] = {}

    for rank, (chunk, score) in enumerate(dense_hits, start=1):
        cid = chunk.chunk_id
        chunk_lookup[cid] = chunk
        dense_scores[cid] = float(score)
        scores[cid] += 1.0 / (rrf_k + rank)
        rank_sources[cid].append(f"dense@{rank}")

    for rank, (chunk, score) in enumerate(bm25_hits, start=1):
        cid = chunk.chunk_id
        chunk_lookup[cid] = chunk
        bm25_scores[cid] = float(score)
        scores[cid] += 1.0 / (rrf_k + rank)
        rank_sources[cid].append(f"bm25@{rank}")

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [
        RetrievalHit(
            chunk=chunk_lookup[cid],
            bm25_score=round(bm25_scores.get(cid, 0.0), 5),
            dense_score=round(dense_scores.get(cid, 0.0), 5),
            rrf_score=round(scores[cid], 6),
            rerank_score=0.0,
            rank_sources=rank_sources[cid],
        )
        for cid in ordered_ids
    ]
