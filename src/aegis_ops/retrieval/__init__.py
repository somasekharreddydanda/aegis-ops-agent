"""Hybrid retrieval package: dense vector search, BM25 lexical search, RRF, and reranking."""

from aegis_ops.retrieval.embeddings import (
    BaseEmbedder,
    LocalSVDEmbedder,
    PgVectorSchema,
    SQLiteVectorStore,
    create_embedder,
)
from aegis_ops.retrieval.fusion import reciprocal_rank_fusion
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.lexical import BM25LexicalRetriever, OpenSearchQueryBuilder
from aegis_ops.retrieval.reranker import BaseReranker, LocalCrossScorerReranker, create_reranker

__all__ = [
    "BM25LexicalRetriever",
    "BaseEmbedder",
    "BaseReranker",
    "HybridRetriever",
    "LocalCrossScorerReranker",
    "LocalSVDEmbedder",
    "OpenSearchQueryBuilder",
    "PgVectorSchema",
    "SQLiteVectorStore",
    "create_embedder",
    "create_reranker",
    "reciprocal_rank_fusion",
]
