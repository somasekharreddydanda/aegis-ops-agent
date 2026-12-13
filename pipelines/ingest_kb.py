"""Ingest Markdown knowledge base into AegisOps SQLite dense + BM25 hybrid index."""

from configs.settings import get_settings
from aegis_ops.ingestion.chunker import load_knowledge_base
from aegis_ops.retrieval.embeddings import create_embedder
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.reranker import create_reranker


def main() -> None:
    settings = get_settings()
    chunks = load_knowledge_base(settings.kb_dir)
    embedder = create_embedder(settings.embedding_backend, settings.embedding_model, settings.embedding_dim)
    reranker = create_reranker(settings.reranker_backend, settings.reranker_model)
    retriever = HybridRetriever(db_path=settings.db_path, embedder=embedder, reranker=reranker, rrf_k=settings.rrf_k)
    count = retriever.index_chunks(chunks)
    print(f"Ingested {count} RBAC-tagged chunks from {settings.kb_dir} -> {settings.db_path}")


if __name__ == "__main__":
    main()
