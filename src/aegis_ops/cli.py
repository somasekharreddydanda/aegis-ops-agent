"""CLI entrypoint for AegisOps knowledge ingestion, server launch, and diagnostics."""

import argparse
import uvicorn
from configs.settings import get_settings
from aegis_ops.ingestion.chunker import load_knowledge_base
from aegis_ops.retrieval.embeddings import create_embedder
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.reranker import create_reranker


def main() -> None:
    parser = argparse.ArgumentParser(description="AegisOps Agentic Operations CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Ingest and index knowledge base runbooks")
    serve_p = sub.add_parser("serve", help="Run FastAPI server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "ingest":
        chunks = load_knowledge_base(settings.kb_dir)
        embedder = create_embedder(settings.embedding_backend, settings.embedding_model, settings.embedding_dim)
        reranker = create_reranker(settings.reranker_backend, settings.reranker_model)
        retriever = HybridRetriever(db_path=settings.db_path, embedder=embedder, reranker=reranker)
        count = retriever.index_chunks(chunks)
        print(f"Indexed {count} heading-aware RBAC chunks into {settings.db_path}.")
    elif args.command == "serve":
        uvicorn.run("aegis_ops.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
