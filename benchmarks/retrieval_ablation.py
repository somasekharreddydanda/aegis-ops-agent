"""Retrieval ablation benchmark: BM25 vs. Dense vs. Hybrid RRF vs. Hybrid RRF + Cross-Encoder Rerank."""

import asyncio
import json
import math
import time
from configs.settings import PROJECT_ROOT, get_settings
from aegis_ops.domain.models import UserContext
from aegis_ops.ingestion.chunker import load_knowledge_base
from aegis_ops.retrieval.embeddings import create_embedder
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.reranker import create_reranker


def _ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    dcg = 0.0
    for idx, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


async def run_ablation() -> dict:
    settings = get_settings()
    eval_path = settings.data_dir / "eval" / "golden_eval.jsonl"
    if not eval_path.exists():
        from pipelines.generate_datasets import generate_all

        generate_all(settings.data_dir)

    cases = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retrieval_cases = [c for c in cases if c.get("expected_chunk_ids")]

    chunks = load_knowledge_base(settings.kb_dir)
    embedder = create_embedder(settings.embedding_backend, settings.embedding_model, settings.embedding_dim)
    reranker = create_reranker(settings.reranker_backend, settings.reranker_model)
    retriever = HybridRetriever(db_path=settings.db_path, embedder=embedder, reranker=reranker, rrf_k=settings.rrf_k)
    retriever.index_chunks(chunks)

    modes = ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
    summary: dict[str, dict] = {}

    for mode in modes:
        r1, r3, r5, mrr_list, ndcg_list, lat_list = [], [], [], [], [], []
        for case in retrieval_cases:
            query = f"{case['subject']} {case['body']}"
            user = UserContext(role=case["user_role"])
            expected = set(case["expected_chunk_ids"])

            t0 = time.perf_counter()
            hits = await retriever.retrieve(query=query, user=user, top_k=5, candidate_k=12, mode=mode)
            lat_list.append((time.perf_counter() - t0) * 1000.0)

            ranked_ids = [h.chunk.chunk_id for h in hits]
            r1.append(1.0 if any(cid in expected for cid in ranked_ids[:1]) else 0.0)
            r3.append(1.0 if any(cid in expected for cid in ranked_ids[:3]) else 0.0)
            r5.append(1.0 if any(cid in expected for cid in ranked_ids[:5]) else 0.0)

            rr = 0.0
            for idx, cid in enumerate(ranked_ids[:5], start=1):
                if cid in expected:
                    rr = 1.0 / idx
                    break
            mrr_list.append(rr)
            ndcg_list.append(_ndcg_at_k(ranked_ids, expected, k=5))

        summary[mode] = {
            "cases": len(retrieval_cases),
            "recall_at_1": round(sum(r1) / len(r1), 4),
            "recall_at_3": round(sum(r3) / len(r3), 4),
            "recall_at_5": round(sum(r5) / len(r5), 4),
            "mrr_at_5": round(sum(mrr_list) / len(mrr_list), 4),
            "ndcg_at_5": round(sum(ndcg_list) / len(ndcg_list), 4),
            "mean_latency_ms": round(sum(lat_list) / len(lat_list), 3),
        }

    results_dir = PROJECT_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "retrieval_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = asyncio.run(run_ablation())
    print(json.dumps(res, indent=2))
