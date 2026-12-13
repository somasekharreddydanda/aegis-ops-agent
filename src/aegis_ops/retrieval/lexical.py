"""BM25 lexical retriever with RBAC filtering and OpenSearch query DSL parity."""

import re
from typing import Any
from rank_bm25 import BM25Okapi
from aegis_ops.domain.models import DocumentChunk, UserContext


def tokenize_ops_text(text: str) -> list[str]:
    """Tokenize enterprise ops text preserving error codes, HTTP codes, and compound IDs."""
    raw_tokens = re.findall(r"[a-z0-9_+-]+", text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            parts = [p for p in re.split(r"[-_]", tok) if p]
            if len(parts) > 1:
                expanded.extend(parts)
    return expanded


class BM25LexicalRetriever:
    """In-memory BM25Okapi lexical retriever enforcing role-based access filtering."""

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None

    def index(self, chunks: list[DocumentChunk]) -> None:
        """Build BM25 corpus index over title, section breadcrumb, and chunk body."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return
        corpus_tokens = [
            tokenize_ops_text(f"{c.title} {c.section_path} {c.content}") for c in self._chunks
        ]
        self._bm25 = BM25Okapi(corpus_tokens)

    def search(self, query: str, user: UserContext, top_k: int = 12) -> list[tuple[DocumentChunk, float]]:
        """Score corpus with BM25 and return RBAC-authorized top-K chunks."""
        if not self._bm25 or not self._chunks:
            return []
        q_tokens = tokenize_ops_text(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        results: list[tuple[DocumentChunk, float]] = []
        for chunk, score in zip(self._chunks, scores, strict=True):
            if user.role not in chunk.allowed_roles and user.role != "ops_admin":
                continue
            if float(score) > 0.0:
                results.append((chunk, float(score)))

        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_k]


class OpenSearchQueryBuilder:
    """Generates OpenSearch BM25 + RBAC filter DSL for AWS production deployments."""

    @staticmethod
    def build_search_body(query: str, user: UserContext, top_k: int = 12) -> dict[str, Any]:
        bool_query: dict[str, Any] = {
            "must": [
                {
                    "multi_match": {
                        "query": query,
                        "fields": ["title^2.0", "section_path^1.5", "content"],
                        "type": "best_fields",
                    }
                }
            ]
        }
        if user.role != "ops_admin":
            bool_query["filter"] = [{"terms": {"allowed_roles": [user.role]}}]

        return {"size": top_k, "query": {"bool": bool_query}}
