"""Cross-encoder and cross-feature reranking for second-stage precision refinement."""

from abc import ABC, abstractmethod
import re
from aegis_ops.domain.models import RetrievalHit
from aegis_ops.retrieval.lexical import tokenize_ops_text


class BaseReranker(ABC):
    """Second-stage reranker scoring (query, chunk) pairs jointly."""

    @abstractmethod
    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        """Return hits sorted by cross-interaction relevance score."""


class LocalCrossScorerReranker(BaseReranker):
    """Deterministic cross-interaction reranker emphasizing exact policy codes, headings & bigrams."""

    _CODE_RE = re.compile(r"\b(?:[A-Z]{2,}[_-][A-Z0-9_-]+|ERR[-_]?\d+|HTTP[_ ]?\d{3}|T\+\d|R\d{2})\b")

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        if not hits:
            return []

        q_tokens = set(tokenize_ops_text(query))
        q_codes = {m.group(0).lower() for m in self._CODE_RE.finditer(query)}
        q_words = re.findall(r"[a-z0-9_+-]+", query.lower())
        q_bigrams = {f"{a} {b}" for a, b in zip(q_words, q_words[1:])}

        reranked: list[RetrievalHit] = []
        max_rrf = max((h.rrf_score for h in hits), default=1.0) or 1.0

        for hit in hits:
            chunk = hit.chunk
            full_text = f"{chunk.title} {chunk.section_path} {chunk.content}".lower()
            doc_tokens = set(tokenize_ops_text(full_text))
            section_tokens = set(tokenize_ops_text(f"{chunk.title} {chunk.section_path}"))

            # Pairwise interaction signals
            token_coverage = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            heading_alignment = len(q_tokens & section_tokens) / max(1, len(q_tokens))
            bigram_hits = sum(1 for bg in q_bigrams if bg in full_text) / max(1, len(q_bigrams))
            code_hits = (
                sum(1 for code in q_codes if code in full_text) / len(q_codes)
                if q_codes
                else 0.0
            )
            norm_rrf = hit.rrf_score / max_rrf

            score = (
                0.32 * norm_rrf
                + 0.28 * token_coverage
                + 0.18 * heading_alignment
                + 0.12 * bigram_hits
                + 0.10 * code_hits
            )
            updated = hit.model_copy(update={"rerank_score": round(float(score), 6)})
            reranked.append(updated)

        reranked.sort(key=lambda h: h.rerank_score, reverse=True)
        return reranked[:top_k]


class HFCrossEncoderReranker(BaseReranker):
    """HuggingFace Transformers Cross-Encoder reranker (e.g., BAAI/bge-reranker-base)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.eval()

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        if not hits:
            return []
        import torch

        self._load()
        pairs = [[query, f"{h.chunk.section_path}\n{h.chunk.content}"] for h in hits]
        with torch.no_grad():
            inputs = self._tokenizer(
                pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            logits = self._model(**inputs).logits.view(-1).float().tolist()

        updated = [
            hit.model_copy(update={"rerank_score": round(float(score), 6)})
            for hit, score in zip(hits, logits, strict=True)
        ]
        updated.sort(key=lambda h: h.rerank_score, reverse=True)
        return updated[:top_k]


def create_reranker(backend: str, model_name: str = "BAAI/bge-reranker-base") -> BaseReranker:
    """Factory creating configured second-stage reranker."""
    if backend == "cross_encoder":
        return HFCrossEncoderReranker(model_name=model_name)
    return LocalCrossScorerReranker()
