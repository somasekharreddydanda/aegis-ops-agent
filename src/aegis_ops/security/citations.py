"""Citation groundedness and faithfulness verification against retrieved evidence."""

import re
from aegis_ops.domain.models import CitationVerification, RetrievalHit


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "will",
        "with", "per", "via", "into", "if", "must", "can", "may", "not",
    }
)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


class CitationVerifier:
    """Verifies inline [chunk_id] citations and lexical claim support."""

    _CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")

    def verify(self, response_text: str, evidence: list[RetrievalHit]) -> CitationVerification:
        """Measure sentence-level groundedness against cited retrieved chunks."""
        chunk_map = {hit.chunk.chunk_id: hit.chunk for hit in evidence}
        # Protect common abbreviations before sentence boundary splitting
        protected = re.sub(r"\b(vs|e\.g|i\.e)\.", r"\1<DOT>", response_text.strip())
        sentences = [
            s.replace("<DOT>", ".").strip()
            for s in re.split(r"\n+|(?<=[.!?])\s+", protected)
            if len(s.strip()) >= 12
        ]

        if not sentences:
            return CitationVerification(
                total_claims=0,
                supported_claims=0,
                faithfulness_score=0.0,
                cited_chunk_ids=[],
                unsupported_claims=[],
            )

        cited_ids_all: list[str] = []
        supported = 0
        unsupported: list[str] = []

        for sent in sentences:
            refs = self._CITATION_RE.findall(sent)
            valid_refs = [ref for ref in refs if ref in chunk_map]
            for ref in valid_refs:
                if ref not in cited_ids_all:
                    cited_ids_all.append(ref)

            if not valid_refs:
                unsupported.append(sent)
                continue

            claim_tokens = _content_tokens(self._CITATION_RE.sub("", sent))
            if not claim_tokens:
                supported += 1
                continue

            combined_source = " ".join(
                f"{chunk_map[ref].title} {chunk_map[ref].section_path} {chunk_map[ref].content}"
                for ref in valid_refs
            )
            source_tokens = _content_tokens(combined_source)
            overlap = len(claim_tokens & source_tokens) / max(1, len(claim_tokens))
            if overlap >= 0.25:
                supported += 1
            else:
                unsupported.append(sent)

        total = len(sentences)
        score = round(supported / total, 4) if total else 0.0
        return CitationVerification(
            total_claims=total,
            supported_claims=supported,
            faithfulness_score=score,
            cited_chunk_ids=cited_ids_all,
            unsupported_claims=unsupported,
        )
