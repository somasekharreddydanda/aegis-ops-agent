"""Heading-aware document ingestion with RBAC metadata extraction and Docling adapter."""

import re
from pathlib import Path
import yaml
from aegis_ops.domain.models import DocumentChunk


class HeadingAwareChunker:
    """Splits structured Markdown/Docling text along headings while preserving RBAC metadata."""

    _FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
    _HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")

    def __init__(self, max_chars: int = 900, overlap_chars: int = 120) -> None:
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def parse_markdown_file(self, path: Path) -> list[DocumentChunk]:
        """Parse a Markdown runbook with optional YAML frontmatter into RBAC-tagged chunks."""
        raw = path.read_text(encoding="utf-8")
        meta: dict = {}
        body = raw

        fm_match = self._FRONTMATTER_RE.match(raw)
        if fm_match:
            loaded = yaml.safe_load(fm_match.group(1)) or {}
            if isinstance(loaded, dict):
                meta = loaded
            body = fm_match.group(2)

        doc_id = str(meta.get("doc_id") or path.stem)
        title = str(meta.get("title") or path.stem.replace("_", " ").title())
        allowed_roles = list(
            meta.get("allowed_roles")
            or ["tier1_agent", "tier2_specialist", "finance_approver", "ops_admin"]
        )
        department = str(meta.get("department") or "general")
        sensitivity = str(meta.get("sensitivity") or "internal")

        sections = self._extract_sections(body, default_title=title)
        chunks: list[DocumentChunk] = []
        chunk_counter = 0

        for section_path, section_text in sections:
            cleaned = section_text.strip()
            if not cleaned:
                continue
            for piece in self._split_with_overlap(cleaned):
                chunk_counter += 1
                chunk_id = f"{doc_id}::c{chunk_counter:02d}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        title=title,
                        section_path=section_path,
                        content=piece,
                        allowed_roles=allowed_roles,
                        department=department,
                        sensitivity=sensitivity,
                        token_estimate=max(1, len(piece.split())),
                        metadata={"source_file": path.name},
                    )
                )
        return chunks

    def parse_binary_with_docling(self, path: Path, allowed_roles: list[str] | None = None) -> list[DocumentChunk]:
        """Optional Docling adapter for PDF/DOCX ingestion when cloud extras are installed."""
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Docling is an optional [cloud] dependency. Install `aegis-ops-agent[cloud]` "
                "for binary PDF/DOCX conversion, or ingest Markdown runbooks directly."
            ) from exc

        converter = DocumentConverter()
        result = converter.convert(str(path))
        markdown_text = result.document.export_to_markdown()
        temp_meta = {
            "doc_id": path.stem,
            "title": path.stem.replace("_", " ").title(),
            "allowed_roles": allowed_roles or ["tier1_agent", "tier2_specialist", "ops_admin"],
        }
        header = "---\n" + yaml.safe_dump(temp_meta) + "---\n"
        virtual_path = path.with_suffix(".md")
        raw_sections = self._extract_sections(markdown_text, default_title=temp_meta["title"])
        chunks: list[DocumentChunk] = []
        for idx, (section_path, text) in enumerate(raw_sections, start=1):
            if not text.strip():
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.stem}::c{idx:02d}",
                    doc_id=path.stem,
                    title=temp_meta["title"],
                    section_path=section_path,
                    content=text.strip(),
                    allowed_roles=temp_meta["allowed_roles"],
                    token_estimate=max(1, len(text.split())),
                    metadata={"source_file": virtual_path.name, "parser": "docling", "header": len(header)},
                )
            )
        return chunks

    def _extract_sections(self, body: str, default_title: str) -> list[tuple[str, str]]:
        """Group markdown lines under hierarchical heading breadcrumbs."""
        stack: list[tuple[int, str]] = [(1, default_title)]
        buffer: list[str] = []
        sections: list[tuple[str, str]] = []

        def flush() -> None:
            text = "\n".join(buffer).strip()
            if text:
                breadcrumb = " > ".join(name for _, name in stack)
                sections.append((breadcrumb, text))
            buffer.clear()

        for line in body.splitlines():
            heading = self._HEADING_RE.match(line)
            if heading:
                flush()
                level = len(heading.group(1))
                name = heading.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, name))
            else:
                buffer.append(line)

        flush()
        return sections

    def _split_with_overlap(self, text: str) -> list[str]:
        """Split long sections along sentence boundaries with bounded character overlap."""
        if len(text) <= self.max_chars:
            return [text]

        sentences = re.split(r"(?<=[.!?])\s+", text)
        pieces: list[str] = []
        current: list[str] = []
        current_len = 0

        for sent in sentences:
            sent_len = len(sent) + 1
            if current and current_len + sent_len > self.max_chars:
                joined = " ".join(current).strip()
                pieces.append(joined)
                tail = joined[-self.overlap_chars :].strip()
                current = [tail, sent] if tail else [sent]
                current_len = sum(len(x) + 1 for x in current)
            else:
                current.append(sent)
                current_len += sent_len

        if current:
            pieces.append(" ".join(current).strip())
        return pieces


def load_knowledge_base(kb_dir: Path, chunker: HeadingAwareChunker | None = None) -> list[DocumentChunk]:
    """Load and chunk all Markdown knowledge base runbooks from directory."""
    if not kb_dir.exists():
        return []
    active_chunker = chunker or HeadingAwareChunker()
    all_chunks: list[DocumentChunk] = []
    for md_path in sorted(kb_dir.glob("*.md")):
        all_chunks.extend(active_chunker.parse_markdown_file(md_path))
    return all_chunks
