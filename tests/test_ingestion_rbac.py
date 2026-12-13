"""Tests for heading-aware Markdown ingestion and RBAC metadata extraction."""

from configs.settings import PROJECT_ROOT
from aegis_ops.ingestion.chunker import HeadingAwareChunker, load_knowledge_base


def test_heading_breadcrumbs_and_rbac_metadata() -> None:
    kb_dir = PROJECT_ROOT / "data" / "knowledge_base"
    chunks = load_knowledge_base(kb_dir, chunker=HeadingAwareChunker())
    assert len(chunks) >= 12

    restricted = [c for c in chunks if c.doc_id == "kb_kyc_05_restricted"]
    assert restricted, "Restricted AML document must be indexed with its metadata."
    assert restricted[0].allowed_roles == ["finance_approver", "ops_admin"]
    assert restricted[0].sensitivity == "restricted"

    settlement = [c for c in chunks if c.doc_id == "kb_settlement_01"]
    assert any(">" in c.section_path for c in settlement)
