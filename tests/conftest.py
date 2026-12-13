"""Shared pytest fixtures creating isolated temp SQLite & checkpoint DBs per test module."""

from pathlib import Path
import pytest
from configs.settings import PROJECT_ROOT, Settings


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings pointing to tmp_path DBs while sharing KB & trained router if present."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=PROJECT_ROOT / "data",
        kb_dir=PROJECT_ROOT / "data" / "knowledge_base",
        artifacts_dir=artifacts,
        db_path=artifacts / "test_aegis.db",
        checkpoint_db_path=artifacts / "test_checkpoints.db",
        router_model_dir=PROJECT_ROOT / "artifacts" / "intent_router",
    )
