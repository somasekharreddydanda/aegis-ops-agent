"""Typed application settings for AegisOps."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="AEGIS_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "local"
    log_level: str = "INFO"

    # Storage paths
    data_dir: Path = PROJECT_ROOT / "data"
    kb_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    db_path: Path = PROJECT_ROOT / "artifacts" / "aegis_ops.db"
    checkpoint_db_path: Path = PROJECT_ROOT / "artifacts" / "langgraph_checkpoints.db"
    router_model_dir: Path = PROJECT_ROOT / "artifacts" / "intent_router"

    # Retrieval & Reranking
    embedding_backend: str = "local_svd"  # local_svd | sentence_transformers | bedrock
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 256
    reranker_backend: str = "local_cross_scorer"  # local_cross_scorer | cross_encoder
    reranker_model: str = "BAAI/bge-reranker-base"
    rrf_k: int = 60
    top_k_candidates: int = 12
    top_k_retrieval: int = 5

    # Routing & Semantic Cache
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.86
    semantic_cache_ttl_seconds: int = 3600
    fast_path_confidence: float = 0.82

    # LLM Provider
    llm_provider: str = "deterministic_grounded"  # deterministic_grounded | openai_compatible | bedrock
    openai_base_url: str = ""
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"

    # Business Rules & Security
    auto_refund_limit_usd: float = 500.0
    max_settlement_adjustment_usd: float = 25000.0
    injection_risk_threshold: float = 0.65

    # Optional external infra adapters
    postgres_dsn: str = "postgresql://aegis:aegis@localhost:5432/aegis_ops"
    redis_url: str = "redis://localhost:6379/0"
    opensearch_url: str = "http://localhost:9200"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return settings
