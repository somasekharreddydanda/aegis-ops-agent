"""RBAC-partitioned semantic cache preventing cross-role knowledge leakage."""

from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
import numpy as np
from aegis_ops.domain.models import TriageResponse, UserContext
from aegis_ops.retrieval.embeddings import BaseEmbedder


class RBACSemanticCache:
    """Cosine-similarity semantic response cache isolated by (role, department) and TTL."""

    def __init__(
        self,
        db_path: Path,
        embedder: BaseEmbedder,
        similarity_threshold: float = 0.86,
        ttl_seconds: int = 3600,
    ) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    cache_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_role TEXT NOT NULL,
                    department TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    response_json TEXT NOT NULL,
                    created_epoch REAL NOT NULL
                )
                """
            )
            conn.commit()

    def lookup(self, query_text: str, user: UserContext) -> tuple[TriageResponse | None, float]:
        """Return cached response only if RBAC scope matches, TTL is valid, and cosine >= threshold."""
        q_vec = self.embedder.embed_query(query_text)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return None, 0.0
        q_unit = q_vec / q_norm
        now_epoch = datetime.now(UTC).timestamp()

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT cache_id, embedding_blob, response_json, created_epoch
                FROM semantic_cache
                WHERE user_role = ? AND department = ?
                """,
                (user.role, user.department),
            ).fetchall()

        best_score = 0.0
        best_payload: str | None = None
        expired_ids: list[int] = []

        for row in rows:
            age = now_epoch - float(row["created_epoch"])
            if age > self.ttl_seconds:
                expired_ids.append(int(row["cache_id"]))
                continue
            vec = np.frombuffer(row["embedding_blob"], dtype=np.float32)
            if vec.shape[0] != q_unit.shape[0]:
                continue
            sim = float(np.dot(q_unit, vec))
            if sim > best_score:
                best_score = sim
                best_payload = str(row["response_json"])

        if expired_ids:
            with self._connect() as conn:
                conn.executemany(
                    "DELETE FROM semantic_cache WHERE cache_id = ?",
                    [(cid,) for cid in expired_ids],
                )
                conn.commit()

        if best_payload is not None and best_score >= self.similarity_threshold:
            return TriageResponse.model_validate_json(best_payload), round(best_score, 4)
        return None, round(best_score, 4)

    def store(self, query_text: str, user: UserContext, response: TriageResponse) -> None:
        """Persist completed read-safe responses in RBAC-partitioned semantic cache."""
        if response.status != "completed" or response.injection_assessment.is_suspicious:
            return
        q_vec = self.embedder.embed_query(query_text)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return
        q_unit = (q_vec / q_norm).astype(np.float32)
        now_epoch = datetime.now(UTC).timestamp()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    user_role, department, query_text, embedding_blob, response_json, created_epoch
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user.role,
                    user.department,
                    query_text,
                    q_unit.tobytes(),
                    response.model_dump_json(),
                    now_epoch,
                ),
            )
            conn.commit()

    def clear(self) -> None:
        """Clear all semantic cache entries."""
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache")
            conn.commit()
