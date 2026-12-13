"""SQLite-backed idempotency key store preventing duplicate side effects on retries."""

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any


class IdempotencyConflictError(ValueError):
    """Raised when the same idempotency key is reused with different arguments."""


class IdempotencyStore:
    """Persistent idempotency ledger keyed by idempotency_key."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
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
                CREATE TABLE IF NOT EXISTS idempotency_records (
                    idempotency_key TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def hash_payload(tool_name: str, payload: dict[str, Any]) -> str:
        """Compute deterministic SHA-256 hash of tool name and canonical JSON payload."""
        canonical = json.dumps({"tool": tool_name, "args": payload}, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, idempotency_key: str, tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Return previously persisted tool output if key and request hash match."""
        req_hash = self.hash_payload(tool_name, payload)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT tool_name, request_hash, result_json FROM idempotency_records WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()

        if row is None:
            return None
        if row["tool_name"] != tool_name or row["request_hash"] != req_hash:
            raise IdempotencyConflictError(
                f"Idempotency key '{idempotency_key}' was already bound to a different request payload."
            )
        return json.loads(row["result_json"])

    def save(self, idempotency_key: str, tool_name: str, payload: dict[str, Any], result: dict[str, Any]) -> None:
        """Persist successful tool output under idempotency_key."""
        req_hash = self.hash_payload(tool_name, payload)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO idempotency_records (
                    idempotency_key, tool_name, request_hash, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    tool_name,
                    req_hash,
                    json.dumps(result, default=str),
                    datetime.now(UTC).isoformat(),
                ),
            )
            conn.commit()
