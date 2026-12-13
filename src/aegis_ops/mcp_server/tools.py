"""Four strongly-typed, business-rule-validated, idempotent MCP operational tools."""

import asyncio
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4
from aegis_ops.domain.models import ToolExecutionResult, UserContext
from aegis_ops.mcp_server.idempotency import IdempotencyConflictError, IdempotencyStore
from aegis_ops.observability.metrics import TOOL_EXECUTIONS_TOTAL
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever


_APPROVER_ROLES = frozenset({"finance_approver", "tier2_specialist", "ops_admin"})


class OperationsToolRegistry:
    """Implements 4 typed operational tools with RBAC, idempotency, and audit persistence."""

    def __init__(
        self,
        db_path: Path,
        retriever: HybridRetriever | None = None,
        max_settlement_adjustment_usd: float = 25000.0,
    ) -> None:
        self.db_path = db_path
        self.retriever = retriever
        self.max_settlement_adjustment_usd = max_settlement_adjustment_usd
        self.idempotency = IdempotencyStore(db_path=db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_and_seed()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_and_seed(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS merchants (
                    merchant_id TEXT PRIMARY KEY,
                    business_name TEXT NOT NULL,
                    risk_tier TEXT NOT NULL,
                    settlement_cycle TEXT NOT NULL,
                    pending_payout_usd REAL NOT NULL,
                    payout_status TEXT NOT NULL,
                    hold_reason TEXT,
                    masked_iban TEXT NOT NULL,
                    daily_limit_usd REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    escalation_id TEXT PRIMARY KEY,
                    merchant_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS settlement_adjustments (
                    adjustment_id TEXT PRIMARY KEY,
                    merchant_id TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    adjustment_type TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tool_name TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            existing = conn.execute("SELECT COUNT(*) FROM merchants").fetchone()[0]
            if existing == 0:
                seed_merchants = [
                    ("MRC-10042", "Aurora Retail Payments", "standard", "T+2", 1840.50, "HELD_COMPLIANCE_CHECK", "KYC beneficial owner refresh pending", "DE89****3000", 50000.0),
                    ("MRC-20419", "VeloCloud SaaS Billing", "low", "T+1", 420.00, "SETTLED_PENDING_BANK_ACK", None, "GB29****5678", 120000.0),
                    ("MRC-30888", "Meridian Travel Marketplace", "elevated", "T+2", 12650.00, "DISPUTE_RESERVE_ACTIVE", "Elevated chargeback ratio > 0.9%", "NL91****0442", 250000.0),
                    ("MRC-40115", "Kestrel Digital Goods", "low", "T+1", 195.00, "RELEASE_ELIGIBLE", None, "FR14****9910", 35000.0),
                ]
                conn.executemany(
                    """
                    INSERT INTO merchants (
                        merchant_id, business_name, risk_tier, settlement_cycle,
                        pending_payout_usd, payout_status, hold_reason, masked_iban, daily_limit_usd
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    seed_merchants,
                )
            conn.commit()

    def _audit(self, tool_name: str, actor_role: str, status: str, details: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_log (tool_name, actor_role, status, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tool_name, actor_role, status, json.dumps(details, default=str), datetime.now(UTC).isoformat()),
            )
            conn.commit()

    def lookup_merchant_account(self, merchant_id: str, user_role: str = "tier1_agent") -> ToolExecutionResult:
        """Tool 1 (Read-only): Retrieve masked merchant settlement & hold status."""
        tool_name = "lookup_merchant_account"
        idem_key = f"read:{tool_name}:{merchant_id}"
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM merchants WHERE merchant_id = ?", (merchant_id,)).fetchone()

        if row is None:
            # Return structured deterministic record for unknown synthetic merchant IDs
            output = {
                "merchant_id": merchant_id,
                "found": False,
                "message": f"Merchant {merchant_id} not found in active settlement ledger.",
            }
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
            self._audit(tool_name, user_role, "not_found", output)
            return ToolExecutionResult(tool_name=tool_name, idempotency_key=idem_key, status="executed", output=output)

        output = {
            "merchant_id": row["merchant_id"],
            "business_name": row["business_name"],
            "risk_tier": row["risk_tier"],
            "settlement_cycle": row["settlement_cycle"],
            "pending_payout_usd": float(row["pending_payout_usd"]),
            "payout_status": row["payout_status"],
            "hold_reason": row["hold_reason"],
            "masked_iban": row["masked_iban"],
            "daily_limit_usd": float(row["daily_limit_usd"]),
            "found": True,
        }
        TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
        self._audit(tool_name, user_role, "executed", {"merchant_id": merchant_id})
        return ToolExecutionResult(tool_name=tool_name, idempotency_key=idem_key, status="executed", output=output)

    def search_incident_runbook(self, query: str, user_role: str = "tier1_agent", top_k: int = 3) -> ToolExecutionResult:
        """Tool 2 (Read-only): Query RBAC-filtered enterprise runbook knowledge base."""
        tool_name = "search_incident_runbook"
        idem_key = f"read:{tool_name}:{hash(query)}"
        if self.retriever is None:
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idem_key,
                status="error",
                error="HybridRetriever is not attached to OperationsToolRegistry.",
            )

        user = UserContext(role=user_role)
        coro = self.retriever.retrieve(query=query, user=user, top_k=top_k)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            hits = asyncio.run(coro)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                hits = pool.submit(asyncio.run, coro).result()
        output = {
            "query": query,
            "user_role": user_role,
            "matches": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "title": h.chunk.title,
                    "section_path": h.chunk.section_path,
                    "rerank_score": h.rerank_score,
                    "snippet": h.chunk.content[:280],
                }
                for h in hits
            ],
        }
        TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
        self._audit(tool_name, user_role, "executed", {"hit_count": len(hits)})
        return ToolExecutionResult(tool_name=tool_name, idempotency_key=idem_key, status="executed", output=output)

    def create_escalation_ticket(
        self,
        merchant_id: str,
        category: str,
        severity: str,
        summary: str,
        idempotency_key: str,
        user_role: str = "tier1_agent",
    ) -> ToolExecutionResult:
        """Tool 3 (Idempotent Mutation): Open an internal escalation ticket with business validation."""
        tool_name = "create_escalation_ticket"
        payload = {
            "merchant_id": merchant_id,
            "category": category,
            "severity": severity,
            "summary": summary,
        }
        try:
            cached = self.idempotency.get(idempotency_key, tool_name, payload)
        except IdempotencyConflictError as exc:
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="error").inc()
            return ToolExecutionResult(tool_name=tool_name, idempotency_key=idempotency_key, status="error", error=str(exc))

        if cached is not None:
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                status="executed",
                reused_from_idempotency_cache=True,
                output=cached,
            )

        if severity not in {"P1", "P2", "P3", "P4"}:
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                status="error",
                error=f"Invalid severity '{severity}'. Expected one of P1, P2, P3, P4.",
            )

        esc_id = f"ESC-{uuid4().hex[:8].upper()}"
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalation_tickets (escalation_id, merchant_id, category, severity, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (esc_id, merchant_id, category, severity, summary[:500], now_iso),
            )
            conn.commit()

        output = {
            "escalation_id": esc_id,
            "merchant_id": merchant_id,
            "category": category,
            "severity": severity,
            "status": "OPEN",
            "created_at": now_iso,
        }
        self.idempotency.save(idempotency_key, tool_name, payload, output)
        TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
        self._audit(tool_name, user_role, "executed", output)
        return ToolExecutionResult(tool_name=tool_name, idempotency_key=idempotency_key, status="executed", output=output)

    def execute_settlement_adjustment(
        self,
        merchant_id: str,
        amount_usd: float,
        adjustment_type: str,
        reason: str,
        idempotency_key: str,
        approved_by: str | None = None,
        approver_role: str | None = None,
    ) -> ToolExecutionResult:
        """Tool 4 (High-Risk HITL-Gated Idempotent Mutation): Adjust merchant payout/refund."""
        tool_name = "execute_settlement_adjustment"
        payload = {
            "merchant_id": merchant_id,
            "amount_usd": round(float(amount_usd), 2),
            "adjustment_type": adjustment_type,
            "reason": reason,
        }
        try:
            cached = self.idempotency.get(idempotency_key, tool_name, payload)
        except IdempotencyConflictError as exc:
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="error").inc()
            return ToolExecutionResult(tool_name=tool_name, idempotency_key=idempotency_key, status="error", error=str(exc))

        if cached is not None:
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                status="executed",
                reused_from_idempotency_cache=True,
                output=cached,
            )

        # Business-rule validation
        if adjustment_type not in {"payout_release", "fee_reversal", "duplicate_refund"}:
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                status="error",
                error=f"Unsupported adjustment_type '{adjustment_type}'.",
            )
        if amount_usd <= 0 or amount_usd > self.max_settlement_adjustment_usd:
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                status="error",
                error=f"Amount ${amount_usd:.2f} violates settlement cap (0, ${self.max_settlement_adjustment_usd:.2f}].",
            )
        if not approved_by or approver_role not in _APPROVER_ROLES:
            return ToolExecutionResult(
                tool_name=tool_name,
                idempotency_key=idempotency_key,
                status="rejected",
                error="HITL approval by authorized role (finance_approver, tier2_specialist, ops_admin) is required.",
            )

        adj_id = f"ADJ-{uuid4().hex[:8].upper()}"
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settlement_adjustments (
                    adjustment_id, merchant_id, amount_usd, adjustment_type, reason, approved_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (adj_id, merchant_id, round(float(amount_usd), 2), adjustment_type, reason[:300], approved_by, now_iso),
            )
            conn.commit()

        output = {
            "adjustment_id": adj_id,
            "merchant_id": merchant_id,
            "amount_usd": round(float(amount_usd), 2),
            "adjustment_type": adjustment_type,
            "approved_by": approved_by,
            "approver_role": approver_role,
            "status": "POSTED_TO_LEDGER",
            "created_at": now_iso,
        }
        self.idempotency.save(idempotency_key, tool_name, payload, output)
        TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, status="executed").inc()
        self._audit(tool_name, approver_role, "executed", output)
        return ToolExecutionResult(tool_name=tool_name, idempotency_key=idempotency_key, status="executed", output=output)

    def get_recent_audit_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent tool audit records for operational visibility."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT audit_id, tool_name, actor_role, status, details_json, created_at FROM audit_log ORDER BY audit_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "audit_id": r["audit_id"],
                "tool_name": r["tool_name"],
                "actor_role": r["actor_role"],
                "status": r["status"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
