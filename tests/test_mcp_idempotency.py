"""Tests for typed MCP server, idempotency protection, and financial business-rule checks."""

import pytest
from configs.settings import Settings
from aegis_ops.mcp_server.server import create_mcp_server
from aegis_ops.mcp_server.tools import OperationsToolRegistry


def test_idempotency_and_business_rule_enforcement(isolated_settings: Settings) -> None:
    registry = OperationsToolRegistry(db_path=isolated_settings.db_path)

    # Read tool works deterministically
    m = registry.lookup_merchant_account("MRC-10042")
    assert m.status == "executed"
    assert m.output["payout_status"] == "HELD_COMPLIANCE_CHECK"

    # Escalation idempotency replay
    esc1 = registry.create_escalation_ticket(
        merchant_id="MRC-20419",
        category="settlement_delay",
        severity="P2",
        summary="Batch cutoff missed",
        idempotency_key="esc-key-001",
    )
    esc2 = registry.create_escalation_ticket(
        merchant_id="MRC-20419",
        category="settlement_delay",
        severity="P2",
        summary="Batch cutoff missed",
        idempotency_key="esc-key-001",
    )
    assert esc1.status == "executed"
    assert esc2.reused_from_idempotency_cache is True
    assert esc1.output["escalation_id"] == esc2.output["escalation_id"]

    # Conflict error when reusing same key with different payload
    conflict = registry.create_escalation_ticket(
        merchant_id="MRC-20419",
        category="settlement_delay",
        severity="P1",
        summary="Modified payload",
        idempotency_key="esc-key-001",
    )
    assert conflict.status == "error"
    assert "Idempotency key" in (conflict.error or "")

    # Financial adjustment rejects unauthorized role and excessive amount
    unauth = registry.execute_settlement_adjustment(
        merchant_id="MRC-40115",
        amount_usd=200.0,
        adjustment_type="duplicate_refund",
        reason="Duplicate capture",
        idempotency_key="adj-unauth-1",
        approved_by="agent-1",
        approver_role="tier1_agent",
    )
    assert unauth.status == "rejected"

    over_cap = registry.execute_settlement_adjustment(
        merchant_id="MRC-40115",
        amount_usd=90000.0,
        adjustment_type="duplicate_refund",
        reason="Exceeds cap",
        idempotency_key="adj-cap-1",
        approved_by="fin-1",
        approver_role="finance_approver",
    )
    assert over_cap.status == "error"


@pytest.mark.asyncio
async def test_mcp_server_registers_four_tools(isolated_settings: Settings) -> None:
    registry = OperationsToolRegistry(db_path=isolated_settings.db_path)
    mcp = create_mcp_server(registry=registry)
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "lookup_merchant_account",
        "search_incident_runbook",
        "create_escalation_ticket",
        "execute_settlement_adjustment",
    }
