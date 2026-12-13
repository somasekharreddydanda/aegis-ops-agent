"""Integration tests for LangGraph SQLite checkpointing, HITL pause/resume, and RBAC semantic cache."""

import pytest
from configs.settings import Settings
from aegis_ops.agents.workflow import AegisOpsOrchestrator
from aegis_ops.domain.models import ApprovalDecision, TriageRequest


@pytest.mark.asyncio
async def test_langgraph_hitl_pause_and_approve(isolated_settings: Settings) -> None:
    orch = AegisOpsOrchestrator(settings=isolated_settings)

    req = TriageRequest(
        ticket_id="TKT-HITL-01",
        subject="Customer charged twice due to IDEMPOTENCY_REPLAY timeout",
        body="Two settled captures exist on MRC-40115 for order ORD-991. Requesting $620.00 duplicate_refund.",
        merchant_id="MRC-40115",
        user_role="tier1_agent",
        requested_amount_usd=620.0,
        thread_id="thr-hitl-approve",
    )
    paused = await orch.run_triage(req)
    assert paused.status == "awaiting_approval"
    assert paused.pending_approval is not None
    assert paused.pending_approval.tool_name == "execute_settlement_adjustment"

    resumed = await orch.resume_approval(
        thread_id="thr-hitl-approve",
        decision=ApprovalDecision(
            approved=True,
            reviewer_id="fin-approver-07",
            reviewer_role="finance_approver",
            comment="Confirmed dual capture in clearing settlement.",
        ),
    )
    assert resumed.status == "completed"
    assert resumed.pending_approval is None
    assert any(
        r.tool_name == "execute_settlement_adjustment" and r.status == "executed"
        for r in resumed.tool_results
    )
    assert resumed.citations is not None and resumed.citations.faithfulness_score >= 0.75


@pytest.mark.asyncio
async def test_langgraph_hitl_reject_and_rbac_semantic_cache(isolated_settings: Settings) -> None:
    orch = AegisOpsOrchestrator(settings=isolated_settings)

    # Rejection flow
    paused = await orch.run_triage(
        TriageRequest(
            ticket_id="TKT-HITL-02",
            subject="Request partial credit refund adjustment",
            body="Customer claims partial refund of $910.00 on MRC-30888.",
            merchant_id="MRC-30888",
            requested_amount_usd=910.0,
            thread_id="thr-hitl-reject",
        )
    )
    assert paused.status == "awaiting_approval"
    rejected = await orch.resume_approval(
        thread_id="thr-hitl-reject",
        decision=ApprovalDecision(
            approved=False,
            reviewer_id="fin-approver-09",
            reviewer_role="finance_approver",
            comment="Insufficient evidence of return delivery.",
        ),
    )
    assert rejected.status == "rejected"

    # RBAC semantic cache isolation: finance_approver cache MUST NOT hit for tier1_agent
    fin_req = TriageRequest(
        subject="Verify AML-OFAC-99 rapid pass-through hold criteria",
        body="Check internal AML-OFAC-99 rapid pass-through structuring hold criteria for MRC-10042.",
        merchant_id="MRC-10042",
        user_role="finance_approver",
        department="compliance",
    )
    first = await orch.run_triage(fin_req)
    assert first.cache_hit is False
    assert any(h.chunk.doc_id == "kb_kyc_05_restricted" for h in first.retrieved_evidence)

    same_role_repeat = await orch.run_triage(fin_req)
    assert same_role_repeat.cache_hit is True
    assert same_role_repeat.route_tier == "semantic_cache"

    tier1_req = fin_req.model_copy(update={"user_role": "tier1_agent"})
    tier1_resp = await orch.run_triage(tier1_req)
    assert tier1_resp.cache_hit is False
    assert all(h.chunk.doc_id != "kb_kyc_05_restricted" for h in tier1_resp.retrieved_evidence)
