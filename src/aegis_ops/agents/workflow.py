"""Stateful LangGraph operations workflow with SQLite checkpointing and HITL approval gates."""

from pathlib import Path
import time
from typing import Any, TypedDict
from uuid import uuid4
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from configs.settings import Settings, get_settings
from aegis_ops.agents.llm_provider import BaseGroundedSynthesizer, create_synthesizer
from aegis_ops.domain.models import (
    ApprovalDecision,
    CitationVerification,
    InjectionAssessment,
    IntentPrediction,
    RetrievalHit,
    TicketIntent,
    ToolCallRequest,
    ToolExecutionResult,
    TriageRequest,
    TriageResponse,
    UserContext,
)
from aegis_ops.ingestion.chunker import load_knowledge_base
from aegis_ops.mcp_server.tools import OperationsToolRegistry
from aegis_ops.observability.metrics import (
    SECURITY_BLOCKS_TOTAL,
    TRIAGE_LATENCY_SECONDS,
    TRIAGE_REQUESTS_TOTAL,
    configure_logging,
)
from aegis_ops.retrieval.embeddings import create_embedder
from aegis_ops.retrieval.hybrid_retriever import HybridRetriever
from aegis_ops.retrieval.reranker import create_reranker
from aegis_ops.routing.intent_classifier import IntentRouterClassifier
from aegis_ops.routing.model_router import TieredModelRouter
from aegis_ops.routing.semantic_cache import RBACSemanticCache
from aegis_ops.security.citations import CitationVerifier
from aegis_ops.security.injection import PromptInjectionGuard
from aegis_ops.security.pii import PIIMasker


class AgentState(TypedDict, total=False):
    """Typed LangGraph state persisted across HITL interrupts."""

    thread_id: str
    ticket_id: str
    request: dict[str, Any]
    masked_subject: str
    masked_body: str
    pii_entities_masked: int
    injection_assessment: dict[str, Any]
    intent_prediction: dict[str, Any]
    cache_hit: bool
    cached_response: dict[str, Any] | None
    retrieved_evidence: list[dict[str, Any]]
    planned_tools: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    pending_approval: dict[str, Any] | None
    recommended_action: str
    draft_response: str
    citations: dict[str, Any] | None
    status: str
    trace: list[str]


class AegisOpsOrchestrator:
    """Coordinates security guardrails, hybrid RAG, tiered routing, MCP tools, and LangGraph HITL."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.logger = configure_logging(self.settings.log_level)

        self.settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.embedder = create_embedder(
            backend=self.settings.embedding_backend,
            model_name=self.settings.embedding_model,
            dim=self.settings.embedding_dim,
            aws_region=self.settings.aws_region,
        )
        self.reranker = create_reranker(
            backend=self.settings.reranker_backend,
            model_name=self.settings.reranker_model,
        )
        self.retriever = HybridRetriever(
            db_path=self.settings.db_path,
            embedder=self.embedder,
            reranker=self.reranker,
            rrf_k=self.settings.rrf_k,
        )
        # Hydrate KB automatically if index is empty
        if self.retriever.ensure_loaded() == 0 and self.settings.kb_dir.exists():
            chunks = load_knowledge_base(self.settings.kb_dir)
            if chunks:
                self.retriever.index_chunks(chunks)

        self.pii_masker = PIIMasker()
        self.injection_guard = PromptInjectionGuard(threshold=self.settings.injection_risk_threshold)
        self.citation_verifier = CitationVerifier()
        self.classifier = IntentRouterClassifier(model_dir=self.settings.router_model_dir)
        self.model_router = TieredModelRouter(
            fast_path_confidence=self.settings.fast_path_confidence,
            auto_refund_limit_usd=self.settings.auto_refund_limit_usd,
        )
        self.semantic_cache = RBACSemanticCache(
            db_path=self.settings.db_path,
            embedder=self.embedder,
            similarity_threshold=self.settings.semantic_cache_threshold,
            ttl_seconds=self.settings.semantic_cache_ttl_seconds,
        )
        self.tools = OperationsToolRegistry(
            db_path=self.settings.db_path,
            retriever=self.retriever,
            max_settlement_adjustment_usd=self.settings.max_settlement_adjustment_usd,
        )
        self.synthesizer: BaseGroundedSynthesizer = create_synthesizer(
            provider=self.settings.llm_provider,
            openai_base_url=self.settings.openai_base_url,
            openai_api_key=self.settings.openai_api_key,
            openai_model=self.settings.openai_model,
            aws_region=self.settings.aws_region,
            bedrock_model_id=self.settings.bedrock_model_id,
        )

    def _build_graph(self, checkpointer: AsyncSqliteSaver):
        """Construct compiled LangGraph workflow bound to persistent SQLite checkpointer."""
        builder = StateGraph(AgentState)

        builder.add_node("guard_and_mask", self._node_guard_and_mask)
        builder.add_node("check_cache_and_classify", self._node_check_cache_and_classify)
        builder.add_node("retrieve_and_plan", self._node_retrieve_and_plan)
        builder.add_node("execute_safe_tools", self._node_execute_safe_tools)
        builder.add_node("hitl_approval_gate", self._node_hitl_approval_gate)
        builder.add_node("synthesize_and_verify", self._node_synthesize_and_verify)

        builder.add_edge(START, "guard_and_mask")
        builder.add_conditional_edges(
            "guard_and_mask",
            lambda s: "blocked" if s.get("status") == "blocked" else "ok",
            {"blocked": END, "ok": "check_cache_and_classify"},
        )
        builder.add_conditional_edges(
            "check_cache_and_classify",
            lambda s: "cached" if s.get("cache_hit") else "continue",
            {"cached": END, "continue": "retrieve_and_plan"},
        )
        builder.add_edge("retrieve_and_plan", "execute_safe_tools")
        builder.add_conditional_edges(
            "execute_safe_tools",
            lambda s: "needs_approval" if s.get("pending_approval") is not None else "ready",
            {"needs_approval": "hitl_approval_gate", "ready": "synthesize_and_verify"},
        )
        builder.add_edge("hitl_approval_gate", "synthesize_and_verify")
        builder.add_edge("synthesize_and_verify", END)

        return builder.compile(checkpointer=checkpointer)

    async def _node_guard_and_mask(self, state: AgentState) -> dict[str, Any]:
        req = TriageRequest.model_validate(state["request"])
        raw_combined = f"{req.subject}\n{req.body}"
        assessment = self.injection_guard.assess(raw_combined)
        masked_subject, sub_matches = self.pii_masker.mask(req.subject)
        masked_body, body_matches = self.pii_masker.mask(req.body)
        total_pii = len(sub_matches) + len(body_matches)

        trace = list(state.get("trace", []))
        trace.append(
            f"guard_and_mask: pii_masked={total_pii}, injection_risk={assessment.risk_score} ({assessment.action})"
        )

        if assessment.is_suspicious:
            SECURITY_BLOCKS_TOTAL.labels(reason="prompt_injection").inc()
            return {
                "masked_subject": masked_subject,
                "masked_body": masked_body,
                "pii_entities_masked": total_pii,
                "injection_assessment": assessment.model_dump(mode="json"),
                "intent_prediction": {
                    "intent": TicketIntent.API_AUTH_ERROR.value,
                    "confidence": 0.0,
                    "probabilities": {},
                    "model_name": "security_guard",
                    "route_tier": "blocked",
                    "latency_ms": 0.0,
                },
                "status": "blocked",
                "recommended_action": "Quarantine ticket for security review; prompt injection pattern detected.",
                "draft_response": "Request blocked by security guardrails due to detected instruction-override or approval-bypass payload.",
                "trace": trace,
            }

        return {
            "masked_subject": masked_subject,
            "masked_body": masked_body,
            "pii_entities_masked": total_pii,
            "injection_assessment": assessment.model_dump(mode="json"),
            "trace": trace,
        }

    async def _node_check_cache_and_classify(self, state: AgentState) -> dict[str, Any]:
        req = TriageRequest.model_validate(state["request"])
        user = UserContext(role=req.user_role, department=req.department)
        masked_query = f"{state['masked_subject']}\n{state['masked_body']}"
        trace = list(state.get("trace", []))

        # Skip semantic cache for explicit bypass or requests carrying financial amounts
        if self.settings.semantic_cache_enabled and not req.bypass_cache and not req.requested_amount_usd:
            cached, sim = self.semantic_cache.lookup(masked_query, user=user)
            if cached is not None:
                trace.append(f"semantic_cache: HIT (similarity={sim}) for role={user.role}")
                return {
                    "cache_hit": True,
                    "cached_response": cached.model_dump(mode="json"),
                    "trace": trace,
                }
            trace.append(f"semantic_cache: MISS (best_sim={sim})")

        prediction = self.classifier.predict(masked_query)
        routed = self.model_router.route(req, prediction)
        trace.append(
            f"intent_router: intent={routed.intent.value} conf={routed.confidence} model={routed.model_name} tier={routed.route_tier}"
        )
        return {
            "cache_hit": False,
            "cached_response": None,
            "intent_prediction": routed.model_dump(mode="json"),
            "trace": trace,
        }

    async def _node_retrieve_and_plan(self, state: AgentState) -> dict[str, Any]:
        req = TriageRequest.model_validate(state["request"])
        pred = IntentPrediction.model_validate(state["intent_prediction"])
        user = UserContext(role=req.user_role, department=req.department)
        query = f"{state['masked_subject']} {state['masked_body']}"
        trace = list(state.get("trace", []))

        hits = await self.retriever.retrieve(
            query=query,
            user=user,
            top_k=self.settings.top_k_retrieval,
            candidate_k=self.settings.top_k_candidates,
            mode="hybrid_rerank",
        )
        trace.append(f"hybrid_retriever: returned {len(hits)} RBAC-authorized chunks for role={user.role}")

        ticket_id = state["ticket_id"]
        planned: list[ToolCallRequest] = [
            ToolCallRequest(
                tool_name="lookup_merchant_account",
                arguments={"merchant_id": req.merchant_id, "user_role": req.user_role},
                idempotency_key=f"lookup:{ticket_id}:{req.merchant_id}",
                requires_approval=False,
                reason="Verify live settlement ledger & hold flags prior to action.",
            )
        ]

        amount = req.requested_amount_usd or 0.0
        intent = pred.intent

        if intent in {
            TicketIntent.REFUND_ADJUSTMENT,
            TicketIntent.DUPLICATE_DEBIT,
        } or (intent == TicketIntent.SETTLEMENT_DELAY and amount > 0.0):
            adj_amount = amount if amount > 0.0 else 250.0
            adj_type = "duplicate_refund" if intent == TicketIntent.DUPLICATE_DEBIT else (
                "payout_release" if intent == TicketIntent.SETTLEMENT_DELAY else "fee_reversal"
            )
            planned.append(
                ToolCallRequest(
                    tool_name="execute_settlement_adjustment",
                    arguments={
                        "merchant_id": req.merchant_id,
                        "amount_usd": round(adj_amount, 2),
                        "adjustment_type": adj_type,
                        "reason": f"{intent.value} remediation for {ticket_id}",
                    },
                    idempotency_key=f"adj:{ticket_id}:{req.merchant_id}:{adj_type}",
                    requires_approval=True,
                    reason=f"Financial ledger mutation (${adj_amount:.2f} {adj_type}) requires HITL approval.",
                )
            )
            recommended_action = (
                f"Hold for HITL finance_approver sign-off on ${adj_amount:.2f} {adj_type} adjustment"
            )
        else:
            severity = "P2" if intent in {
                TicketIntent.CHARGEBACK_DISPUTE,
                TicketIntent.WEBHOOK_FAILURE,
                TicketIntent.KYC_COMPLIANCE_HOLD,
                TicketIntent.API_AUTH_ERROR,
            } else "P3"
            planned.append(
                ToolCallRequest(
                    tool_name="create_escalation_ticket",
                    arguments={
                        "merchant_id": req.merchant_id,
                        "category": intent.value,
                        "severity": severity,
                        "summary": state["masked_subject"][:200],
                        "user_role": req.user_role,
                    },
                    idempotency_key=f"esc:{ticket_id}:{intent.value}",
                    requires_approval=False,
                    reason=f"Open idempotent {severity} operational escalation aligned with runbook.",
                )
            )
            recommended_action = f"Created {severity} {intent.value} escalation with runbook evidence"

        trace.append(
            "planner: planned tools=" + ", ".join(f"{t.tool_name}(hitl={t.requires_approval})" for t in planned)
        )
        return {
            "retrieved_evidence": [h.model_dump(mode="json") for h in hits],
            "planned_tools": [t.model_dump(mode="json") for t in planned],
            "recommended_action": recommended_action,
            "trace": trace,
        }

    async def _node_execute_safe_tools(self, state: AgentState) -> dict[str, Any]:
        planned = [ToolCallRequest.model_validate(item) for item in state.get("planned_tools", [])]
        results: list[ToolExecutionResult] = []
        pending: ToolCallRequest | None = None
        trace = list(state.get("trace", []))

        for call in planned:
            if call.requires_approval:
                pending = call
                results.append(
                    ToolExecutionResult(
                        tool_name=call.tool_name,
                        idempotency_key=call.idempotency_key,
                        status="pending_approval",
                        output={"reason": call.reason, "arguments": call.arguments},
                    )
                )
                continue

            if call.tool_name == "lookup_merchant_account":
                res = self.tools.lookup_merchant_account(**call.arguments)
            elif call.tool_name == "create_escalation_ticket":
                res = self.tools.create_escalation_ticket(
                    idempotency_key=call.idempotency_key,
                    **call.arguments,
                )
            else:
                res = ToolExecutionResult(
                    tool_name=call.tool_name,
                    idempotency_key=call.idempotency_key,
                    status="error",
                    error=f"Unknown non-HITL tool {call.tool_name}",
                )
            results.append(res)
            trace.append(f"mcp_tool[{call.tool_name}]: status={res.status}")

        return {
            "tool_results": [r.model_dump(mode="json") for r in results],
            "pending_approval": pending.model_dump(mode="json") if pending else None,
            "status": "awaiting_approval" if pending else "completed",
            "trace": trace,
        }

    async def _node_hitl_approval_gate(self, state: AgentState) -> dict[str, Any]:
        pending = ToolCallRequest.model_validate(state["pending_approval"])
        trace = list(state.get("trace", []))

        # LangGraph suspends execution here and writes checkpoint to SQLite until Command(resume=...)
        raw_decision = interrupt(
            {
                "ticket_id": state["ticket_id"],
                "pending_approval": pending.model_dump(),
            }
        )
        decision = ApprovalDecision.model_validate(raw_decision)
        existing_results = [
            ToolExecutionResult.model_validate(r)
            for r in state.get("tool_results", [])
            if r.get("status") != "pending_approval"
        ]

        if not decision.approved:
            rejected_res = ToolExecutionResult(
                tool_name=pending.tool_name,
                idempotency_key=pending.idempotency_key,
                status="rejected",
                output={
                    "reviewer_id": decision.reviewer_id,
                    "reviewer_role": decision.reviewer_role,
                    "comment": decision.comment,
                },
                error="Human reviewer rejected settlement adjustment.",
            )
            existing_results.append(rejected_res)
            trace.append(f"hitl_gate: REJECTED by {decision.reviewer_id} ({decision.reviewer_role})")
            return {
                "tool_results": [r.model_dump(mode="json") for r in existing_results],
                "pending_approval": None,
                "status": "rejected",
                "recommended_action": f"Adjustment rejected by {decision.reviewer_id}: {decision.comment or 'No action taken'}",
                "trace": trace,
            }

        exec_res = self.tools.execute_settlement_adjustment(
            merchant_id=pending.arguments["merchant_id"],
            amount_usd=pending.arguments["amount_usd"],
            adjustment_type=pending.arguments["adjustment_type"],
            reason=pending.arguments["reason"],
            idempotency_key=pending.idempotency_key,
            approved_by=decision.reviewer_id,
            approver_role=decision.reviewer_role,
        )
        existing_results.append(exec_res)
        final_status = "completed" if exec_res.status == "executed" else "rejected"
        trace.append(
            f"hitl_gate: APPROVED by {decision.reviewer_id} ({decision.reviewer_role}) -> tool={exec_res.status}"
        )
        return {
            "tool_results": [r.model_dump(mode="json") for r in existing_results],
            "pending_approval": None,
            "status": final_status,
            "recommended_action": f"Executed {pending.arguments['adjustment_type']} (${pending.arguments['amount_usd']:.2f}) with approval from {decision.reviewer_id}",
            "trace": trace,
        }

    async def _node_synthesize_and_verify(self, state: AgentState) -> dict[str, Any]:
        pred = IntentPrediction.model_validate(state["intent_prediction"])
        evidence = [RetrievalHit.model_validate(item) for item in state.get("retrieved_evidence", [])]
        tool_results = [ToolExecutionResult.model_validate(item) for item in state.get("tool_results", [])]
        trace = list(state.get("trace", []))

        draft = await self.synthesizer.synthesize(
            ticket_subject=state["masked_subject"],
            ticket_body=state["masked_body"],
            intent=pred.intent.value,
            route_tier=pred.route_tier,
            evidence=evidence,
            tool_results=tool_results,
            recommended_action=state.get("recommended_action", ""),
        )
        citations = self.citation_verifier.verify(draft, evidence)
        trace.append(
            f"citation_verifier: faithfulness={citations.faithfulness_score} ({citations.supported_claims}/{citations.total_claims} claims)"
        )
        return {
            "draft_response": draft,
            "citations": citations.model_dump(mode="json"),
            "trace": trace,
        }

    async def run_triage(self, request: TriageRequest) -> TriageResponse:
        """Execute end-to-end LangGraph triage, pausing at HITL interrupt when required."""
        t0 = time.perf_counter()
        thread_id = request.thread_id or f"thr-{uuid4().hex[:10]}"
        ticket_id = request.ticket_id or f"TKT-{uuid4().hex[:8].upper()}"

        initial_state: AgentState = {
            "thread_id": thread_id,
            "ticket_id": ticket_id,
            "request": request.model_dump(mode="json"),
            "trace": [f"start: ticket={ticket_id} role={request.user_role}"],
        }
        config = {"configurable": {"thread_id": thread_id}}

        async with AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_db_path)) as saver:
            graph = self._build_graph(saver)
            result = await graph.ainvoke(initial_state, config=config)
            snapshot = await graph.aget_state(config)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return await self._assemble_response(request, result, snapshot.next, latency_ms)

    async def resume_approval(self, thread_id: str, decision: ApprovalDecision) -> TriageResponse:
        """Resume a checkpointed HITL-paused LangGraph thread with human reviewer decision."""
        t0 = time.perf_counter()
        config = {"configurable": {"thread_id": thread_id}}

        async with AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_db_path)) as saver:
            graph = self._build_graph(saver)
            snapshot_before = await graph.aget_state(config)
            if not snapshot_before.values:
                raise KeyError(f"No paused workflow found for thread_id='{thread_id}'.")
            result = await graph.ainvoke(Command(resume=decision.model_dump()), config=config)
            snapshot_after = await graph.aget_state(config)

        req = TriageRequest.model_validate(result["request"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return await self._assemble_response(req, result, snapshot_after.next, latency_ms)

    async def _assemble_response(
        self,
        request: TriageRequest,
        state: dict[str, Any],
        next_nodes: tuple[str, ...],
        latency_ms: float,
    ) -> TriageResponse:
        if state.get("cache_hit") and state.get("cached_response"):
            cached = TriageResponse.model_validate(state["cached_response"])
            updated = cached.model_copy(
                update={
                    "thread_id": state["thread_id"],
                    "ticket_id": state["ticket_id"],
                    "cache_hit": True,
                    "route_tier": "semantic_cache",
                    "estimated_cost_usd": self.model_router.estimate_cost("semantic_cache"),
                    "latency_ms": latency_ms,
                    "trace": state.get("trace", cached.trace),
                }
            )
            TRIAGE_REQUESTS_TOTAL.labels(
                intent=updated.intent, route_tier="semantic_cache", status=updated.status, cache_hit="true"
            ).inc()
            TRIAGE_LATENCY_SECONDS.labels(route_tier="semantic_cache").observe(latency_ms / 1000.0)
            return updated

        pred = IntentPrediction.model_validate(state["intent_prediction"])
        evidence = [RetrievalHit.model_validate(item) for item in state.get("retrieved_evidence", [])]
        planned = [ToolCallRequest.model_validate(item) for item in state.get("planned_tools", [])]
        tool_results = [ToolExecutionResult.model_validate(item) for item in state.get("tool_results", [])]
        assessment = InjectionAssessment.model_validate(state["injection_assessment"])

        is_interrupted = bool(next_nodes) or bool(state.get("__interrupt__"))
        pending = (
            ToolCallRequest.model_validate(state["pending_approval"])
            if state.get("pending_approval")
            else None
        )
        status = "awaiting_approval" if (is_interrupted and pending is not None) else state.get("status", "completed")

        draft_response = state.get("draft_response", "")
        if status == "awaiting_approval" and not draft_response and pending is not None:
            draft_response = (
                f"Execution paused at HITL gate awaiting authorized approval for "
                f"{pending.tool_name} (${pending.arguments.get('amount_usd', 0.0):.2f})."
            )

        citations = (
            CitationVerification.model_validate(state["citations"])
            if state.get("citations")
            else None
        )
        cost_usd = self.model_router.estimate_cost(pred.route_tier)

        resp = TriageResponse(
            thread_id=state["thread_id"],
            ticket_id=state["ticket_id"],
            status=status,
            intent=pred.intent.value,
            confidence=pred.confidence,
            route_tier=pred.route_tier,
            cache_hit=False,
            estimated_cost_usd=cost_usd,
            latency_ms=latency_ms,
            masked_subject=state["masked_subject"],
            masked_body=state["masked_body"],
            pii_entities_masked=int(state.get("pii_entities_masked", 0)),
            injection_assessment=assessment,
            retrieved_evidence=evidence,
            planned_tools=planned,
            tool_results=tool_results,
            pending_approval=pending,
            recommended_action=state.get("recommended_action", ""),
            draft_response=draft_response,
            citations=citations,
            trace=state.get("trace", []),
        )

        # Store read-safe completed responses in RBAC semantic cache
        if resp.status == "completed" and pending is None and not request.requested_amount_usd:
            user = UserContext(role=request.user_role, department=request.department)
            masked_query = f"{state['masked_subject']}\n{state['masked_body']}"
            self.semantic_cache.store(masked_query, user=user, response=resp)

        TRIAGE_REQUESTS_TOTAL.labels(
            intent=resp.intent, route_tier=resp.route_tier, status=resp.status, cache_hit="false"
        ).inc()
        TRIAGE_LATENCY_SECONDS.labels(route_tier=resp.route_tier).observe(latency_ms / 1000.0)
        return resp
