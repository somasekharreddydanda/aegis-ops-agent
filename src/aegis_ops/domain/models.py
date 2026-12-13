"""Core domain Pydantic models for AegisOps."""

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class TicketIntent(str, Enum):
    """Canonical enterprise payment & ops ticket categories."""

    SETTLEMENT_DELAY = "settlement_delay"
    CHARGEBACK_DISPUTE = "chargeback_dispute"
    REFUND_ADJUSTMENT = "refund_adjustment"
    WEBHOOK_FAILURE = "webhook_failure"
    KYC_COMPLIANCE_HOLD = "kyc_compliance_hold"
    API_AUTH_ERROR = "api_auth_error"
    DUPLICATE_DEBIT = "duplicate_debit"
    ACCOUNT_LIMIT_INCREASE = "account_limit_increase"


class UserContext(BaseModel):
    """Caller identity and RBAC attributes enforced during retrieval & tool execution."""

    user_id: str = Field(default="ops-analyst-01")
    role: str = Field(default="tier1_agent")
    department: str = Field(default="payments_ops")


class DocumentChunk(BaseModel):
    """Heading-aware knowledge chunk with RBAC access metadata."""

    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    content: str
    allowed_roles: list[str] = Field(default_factory=lambda: ["tier1_agent", "tier2_specialist", "finance_approver", "ops_admin"])
    department: str = Field(default="general")
    sensitivity: str = Field(default="internal")
    token_estimate: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(BaseModel):
    """Single retrieved chunk with multi-stage scoring telemetry."""

    chunk: DocumentChunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    rank_sources: list[str] = Field(default_factory=list)


class IntentPrediction(BaseModel):
    """Output from the intent classifier and complexity router."""

    intent: TicketIntent
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)
    model_name: str
    route_tier: str  # fast_path | small_lora | full_llm | blocked
    latency_ms: float = 0.0


class PIIMatch(BaseModel):
    """Detected PII entity span."""

    entity_type: str
    start: int
    end: int
    masked_token: str


class InjectionAssessment(BaseModel):
    """Prompt-injection and instruction-override guardrail result."""

    is_suspicious: bool
    risk_score: float = Field(ge=0.0, le=1.0)
    matched_signals: list[str] = Field(default_factory=list)
    action: str  # allow | block


class ToolCallRequest(BaseModel):
    """Typed MCP tool invocation request."""

    tool_name: str
    arguments: dict[str, Any]
    idempotency_key: str
    requires_approval: bool = False
    reason: str = ""


class ToolExecutionResult(BaseModel):
    """Result returned by an idempotent MCP tool."""

    tool_name: str
    idempotency_key: str
    status: str  # executed | pending_approval | rejected | error
    reused_from_idempotency_cache: bool = False
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    executed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class CitationVerification(BaseModel):
    """Sentence-level groundedness verification against retrieved chunks."""

    total_claims: int
    supported_claims: int
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)


class TriageRequest(BaseModel):
    """Inbound operations ticket submitted for agentic triage."""

    ticket_id: str | None = None
    subject: str = Field(min_length=3, max_length=300)
    body: str = Field(min_length=5, max_length=8000)
    merchant_id: str = Field(default="MRC-10042")
    user_role: str = Field(default="tier1_agent")
    department: str = Field(default="payments_ops")
    requested_amount_usd: float | None = Field(default=None, ge=0.0)
    thread_id: str | None = None
    bypass_cache: bool = False


class ApprovalDecision(BaseModel):
    """Human-in-the-loop decision to resume a paused LangGraph execution."""

    approved: bool
    reviewer_id: str = Field(min_length=2)
    reviewer_role: str = Field(default="finance_approver")
    comment: str = Field(default="")


class TriageResponse(BaseModel):
    """Complete structured response from the AegisOps workflow."""

    thread_id: str
    ticket_id: str
    status: str  # completed | awaiting_approval | blocked | rejected
    intent: str
    confidence: float
    route_tier: str
    cache_hit: bool = False
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    masked_subject: str
    masked_body: str
    pii_entities_masked: int = 0
    injection_assessment: InjectionAssessment
    retrieved_evidence: list[RetrievalHit] = Field(default_factory=list)
    planned_tools: list[ToolCallRequest] = Field(default_factory=list)
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    pending_approval: ToolCallRequest | None = None
    recommended_action: str = ""
    draft_response: str = ""
    citations: CitationVerification | None = None
    trace: list[str] = Field(default_factory=list)
