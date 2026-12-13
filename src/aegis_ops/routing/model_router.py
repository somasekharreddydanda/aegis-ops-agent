"""Tiered model complexity router minimizing inference cost and p95 latency."""

from aegis_ops.domain.models import IntentPrediction, TicketIntent, TriageRequest


TIER_UNIT_COSTS_USD: dict[str, float] = {
    "blocked": 0.0,
    "semantic_cache": 0.002,
    "fast_path": 0.015,
    "small_lora": 0.065,
    "full_llm": 0.420,
}

HIGH_COMPLEXITY_INTENTS = frozenset(
    {
        TicketIntent.CHARGEBACK_DISPUTE,
        TicketIntent.KYC_COMPLIANCE_HOLD,
        TicketIntent.REFUND_ADJUSTMENT,
    }
)


class TieredModelRouter:
    """Selects optimal inference execution tier based on classifier confidence and policy risk."""

    def __init__(self, fast_path_confidence: float = 0.82, auto_refund_limit_usd: float = 500.0) -> None:
        self.fast_path_confidence = fast_path_confidence
        self.auto_refund_limit_usd = auto_refund_limit_usd

    def route(self, request: TriageRequest, prediction: IntentPrediction) -> IntentPrediction:
        """Assign route_tier (fast_path | small_lora | full_llm) to prediction."""
        amount = request.requested_amount_usd or 0.0
        high_value = amount > self.auto_refund_limit_usd
        is_complex_intent = prediction.intent in HIGH_COMPLEXITY_INTENTS

        if high_value or prediction.confidence < 0.58:
            tier = "full_llm"
        elif prediction.confidence >= self.fast_path_confidence and not is_complex_intent:
            tier = "fast_path"
        else:
            tier = "small_lora"

        return prediction.model_copy(update={"route_tier": tier})

    @staticmethod
    def estimate_cost(route_tier: str) -> float:
        """Return reference unit cost in USD per ticket for cost-tracking benchmarks."""
        return TIER_UNIT_COSTS_USD.get(route_tier, 0.420)
