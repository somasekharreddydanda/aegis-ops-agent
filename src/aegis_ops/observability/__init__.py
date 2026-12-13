"""Observability metrics and structured JSON logging."""

from aegis_ops.observability.metrics import (
    SECURITY_BLOCKS_TOTAL,
    TOOL_EXECUTIONS_TOTAL,
    TRIAGE_LATENCY_SECONDS,
    TRIAGE_REQUESTS_TOTAL,
    configure_logging,
)

__all__ = [
    "SECURITY_BLOCKS_TOTAL",
    "TOOL_EXECUTIONS_TOTAL",
    "TRIAGE_LATENCY_SECONDS",
    "TRIAGE_REQUESTS_TOTAL",
    "configure_logging",
]
