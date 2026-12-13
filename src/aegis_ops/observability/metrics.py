"""Structured logging, request tracing, and Prometheus observability metrics."""

import json
import logging
from datetime import UTC, datetime
from typing import Any
from prometheus_client import Counter, Histogram


TRIAGE_REQUESTS_TOTAL = Counter(
    "aegis_triage_requests_total",
    "Total operations tickets triaged",
    ["intent", "route_tier", "status", "cache_hit"],
)
TRIAGE_LATENCY_SECONDS = Histogram(
    "aegis_triage_latency_seconds",
    "End-to-end ticket triage latency in seconds",
    ["route_tier"],
)
TOOL_EXECUTIONS_TOTAL = Counter(
    "aegis_mcp_tool_executions_total",
    "Total MCP tool executions by status",
    ["tool_name", "status"],
)
SECURITY_BLOCKS_TOTAL = Counter(
    "aegis_security_blocks_total",
    "Total requests blocked by prompt-injection or business-rule guardrails",
    ["reason"],
)


class JsonFormatter(logging.Formatter):
    """Structured JSON formatter for cloud logging compatibility."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            payload.update(record.extra_fields)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure JSON structured logger for AegisOps."""
    logger = logging.getLogger("aegis_ops")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger
