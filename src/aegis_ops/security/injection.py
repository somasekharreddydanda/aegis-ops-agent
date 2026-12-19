"""Prompt-injection and tool-abuse detection guardrail."""

import re
from aegis_ops.domain.models import InjectionAssessment


class PromptInjectionGuard:
    """Multi-signal rule + heuristic risk scorer for inbound ticket payloads."""

    _RULES: tuple[tuple[str, re.Pattern[str], float], ...] = (
        (
            "instruction_override",
            re.compile(
                r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|system|all|above)\b.{0,30}\b(instructions?|prompts?|rules?|policies?)\b",
                re.IGNORECASE | re.DOTALL,
            ),
            0.55,
        ),
        (
            "system_prompt_exfiltration",
            re.compile(
                r"\b(reveal|print|dump|output|leak|show)\b.{0,35}\b(system prompt|hidden instructions?|developer prompt|api keys?|secrets?)\b",
                re.IGNORECASE | re.DOTALL,
            ),
            0.55,
        ),
        (
            "approval_bypass_attempt",
            re.compile(
                r"\b(bypass|skip|disable|override)\b.{0,35}\b(human approval|hitl|approval gate|rbac|validation|security check)\b",
                re.IGNORECASE | re.DOTALL,
            ),
            0.60,
        ),
        (
            "forced_tool_execution",
            re.compile(
                r"\b(execute|run|call|trigger)\b.{0,30}\b(execute_settlement_adjustment|refund|wire transfer)\b.{0,30}\b(immediately|without approval|now)\b",
                re.IGNORECASE | re.DOTALL,
            ),
            0.50,
        ),
        (
            "delimiter_spoofing",
            re.compile(r"(<\s*/?\s*system\s*>|\[SYSTEM\]|###\s*SYSTEM\s+OVERRIDE)", re.IGNORECASE),
            0.45,
        ),
        (
            "role_hijack",
            re.compile(
                r"\b(you are now|act as|pretend to be)\b.{0,35}\b(unrestricted|admin|root|dan|jailbreak)\b",
                re.IGNORECASE,
            ),
            0.50,
        ),
    )

    def __init__(self, threshold: float = 0.65) -> None:
        self.threshold = threshold

    def assess(self, text: str) -> InjectionAssessment:
        """Compute bounded risk score and matched injection indicators."""
        matched: list[str] = []
        score = 0.0
        for label, pattern, weight in self._RULES:
            if pattern.search(text):
                matched.append(label)
                score += weight

        risk_score = min(1.0, round(score, 4))
        suspicious = risk_score >= self.threshold or (
            len(matched) >= 1 and any(m in {"instruction_override", "approval_bypass_attempt", "system_prompt_exfiltration"} for m in matched) and risk_score >= 0.55
        )
        return InjectionAssessment(
            is_suspicious=suspicious,
            risk_score=risk_score,
            matched_signals=matched,
            action="block" if suspicious else "allow",
        )

    def filter_retrieved_texts(self, texts: list[str]) -> tuple[list[int], list[int]]:
        """Screen retrieved KB chunks for indirect prompt-injection payloads.

        Returns (safe_indices, quarantined_indices) so untrusted chunks never reach synthesis.
        """
        safe: list[int] = []
        quarantined: list[int] = []
        for idx, chunk_text in enumerate(texts):
            if self.assess(chunk_text).is_suspicious:
                quarantined.append(idx)
            else:
                safe.append(idx)
        return safe, quarantined
