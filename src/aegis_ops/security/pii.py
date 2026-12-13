"""PII detection and masking before LLM inference, caching, and structured logging."""

import re
from aegis_ops.domain.models import PIIMatch


def _luhn_valid(digits: str) -> bool:
    """Validate candidate card numbers with Luhn checksum to minimize false positives."""
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


class PIIMasker:
    """Deterministic PII redactor for payment operations tickets and logs."""

    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    _PHONE_RE = re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
    )
    _CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
    _SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    _API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b")
    _IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")

    def mask(self, text: str) -> tuple[str, list[PIIMatch]]:
        """Mask sensitive entities and return redacted text plus entity metadata."""
        matches: list[PIIMatch] = []
        spans: list[tuple[int, int, str, str]] = []

        for m in self._API_KEY_RE.finditer(text):
            spans.append((m.start(), m.end(), "API_KEY", "[REDACTED_SECRET]"))

        for m in self._EMAIL_RE.finditer(text):
            spans.append((m.start(), m.end(), "EMAIL", "[REDACTED_EMAIL]"))

        for m in self._SSN_RE.finditer(text):
            spans.append((m.start(), m.end(), "GOV_ID", "[REDACTED_GOV_ID]"))

        for m in self._IBAN_RE.finditer(text):
            spans.append((m.start(), m.end(), "IBAN", "[REDACTED_IBAN]"))

        for m in self._CARD_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if _luhn_valid(digits):
                last4 = digits[-4:]
                spans.append((m.start(), m.end(), "CARD_PAN", f"[REDACTED_CARD_****{last4}]"))

        for m in self._PHONE_RE.finditer(text):
            # Avoid colliding with card PAN spans
            if any(not (m.end() <= s or m.start() >= e) for s, e, _, _ in spans):
                continue
            spans.append((m.start(), m.end(), "PHONE", "[REDACTED_PHONE]"))

        # Deduplicate overlapping spans, preserving earliest / longest
        spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        filtered: list[tuple[int, int, str, str]] = []
        cursor = -1
        for s, e, ent, token in spans:
            if s >= cursor:
                filtered.append((s, e, ent, token))
                cursor = e

        if not filtered:
            return text, []

        chunks: list[str] = []
        last_idx = 0
        for s, e, ent, token in filtered:
            chunks.append(text[last_idx:s])
            chunks.append(token)
            matches.append(PIIMatch(entity_type=ent, start=s, end=e, masked_token=token))
            last_idx = e
        chunks.append(text[last_idx:])
        return "".join(chunks), matches
