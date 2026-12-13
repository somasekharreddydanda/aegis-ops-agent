"""Pluggable LLM synthesis providers with strict citation-grounded formatting."""

from abc import ABC, abstractmethod
import json
import re
from typing import Any
import httpx
from aegis_ops.domain.models import RetrievalHit, ToolExecutionResult


class BaseGroundedSynthesizer(ABC):
    """Generates citation-grounded structured triage draft responses."""

    @abstractmethod
    async def synthesize(
        self,
        ticket_subject: str,
        ticket_body: str,
        intent: str,
        route_tier: str,
        evidence: list[RetrievalHit],
        tool_results: list[ToolExecutionResult],
        recommended_action: str,
    ) -> str:
        """Produce a grounded operational response citing retrieved chunk IDs."""


class GroundedDeterministicSynthesizer(BaseGroundedSynthesizer):
    """Zero-cost local grounded synthesizer extracting cited statements from top retrieved evidence."""

    async def synthesize(
        self,
        ticket_subject: str,
        ticket_body: str,
        intent: str,
        route_tier: str,
        evidence: list[RetrievalHit],
        tool_results: list[ToolExecutionResult],
        recommended_action: str,
    ) -> str:
        if not evidence:
            return (
                f"Ticket categorized as {intent} via {route_tier}; no RBAC-authorized runbook "
                f"evidence matched the caller's role. Recommended next step: {recommended_action}."
            )

        lead = evidence[0]
        supporting = evidence[1] if len(evidence) > 1 else lead

        lead_sentence = self._extract_best_sentence(lead.chunk.content, ticket_subject + " " + ticket_body)
        sec_sentence = self._extract_best_sentence(supporting.chunk.content, ticket_body)

        lines: list[str] = [
            f"Per {lead.chunk.title} ({lead.chunk.section_path}): {lead_sentence} [{lead.chunk.chunk_id}].",
        ]

        if supporting.chunk.chunk_id != lead.chunk.chunk_id:
            lines.append(
                f"Policy guidance ({supporting.chunk.section_path}): {sec_sentence} [{supporting.chunk.chunk_id}]."
            )

        for tr in tool_results:
            if tr.tool_name == "lookup_merchant_account" and tr.output.get("found"):
                lines.append(
                    f"Merchant {tr.output.get('merchant_id')} status={tr.output.get('payout_status')} "
                    f"with pending=${tr.output.get('pending_payout_usd')} under {lead.chunk.title} [{lead.chunk.chunk_id}]."
                )
            elif tr.tool_name == "create_escalation_ticket" and tr.output.get("escalation_id"):
                lines.append(
                    f"Escalation {tr.output['escalation_id']} ({tr.output.get('severity')}) opened per {lead.chunk.section_path} [{lead.chunk.chunk_id}]."
                )
            elif tr.tool_name == "execute_settlement_adjustment" and tr.status == "executed":
                lines.append(
                    f"Adjustment {tr.output.get('adjustment_id')} (${tr.output.get('amount_usd')}) posted with approval from "
                    f"{tr.output.get('approved_by')} per {lead.chunk.title} [{lead.chunk.chunk_id}]."
                )

        if recommended_action:
            lines.append(f"Action under {lead.chunk.title} ({lead.chunk.section_path}): {lead_sentence} [{lead.chunk.chunk_id}].")
        return "\n".join(lines)

    @staticmethod
    def _extract_best_sentence(content: str, query: str) -> str:
        sentences = [s.strip().rstrip(".") for s in re.split(r"(?<=[.!?])\s+|\n+", content) if len(s.strip()) > 20]
        if not sentences:
            return content.strip()[:200].rstrip(".")
        q_words = set(re.findall(r"[a-z0-9_+-]+", query.lower()))
        best = max(
            sentences,
            key=lambda s: len(q_words & set(re.findall(r"[a-z0-9_+-]+", s.lower()))),
        )
        return re.sub(r"\s+", " ", best)[:220].rstrip(".")


class OpenAICompatibleSynthesizer(BaseGroundedSynthesizer):
    """OpenAI-compatible /v1/chat/completions adapter with strict citation prompt."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._fallback = GroundedDeterministicSynthesizer()

    async def synthesize(
        self,
        ticket_subject: str,
        ticket_body: str,
        intent: str,
        route_tier: str,
        evidence: list[RetrievalHit],
        tool_results: list[ToolExecutionResult],
        recommended_action: str,
    ) -> str:
        if not self.api_key or not self.base_url:
            return await self._fallback.synthesize(
                ticket_subject, ticket_body, intent, route_tier, evidence, tool_results, recommended_action
            )

        context_blocks = "\n\n".join(
            f"[{h.chunk.chunk_id}] ({h.chunk.section_path}): {h.chunk.content}" for h in evidence[:5]
        )
        tool_summary = json.dumps([t.model_dump() for t in tool_results], default=str)
        prompt = (
            "You are an enterprise BFSI payment operations specialist. Write a concise, factual triage response "
            "using ONLY the provided evidence chunks and tool outputs. Every factual sentence MUST end with [chunk_id].\n\n"
            f"Intent: {intent}\nSubject: {ticket_subject}\nBody: {ticket_body}\n"
            f"Tool Results: {tool_summary}\nRecommended Action: {recommended_action}\n\nEvidence:\n{context_blocks}"
        )

        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data["choices"][0]["message"]["content"].strip()


class BedrockSynthesizer(BaseGroundedSynthesizer):
    """Amazon Bedrock Converse API grounded synthesis adapter."""

    def __init__(self, region: str, model_id: str) -> None:
        self.region = region
        self.model_id = model_id
        self._fallback = GroundedDeterministicSynthesizer()

    async def synthesize(
        self,
        ticket_subject: str,
        ticket_body: str,
        intent: str,
        route_tier: str,
        evidence: list[RetrievalHit],
        tool_results: list[ToolExecutionResult],
        recommended_action: str,
    ) -> str:
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError:
            return await self._fallback.synthesize(
                ticket_subject, ticket_body, intent, route_tier, evidence, tool_results, recommended_action
            )

        client = boto3.client("bedrock-runtime", region_name=self.region)
        context_blocks = "\n".join(f"[{h.chunk.chunk_id}] {h.chunk.content}" for h in evidence[:5])
        prompt = (
            f"Triage payment ops ticket ({intent}). Cite [chunk_id] on every sentence.\n"
            f"Ticket: {ticket_subject} - {ticket_body}\nTools: {json.dumps([t.model_dump() for t in tool_results], default=str)}\n"
            f"Recommended action: {recommended_action}\nEvidence:\n{context_blocks}"
        )
        response = client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.1, "maxTokens": 450},
        )
        return response["output"]["message"]["content"][0]["text"].strip()


def create_synthesizer(
    provider: str,
    openai_base_url: str = "",
    openai_api_key: str = "",
    openai_model: str = "gpt-4o-mini",
    aws_region: str = "us-east-1",
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0",
) -> BaseGroundedSynthesizer:
    """Factory creating configured grounded response synthesizer."""
    if provider == "openai_compatible":
        return OpenAICompatibleSynthesizer(openai_base_url, openai_api_key, openai_model)
    if provider == "bedrock":
        return BedrockSynthesizer(aws_region, bedrock_model_id)
    return GroundedDeterministicSynthesizer()
