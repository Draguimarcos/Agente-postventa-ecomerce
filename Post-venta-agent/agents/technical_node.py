"""
Technical Support Node
======================
Handles technical issues using knowledge base search.
Escalates if no matching article is found with sufficient confidence.
"""

from __future__ import annotations

import logging
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from config import settings
from schema.state import RunMetadata, TicketState
from tools.knowledge_base import search_knowledge_base

logger = logging.getLogger(__name__)

_llm = ChatAnthropic(
    model=settings.llm_model_id,
    api_key=settings.anthropic_api_key,
    timeout=settings.agent_timeout_seconds,
    max_tokens=600,
)

_TECHNICAL_SYSTEM = """You are a technical support specialist for consumer electronics.
Given a knowledge base article and the customer's problem, generate a clear, step-by-step
troubleshooting response.

RULES:
- Present the steps as a numbered list for clarity
- Use simple, non-technical language
- Acknowledge the inconvenience empathetically in the first sentence
- End with: "If these steps don't resolve the issue, I'll connect you with a specialist."
- Match the customer's language (Spanish or English)
"""


def technical_node(state: TicketState) -> dict:
    """
    Searches KB for a solution and generates a structured troubleshooting response.
    Escalates if KB confidence is below threshold.
    """
    start = time.monotonic()
    message = state["current_input"]
    attempts = state.get("tool_attempts", 0)

    logger.info("technical_node | ticket=%s", state["ticket_id"])

    try:
        kb_result = search_knowledge_base.invoke({"query": message, "category": ""})

        if not kb_result.get("success") or kb_result.get("confidence", 0) < 0.5:
            logger.info("No KB match (confidence=%.2f) → escalating", kb_result.get("confidence", 0))
            return {
                "requires_escalation": True,
                "escalation_reason": (
                    f"No knowledge base solution found for: '{message[:100]}'. "
                    f"KB confidence: {kb_result.get('confidence', 0):.2f}."
                ),
                "tool_attempts": attempts + 1,
                "metadata": _meta(state, "technical:no_kb_match", start),
            }

        # Generate response using KB article
        response = _llm.invoke([
            SystemMessage(content=_TECHNICAL_SYSTEM),
            HumanMessage(content=(
                f"Customer problem: {message}\n\n"
                f"Knowledge base article:\n"
                f"Title: {kb_result['title']}\n"
                f"Solution: {kb_result['solution']}\n\n"
                f"Generate the troubleshooting response."
            )),
        ])

        final_response = response.content
        tokens = getattr(response, "usage_metadata", {}).get("total_tokens", 0) if hasattr(response, "usage_metadata") else 0

        current_meta = RunMetadata(**state.get("metadata", {}))
        return {
            "final_response": final_response,
            "resolution_status": "resolved",
            "tool_attempts": attempts,
            "metadata": current_meta.update(
                reasoning_step=f"technical:resolved:KB-{kb_result.get('article_id')}",
                confidence_score=kb_result.get("confidence", 0),
                tokens_used=current_meta.tokens_used + tokens,
                latency_ms=(time.monotonic() - start) * 1000,
            ).model_dump(),
        }

    except Exception as exc:
        logger.exception("technical_node exception: %s", exc)
        return {
            "requires_escalation": True,
            "escalation_reason": f"Technical node exception: {exc}",
            "tool_attempts": attempts + 1,
            "metadata": _meta(state, "technical:exception", start),
        }


def _meta(state: TicketState, step: str, start: float) -> dict:
    return RunMetadata(**state.get("metadata", {})).update(
        reasoning_step=step,
        latency_ms=(time.monotonic() - start) * 1000,
    ).model_dump()
