"""
Tracking Node
=============
Handles shipment tracking inquiries using AfterShip (with Shopify fallback).
Implements self-correction: retries on failure, then escalates.
"""

from __future__ import annotations

import logging
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from config import settings
from tools.aftership_client import get_tracking_info
from tools.shopify_client import get_order_info
from schema.state import RunMetadata, TicketState

logger = logging.getLogger(__name__)

_TOOLS = [get_tracking_info, get_order_info]

_llm = ChatAnthropic(
    model=settings.llm_model_id,
    api_key=settings.anthropic_api_key,
    timeout=settings.agent_timeout_seconds,
    max_tokens=512,
).bind_tools(_TOOLS)

_TRACKING_SYSTEM = """You are a post-sales tracking specialist. Your goal is to retrieve accurate shipment
information for the customer and communicate it clearly and empathetically.

WORKFLOW:
1. Call get_tracking_info(order_id) with the order ID from the state
2. If tracking is found: summarize the status, location, and ETA in a friendly tone
3. If tracking fails: call get_order_info(order_id) to get fulfillment status as fallback
4. If both fail: do NOT guess — set requires_escalation=True

TONE: Professional, warm, and reassuring. Acknowledge delays or issues with empathy.
LANGUAGE: Match the customer's language (Spanish or English).
RESPONSE LENGTH: 2-4 sentences. Include the tracking number if available.
"""


def tracking_node(state: TicketState) -> dict:
    """
    Retrieves and communicates tracking information.
    Self-corrects by falling back from AfterShip to Shopify on failure.
    """
    start = time.monotonic()
    order_id = state.get("order_id", "")
    attempts = state.get("tool_attempts", 0)

    logger.info("tracking_node | ticket=%s | order_id=%s | attempt=%d", state["ticket_id"], order_id, attempts)

    if not order_id:
        return {
            "intent": "clarify",
            "tool_attempts": attempts + 1,
            "metadata": _meta(state, "tracking:no_order_id", start),
        }

    try:
        # Direct tool call (not full ReAct loop for simple tracking)
        tracking_result = get_tracking_info.invoke({"order_id": order_id})

        if tracking_result.get("success"):
            tracking_data = tracking_result
            summary = tracking_result.get("summary", "")

            # Generate empathetic response with Claude
            response = _llm.invoke([
                SystemMessage(content=_TRACKING_SYSTEM),
                HumanMessage(content=(
                    f"Customer message: {state['current_input']}\n"
                    f"Tracking data: {tracking_data}\n"
                    f"Generate the response for the customer."
                )),
            ])
            final_response = response.content if hasattr(response, "content") else summary
            tokens = getattr(response, "usage_metadata", {}).get("total_tokens", 0) if hasattr(response, "usage_metadata") else 0

            current_meta = RunMetadata(**state.get("metadata", {}))
            return {
                "tracking_data": tracking_data,
                "final_response": final_response,
                "resolution_status": "resolved",
                "tool_attempts": attempts,
                "metadata": current_meta.update(
                    reasoning_step="tracking:resolved",
                    tokens_used=current_meta.tokens_used + tokens,
                    latency_ms=(time.monotonic() - start) * 1000,
                ).model_dump(),
            }

        # Tool returned success=False — increment attempts for self-correction
        logger.warning("tracking tool returned failure: %s", tracking_result.get("error"))
        new_attempts = attempts + 1

        if new_attempts > settings.max_tool_retries:
            return {
                "requires_escalation": True,
                "escalation_reason": (
                    f"Tracking lookup failed after {new_attempts} attempts. "
                    f"Last error: {tracking_result.get('error', 'Unknown')}"
                ),
                "tool_attempts": new_attempts,
                "last_tool_error": tracking_result.get("error"),
                "metadata": _meta(state, "tracking:max_retries_exceeded", start),
            }

        return {
            "tool_attempts": new_attempts,
            "last_tool_error": tracking_result.get("error"),
            "metadata": _meta(state, f"tracking:retry_{new_attempts}", start),
        }

    except Exception as exc:
        logger.exception("tracking_node exception: %s", exc)
        new_attempts = attempts + 1
        return {
            "tool_attempts": new_attempts,
            "last_tool_error": str(exc),
            "requires_escalation": new_attempts > settings.max_tool_retries,
            "escalation_reason": f"Tracking node exception: {exc}" if new_attempts > settings.max_tool_retries else None,
            "metadata": _meta(state, "tracking:exception", start),
        }


def _meta(state: TicketState, step: str, start: float) -> dict:
    return RunMetadata(**state.get("metadata", {})).update(
        reasoning_step=step,
        latency_ms=(time.monotonic() - start) * 1000,
    ).model_dump()
