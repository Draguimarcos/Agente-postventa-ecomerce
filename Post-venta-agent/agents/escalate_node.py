"""
Escalation Node
===============
Terminal node for cases requiring human intervention.

Responsibilities:
1. Call the escalation tool to create a human support ticket
2. Generate an empathetic customer-facing message
3. Build a technical summary for the human agent (internal)
4. Update state to 'escalated'
"""

from __future__ import annotations

import logging
import time

from langchain_core.messages import AIMessage

from config import settings
from schema.state import RunMetadata, TicketState
from tools.escalation_tool import escalate_to_human

logger = logging.getLogger(__name__)


def _determine_priority(state: TicketState) -> str:
    """Infer escalation priority from state."""
    sentiment = state.get("sentiment", "neutral")
    attempts = state.get("tool_attempts", 0)
    reason = state.get("escalation_reason", "")

    if sentiment == "urgent" or "legal" in reason.lower() or "fraud" in reason.lower():
        return "critical"
    if attempts >= settings.max_tool_retries or "failed" in reason.lower():
        return "high"
    if sentiment == "negative":
        return "medium"
    return "low"


def _build_technical_summary(state: TicketState) -> str:
    """Build internal summary for the human agent."""
    lines = [
        f"Ticket ID: {state['ticket_id']}",
        f"Thread ID: {state['thread_id']}",
        f"Order ID: {state.get('order_id', 'N/A')}",
        f"Intent classified: {state.get('intent', 'unknown')}",
        f"Sentiment: {state.get('sentiment', 'unknown')}",
        f"Tool attempts: {state.get('tool_attempts', 0)}",
        f"Last tool error: {state.get('last_tool_error', 'None')}",
        f"Escalation reason: {state.get('escalation_reason', 'Not specified')}",
        f"Metadata: {state.get('metadata', {})}",
    ]
    if state.get("order_data"):
        order = state["order_data"]
        lines.append(f"Order status: {order.get('status')} | Total: ${order.get('total_price_usd', 0):.2f}")
    return "\n".join(lines)


def escalate_node(state: TicketState) -> dict:
    """
    Creates a human support ticket and generates the customer-facing escalation message.
    """
    start = time.monotonic()
    reason = state.get("escalation_reason") or "Automated resolution was not possible."
    priority = _determine_priority(state)
    technical_summary = _build_technical_summary(state)

    logger.warning(
        "escalate_node | ticket=%s | priority=%s | reason=%s",
        state["ticket_id"], priority, reason[:100],
    )

    try:
        esc_result = escalate_to_human.invoke({
            "reason": reason,
            "priority": priority,
            "technical_summary": technical_summary,
        })

        customer_message = esc_result.get(
            "message_for_customer",
            "I've connected you with our support team. A specialist will be with you shortly.",
        )

        current_meta = RunMetadata(**state.get("metadata", {}))
        return {
            "messages": [AIMessage(content=customer_message)],
            "final_response": customer_message,
            "resolution_status": "escalated",
            "requires_escalation": True,
            "metadata": current_meta.update(
                reasoning_step=f"escalate:priority_{priority}",
                latency_ms=(time.monotonic() - start) * 1000,
            ).model_dump(),
        }

    except Exception as exc:
        logger.exception("escalate_node exception: %s", exc)
        fallback_msg = (
            "I apologize for the difficulty. Please contact our support team directly "
            "at support@company.com or call 1-800-XXX-XXXX. Reference your ticket: "
            f"{state['ticket_id']}."
        )
        return {
            "messages": [AIMessage(content=fallback_msg)],
            "final_response": fallback_msg,
            "resolution_status": "escalated",
            "metadata": _meta(state, "escalate:exception_fallback", start),
        }


def _meta(state: TicketState, step: str, start: float) -> dict:
    return RunMetadata(**state.get("metadata", {})).update(
        reasoning_step=step,
        latency_ms=(time.monotonic() - start) * 1000,
    ).model_dump()
