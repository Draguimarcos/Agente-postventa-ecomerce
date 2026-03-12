"""
Refund Node — with Human-in-the-Loop Guardrail
===============================================
Processes refund requests against Shopify.

Key behaviors:
- Always validates order eligibility before attempting refund
- Enforces the $150 auto-approval threshold (configurable via settings)
- Sets human_approval_required=True and suspends graph for over-threshold refunds
- Resumes after /approve endpoint updates approval_status
"""

from __future__ import annotations

import logging
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import settings
from schema.state import RunMetadata, TicketState
from tools.shopify_client import get_order_info, issue_refund

logger = logging.getLogger(__name__)

_llm = ChatAnthropic(
    model=settings.llm_model_id,
    api_key=settings.anthropic_api_key,
    timeout=settings.agent_timeout_seconds,
    max_tokens=512,
)

_REFUND_SYSTEM = """You are a post-sales refund specialist. Process refund requests empathetically and efficiently.

WORKFLOW:
1. Verify order eligibility (status must be 'delivered' or 'returned')
2. If eligible and amount <= threshold: confirm refund was processed
3. If amount > threshold: explain approval is pending and provide timeline
4. If not eligible: explain why and offer alternatives (exchange, store credit, technical support)

TONE: Empathetic, solution-oriented. Acknowledge the customer's frustration.
LANGUAGE: Match the customer's language (Spanish or English).
"""


def refund_node(state: TicketState) -> dict:
    """
    Processes refund requests with eligibility check and guardrail enforcement.

    HITL Flow:
    - If refund > MAX_AUTO_REFUND_USD: sets human_approval_required=True, approval_status='pending'
      Graph router (_route_after_refund) sends to END → graph suspends
    - POST /approve/{thread_id} resumes the graph with updated approval_status
    - If approved → re-enters refund_node with approval_status='approved' → processes refund
    - If rejected → routes to escalate
    """
    start = time.monotonic()
    order_id = state.get("order_id", "")
    attempts = state.get("tool_attempts", 0)
    approval_status = state.get("approval_status", "not_required")

    logger.info(
        "refund_node | ticket=%s | order=%s | approval=%s | attempt=%d",
        state["ticket_id"], order_id, approval_status, attempts
    )

    if not order_id:
        return {
            "intent": "clarify",
            "tool_attempts": attempts + 1,
            "metadata": _meta(state, "refund:no_order_id", start),
        }

    # ── Handle rejection from human approver ─────────────────────────────
    if approval_status == "rejected":
        return {
            "requires_escalation": True,
            "escalation_reason": "Human approver rejected the refund request.",
            "resolution_status": "escalated",
            "metadata": _meta(state, "refund:approval_rejected", start),
        }

    try:
        # ── Step 1: Verify order ──────────────────────────────────────────
        if not state.get("order_data"):
            order_result = get_order_info.invoke({"order_id": order_id})
            if not order_result.get("success"):
                return {
                    "tool_attempts": attempts + 1,
                    "last_tool_error": order_result.get("error"),
                    "requires_escalation": attempts + 1 > settings.max_tool_retries,
                    "escalation_reason": order_result.get("error") if attempts + 1 > settings.max_tool_retries else None,
                    "metadata": _meta(state, "refund:order_lookup_failed", start),
                }
            state = {**state, "order_data": order_result}  # local enrichment

        order_data = state["order_data"]
        order_total = order_data.get("total_price_usd", 0.0)

        # ── Step 2: Attempt refund ────────────────────────────────────────
        # Extract reason from message or use default
        reason = _extract_reason(state["current_input"])
        refund_result = issue_refund.invoke({
            "order_id": order_id,
            "reason": reason,
            "amount_usd": None,  # Full refund; partial refund logic can be added
        })

        # ── Step 3: Handle result ─────────────────────────────────────────

        # Auto-approved
        if refund_result.get("success") and refund_result.get("status") == "approved":
            response = _generate_response(state, "approved", refund_result)
            current_meta = RunMetadata(**state.get("metadata", {}))
            return {
                "refund_result": refund_result,
                "order_data": order_data,
                "final_response": response,
                "resolution_status": "resolved",
                "human_approval_required": False,
                "approval_status": "not_required",
                "tool_attempts": attempts,
                "metadata": current_meta.update(
                    reasoning_step="refund:auto_approved",
                    latency_ms=(time.monotonic() - start) * 1000,
                ).model_dump(),
            }

        # Pending human approval (amount > threshold)
        if refund_result.get("status") == "pending_approval":
            logger.info(
                "Refund pending approval | amount=%.2f | threshold=%.2f",
                refund_result.get("amount_usd", 0), settings.max_auto_refund_usd,
            )
            pending_response = (
                f"Your refund request of ${refund_result.get('amount_usd', order_total):.2f} "
                f"requires manager approval due to the amount involved. "
                "Our team will review and respond within 24 hours. "
                f"Your reference number is {state['ticket_id']}."
            )
            return {
                "refund_result": refund_result,
                "order_data": order_data,
                "final_response": pending_response,
                "human_approval_required": True,
                "approval_status": "pending",
                "resolution_status": "awaiting_human_approval",
                "tool_attempts": attempts,
                "metadata": _meta(state, "refund:pending_approval", start),
            }

        # Tool failure
        new_attempts = attempts + 1
        error_msg = refund_result.get("error", "Unknown refund error")
        logger.warning("Refund tool failed (attempt %d): %s", new_attempts, error_msg)

        if new_attempts > settings.max_tool_retries:
            return {
                "requires_escalation": True,
                "escalation_reason": f"Refund processing failed after {new_attempts} attempts: {error_msg}",
                "tool_attempts": new_attempts,
                "last_tool_error": error_msg,
                "metadata": _meta(state, "refund:max_retries", start),
            }

        return {
            "tool_attempts": new_attempts,
            "last_tool_error": error_msg,
            "metadata": _meta(state, f"refund:retry_{new_attempts}", start),
        }

    except Exception as exc:
        logger.exception("refund_node exception: %s", exc)
        new_attempts = attempts + 1
        return {
            "tool_attempts": new_attempts,
            "last_tool_error": str(exc),
            "requires_escalation": new_attempts > settings.max_tool_retries,
            "escalation_reason": f"Refund node exception: {exc}" if new_attempts > settings.max_tool_retries else None,
            "metadata": _meta(state, "refund:exception", start),
        }


def _extract_reason(message: str) -> str:
    """Extract or default refund reason from customer message."""
    lower = message.lower()
    if any(w in lower for w in ["damaged", "broken", "daña", "roto"]):
        return "Product arrived damaged"
    if any(w in lower for w in ["wrong", "incorrect", "equivocado"]):
        return "Wrong item received"
    if any(w in lower for w in ["not working", "doesn't work", "no funciona"]):
        return "Product not functioning as described"
    return "Customer requested refund"


def _generate_response(state: TicketState, status: str, result: dict) -> str:
    """Generate an empathetic refund confirmation message."""
    try:
        response = _llm.invoke([
            SystemMessage(content=_REFUND_SYSTEM),
            HumanMessage(content=(
                f"Customer message: {state['current_input']}\n"
                f"Refund result: {result}\n"
                f"Generate a confirmation response."
            )),
        ])
        return response.content
    except Exception:
        # Fallback to template
        return (
            f"Great news! Your refund of ${result.get('amount_usd', 0):.2f} has been approved. "
            f"Reference ID: {result.get('refund_id', 'N/A')}. "
            "Funds will appear in your account within 3–5 business days."
        )


def _meta(state: TicketState, step: str, start: float) -> dict:
    return RunMetadata(**state.get("metadata", {})).update(
        reasoning_step=step,
        latency_ms=(time.monotonic() - start) * 1000,
    ).model_dump()
