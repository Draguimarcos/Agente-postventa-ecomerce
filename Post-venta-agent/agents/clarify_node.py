"""
Clarify Node
============
Asks the customer for missing information when:
- The message is too ambiguous for triage to classify
- The order_id is invalid or not found
- A tool requires data that wasn't provided

After clarification, routes back to triage for re-classification.
Escalates if max clarification attempts are exceeded.
"""

from __future__ import annotations

import logging
import time

from langchain_core.messages import AIMessage

from config import settings
from schema.state import RunMetadata, TicketState

logger = logging.getLogger(__name__)

# Clarification templates (selected based on what's missing)
_CLARIFICATION_MESSAGES = {
    "missing_order_id": (
        "I'd be happy to help you! Could you please provide your order number? "
        "It usually looks like 'ORD-1001' and can be found in your confirmation email."
    ),
    "invalid_order_id": (
        "I couldn't find order {order_id} in our system. "
        "Could you double-check the order number? "
        "It should be in your confirmation email (format: ORD-XXXX)."
    ),
    "ambiguous_intent": (
        "I want to make sure I help you correctly. Could you tell me more about what you need? "
        "For example: Are you asking about your order's delivery status, "
        "requesting a refund, or having a technical issue with a product?"
    ),
    "default": (
        "I need a bit more information to assist you. "
        "Could you describe your issue in more detail and include your order number if relevant?"
    ),
}

_CLARIFICATION_ES = {
    "missing_order_id": (
        "¡Con gusto te ayudo! ¿Podrías proporcionarme tu número de pedido? "
        "Suele tener el formato 'ORD-1001' y lo encontrarás en tu email de confirmación."
    ),
    "invalid_order_id": (
        "No encontré el pedido {order_id} en nuestro sistema. "
        "¿Podrías verificar el número de pedido? "
        "Debería estar en tu email de confirmación (formato: ORD-XXXX)."
    ),
    "ambiguous_intent": (
        "Quiero asegurarme de ayudarte correctamente. ¿Podrías contarme más sobre lo que necesitas? "
        "Por ejemplo: ¿Consultas sobre el estado de envío, solicitás un reembolso "
        "o tenés un problema técnico con un producto?"
    ),
    "default": (
        "Necesito un poco más de información para ayudarte. "
        "¿Podrías describir tu consulta con más detalle e incluir tu número de pedido si aplica?"
    ),
}


def _detect_language(message: str) -> str:
    """Simple heuristic: detect Spanish vs English."""
    spanish_markers = ["hola", "ayuda", "pedido", "donde", "quiero", "necesito", "gracias", "por favor", "reembolso"]
    lower = message.lower()
    return "es" if any(m in lower for m in spanish_markers) else "en"


def clarify_node(state: TicketState) -> dict:
    """
    Generates a targeted clarification question and appends it to messages.
    Increments tool_attempts to track how many clarification rounds have occurred.
    Routing function escalates if attempts exceed max_tool_retries.
    """
    start = time.monotonic()
    message = state["current_input"]
    order_id = state.get("order_id")
    attempts = state.get("tool_attempts", 0)

    logger.info("clarify_node | ticket=%s | attempts=%d | order_id=%s", state["ticket_id"], attempts, order_id)

    # Detect language for localized response
    lang = _detect_language(message)
    templates = _CLARIFICATION_ES if lang == "es" else _CLARIFICATION_MESSAGES

    # Select appropriate clarification type
    if not order_id:
        clarification_key = "missing_order_id"
    elif order_id and state.get("intent") == "clarify" and state.get("last_tool_error"):
        # Invalid order ID (set by validate_node when ID not in DB)
        clarification_key = "invalid_order_id"
    elif state.get("metadata", {}).get("reasoning_step", "").startswith("triage:clarify"):
        clarification_key = "ambiguous_intent"
    else:
        clarification_key = "default"

    clarification_text = templates[clarification_key].format(order_id=order_id or "")

    logger.info("clarify_node | key=%s | lang=%s", clarification_key, lang)

    current_meta = RunMetadata(**state.get("metadata", {}))
    return {
        "messages": [AIMessage(content=clarification_text)],
        "final_response": clarification_text,
        "resolution_status": "awaiting_clarification",
        "tool_attempts": attempts + 1,
        "metadata": current_meta.update(
            reasoning_step=f"clarify:{clarification_key}",
            latency_ms=(time.monotonic() - start) * 1000,
        ).model_dump(),
    }
