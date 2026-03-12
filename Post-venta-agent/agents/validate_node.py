"""
Validate Input Node
===================
First node in the graph. Runs before triage.

Responsibilities:
1. Sanitize the raw customer message
2. Extract order_id via regex if present
3. Validate order_id format AND existence in mock DB
4. Detect intent shortcuts for obvious escalation triggers
5. Update state with validated fields or route to clarify
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from schema.state import RunMetadata, TicketState

logger = logging.getLogger(__name__)

# ── Order ID patterns ─────────────────────────────────────────────────────────
# Accepts: ORD-1001, ord-1001, 1001, #1001
_ORDER_ID_PATTERN = re.compile(
    r"\b(?:ORD-?)?(\d{3,8})\b",
    re.IGNORECASE,
)

_MOCK_ORDERS_PATH = Path(__file__).parent.parent / "mock_data" / "orders.json"

# Keywords that force immediate escalation regardless of order_id
_CRITICAL_KEYWORDS = frozenset([
    "lawyer", "lawsuit", "sue", "legal", "fraud", "scam", "police",
    "chargeback", "abogado", "demanda", "estafa", "policia",
])


def _load_order_ids() -> frozenset[str]:
    """Load valid order IDs from mock DB for existence validation."""
    try:
        with open(_MOCK_ORDERS_PATH) as f:
            return frozenset(json.load(f).keys())
    except Exception:
        return frozenset()


def validate_input_node(state: TicketState) -> dict:
    """
    Validates and enriches the raw user message before triage.

    State mutations returned:
    - messages: appends HumanMessage
    - order_id: extracted and normalized if found
    - intent: set to 'clarify' if order_id invalid, keeps 'unknown' otherwise
    - requires_escalation: True if critical keywords detected
    - escalation_reason: set if critical keywords found
    - metadata: updated with reasoning_step
    """
    start = time.monotonic()
    raw_message = state["current_input"].strip()

    logger.info("validate_input | ticket=%s | message_len=%d", state["ticket_id"], len(raw_message))

    updates: dict = {
        "messages": [HumanMessage(content=raw_message)],
    }

    # ── 1. Critical keyword check (immediate escalation) ──────────────────
    message_lower = raw_message.lower()
    found_critical = [kw for kw in _CRITICAL_KEYWORDS if kw in message_lower]
    if found_critical:
        logger.warning("Critical keywords detected: %s", found_critical)
        updates["requires_escalation"] = True
        updates["escalation_reason"] = (
            f"Critical language detected in customer message: {found_critical}. "
            "Immediate escalation required."
        )
        updates["sentiment"] = "urgent"
        updates["metadata"] = _update_metadata(state, "validate:critical_escalation", start)
        return updates

    # ── 2. Extract order_id via regex ─────────────────────────────────────
    match = _ORDER_ID_PATTERN.search(raw_message)
    extracted_id: str | None = None

    if match:
        numeric_part = match.group(1)
        extracted_id = f"ORD-{numeric_part}"
        logger.info("Extracted order_id: %s", extracted_id)

        # ── 3. Existence validation ───────────────────────────────────────
        valid_ids = _load_order_ids()
        if valid_ids and extracted_id not in valid_ids:
            logger.warning("order_id %s not found in mock DB", extracted_id)
            updates["order_id"] = extracted_id  # Store even if invalid, for context
            updates["intent"] = "clarify"
            updates["metadata"] = _update_metadata(state, "validate:invalid_order_id", start)
            return updates

        updates["order_id"] = extracted_id
    else:
        logger.info("No order_id found in message — will route to triage for intent detection.")

    # ── 4. Pass through to triage ─────────────────────────────────────────
    updates["metadata"] = _update_metadata(state, "validate:passed", start)
    return updates


def _update_metadata(state: TicketState, step: str, start: float) -> dict:
    current = RunMetadata(**state.get("metadata", {}))
    return current.update(
        reasoning_step=step,
        latency_ms=(time.monotonic() - start) * 1000,
    ).model_dump()
