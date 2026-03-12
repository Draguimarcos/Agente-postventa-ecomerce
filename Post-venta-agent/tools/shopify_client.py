"""
Shopify Mock Client — LangChain @tool definitions
==================================================
Wraps mock Shopify API calls as LangChain tools so Claude can invoke
them via function calling during graph execution.

Each tool has a detailed docstring because Claude uses it verbatim to
decide WHEN and HOW to call the tool. Docstrings are the prompt.

Mock data source: /mock_data/orders.json
Real replacement: swap _load_orders() for httpx calls to Shopify REST API.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from schema.errors import RefundGuardrailError, ToolAPIError

logger = logging.getLogger(__name__)

_MOCK_DATA_PATH = Path(__file__).parent.parent / "mock_data" / "orders.json"


def _load_orders() -> dict:
    """Load mock orders from JSON file. In production, replace with Redis cache."""
    with open(_MOCK_DATA_PATH, "r") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────────
# Tool 1: get_order_info
# ──────────────────────────────────────────────────────────────────────────────

@tool
def get_order_info(order_id: str) -> dict:
    """
    Retrieve complete order information from Shopify for a given order ID.

    USE THIS TOOL WHEN:
    - The customer mentions an order ID and you need to verify it exists
    - You need to check the order status before processing a refund
    - You need the order total to evaluate refund eligibility
    - The customer asks about their purchase history or order details

    DO NOT USE THIS TOOL WHEN:
    - You already have order data in the current state (avoid duplicate calls)
    - The customer has not provided any order ID (ask for it first)

    ARGS:
        order_id (str): The order identifier in format 'ORD-XXXX' or numeric.
                        Must be non-empty. Examples: 'ORD-1001', '1001'.

    RETURNS (dict):
        On success:
            {
                "success": True,
                "order_id": str,
                "customer_email": str,
                "status": str,           # pending | fulfilled | delivered | cancelled | returned
                "total_price_usd": float,
                "fulfillment_status": str,
                "created_at": str,       # ISO 8601
                "line_items": list[dict] # [{"name": str, "quantity": int, "price": float}]
            }
        On failure:
            {
                "success": False,
                "error": str,
                "order_id": str
            }

    SELF-CORRECTION GUIDANCE:
    - If success=False and error contains 'not found': inform the customer the
      order ID doesn't exist and ask them to verify it.
    - If success=False and error contains 'timeout': retry once, then escalate.
    """
    logger.info("Tool: get_order_info | order_id=%s", order_id)
    try:
        orders = _load_orders()
        normalized_id = order_id.strip().upper()
        if not normalized_id.startswith("ORD-"):
            normalized_id = f"ORD-{normalized_id}"

        if normalized_id not in orders:
            return {
                "success": False,
                "error": f"Order '{normalized_id}' not found in system.",
                "order_id": normalized_id,
            }

        order = orders[normalized_id]
        return {"success": True, **order}

    except FileNotFoundError:
        raise ToolAPIError(
            message="Mock orders database file not found.",
            node_name="get_order_info",
            api_name="Shopify",
        )
    except Exception as exc:
        logger.exception("get_order_info failed: %s", exc)
        return {"success": False, "error": str(exc), "order_id": order_id}


# ──────────────────────────────────────────────────────────────────────────────
# Tool 2: issue_refund
# ──────────────────────────────────────────────────────────────────────────────

@tool
def issue_refund(order_id: str, reason: str, amount_usd: Optional[float] = None) -> dict:
    """
    Issue a refund for an order via Shopify. Subject to business guardrails.

    USE THIS TOOL WHEN:
    - The customer explicitly requests a refund or return
    - The order status is 'delivered' or 'returned' (eligible states)
    - Human approval has been granted (approval_status = 'approved') for
      amounts exceeding the auto-approval threshold ($150 USD)
    - You have already verified the order exists via get_order_info

    DO NOT USE THIS TOOL WHEN:
    - You have NOT called get_order_info first — always verify the order exists
    - The order status is 'pending' or 'in_transit' (not yet delivered)
    - The customer is asking about refund policy (answer directly, no tool needed)
    - human_approval_required=True and approval_status is NOT 'approved'
      (the graph will suspend and wait for a human to approve via /approve endpoint)

    GUARDRAILS (enforced internally):
    - Orders with status 'pending', 'fulfilled', 'cancelled' are NOT eligible
    - Refunds > $150 USD require human approval (raises RefundGuardrailError,
      which sets human_approval_required=True in state and suspends the graph)
    - If amount_usd is None, the full order total is refunded

    ARGS:
        order_id (str):     The order ID to refund. Format: 'ORD-XXXX'.
        reason (str):       Clear reason for refund. Examples:
                            'Product arrived damaged', 'Wrong item received',
                            'Customer changed mind within return window'.
        amount_usd (float): Optional. Partial refund amount in USD.
                            If None, refunds the full order total.

    RETURNS (dict):
        On success (auto-approved):
            {
                "success": True,
                "refund_id": str,
                "status": "approved",
                "amount_usd": float,
                "estimated_processing_days": int,
                "message": str
            }
        On pending human approval:
            {
                "success": False,
                "status": "pending_approval",
                "reason": "Amount exceeds auto-approval threshold",
                "amount_usd": float,
                "threshold_usd": float
            }
        On failure:
            {
                "success": False,
                "error": str,
                "order_id": str
            }
    """
    logger.info("Tool: issue_refund | order_id=%s | amount=%s | reason=%s", order_id, amount_usd, reason)

    try:
        orders = _load_orders()
        normalized_id = order_id.strip().upper()
        if not normalized_id.startswith("ORD-"):
            normalized_id = f"ORD-{normalized_id}"

        if normalized_id not in orders:
            return {
                "success": False,
                "error": f"Order '{normalized_id}' not found.",
                "order_id": normalized_id,
            }

        order = orders[normalized_id]
        order_status = order.get("status", "")

        # Eligibility check
        eligible_statuses = {"delivered", "returned"}
        if order_status not in eligible_statuses:
            return {
                "success": False,
                "error": (
                    f"Order '{normalized_id}' is not eligible for refund. "
                    f"Current status: '{order_status}'. "
                    f"Eligible statuses: {eligible_statuses}."
                ),
                "order_id": normalized_id,
            }

        refund_amount = amount_usd if amount_usd is not None else order["total_price_usd"]

        # Guardrail: amounts above threshold require human approval
        if refund_amount > settings.max_auto_refund_usd:
            logger.warning(
                "Refund guardrail triggered | order=%s | amount=%.2f | threshold=%.2f",
                normalized_id, refund_amount, settings.max_auto_refund_usd,
            )
            return {
                "success": False,
                "status": "pending_approval",
                "reason": (
                    f"Refund of ${refund_amount:.2f} exceeds the auto-approval "
                    f"limit of ${settings.max_auto_refund_usd:.2f}. "
                    "Human approval required."
                ),
                "amount_usd": refund_amount,
                "threshold_usd": settings.max_auto_refund_usd,
                "order_id": normalized_id,
            }

        # Process refund (mock — in production: POST /refunds.json)
        refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        return {
            "success": True,
            "refund_id": refund_id,
            "status": "approved",
            "amount_usd": refund_amount,
            "estimated_processing_days": 3,
            "message": (
                f"Refund of ${refund_amount:.2f} approved for order {normalized_id}. "
                f"Reference ID: {refund_id}. "
                "Funds will appear in 3–5 business days."
            ),
            "order_id": normalized_id,
        }

    except Exception as exc:
        logger.exception("issue_refund failed: %s", exc)
        return {"success": False, "error": str(exc), "order_id": order_id}
