"""
AfterShip Mock Client — LangChain @tool definitions
====================================================
Provides tracking information for orders via AfterShip mock data.
Falls back to Shopify fulfillment data if AfterShip returns no result
(self-correction / alternate route pattern).

Mock data source: /mock_data/tracking.json
Real replacement: swap _load_tracking() for httpx calls to AfterShip API v4.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_core.tools import tool

from schema.errors import ToolAPIError

logger = logging.getLogger(__name__)

_MOCK_TRACKING_PATH = Path(__file__).parent.parent / "mock_data" / "tracking.json"
_MOCK_ORDERS_PATH = Path(__file__).parent.parent / "mock_data" / "orders.json"


def _load_tracking() -> dict:
    with open(_MOCK_TRACKING_PATH, "r") as f:
        return json.load(f)


def _load_orders() -> dict:
    with open(_MOCK_ORDERS_PATH, "r") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────────
# Tool: get_tracking_info
# ──────────────────────────────────────────────────────────────────────────────

@tool
def get_tracking_info(order_id: str) -> dict:
    """
    Retrieve real-time shipment tracking information for an order.

    USE THIS TOOL WHEN:
    - The customer asks where their order is, when it will arrive, or
      why they haven't received it yet
    - The customer mentions keywords like: 'tracking', 'shipped', 'delivery',
      'package', 'where is', 'arriving', 'delayed'
    - You need to verify whether an item has been delivered before processing
      a refund or complaint

    DO NOT USE THIS TOOL WHEN:
    - The customer is asking about refunds or returns (use issue_refund instead)
    - The order status from get_order_info is 'pending' or 'cancelled'
      (not yet shipped — inform the customer directly)
    - You already have fresh tracking_data in the current state

    SELF-CORRECTION BEHAVIOR:
    - If AfterShip returns no data (success=False, source='aftership'),
      the tool AUTOMATICALLY falls back to Shopify fulfillment data.
    - If both sources fail, return success=False and set requires_escalation=True.
    - Never call this tool more than MAX_TOOL_RETRIES times for the same order.

    ARGS:
        order_id (str): Order identifier. Format: 'ORD-XXXX'.
                        The tool normalizes missing 'ORD-' prefix automatically.

    RETURNS (dict):
        On success:
            {
                "success": True,
                "source": str,               # "aftership" | "shopify_fallback"
                "tracking_number": str,
                "carrier": str,
                "status": str,               # pending | in_transit | out_for_delivery |
                                             #   delivered | failed | returned
                "current_location": str,
                "estimated_delivery": str,   # ISO 8601 or null
                "events": list[dict],        # Chronological tracking events
                                             # [{"timestamp": str, "status": str, "location": str}]
                "summary": str               # Human-readable status sentence for direct use in response
            }
        On failure:
            {
                "success": False,
                "error": str,
                "order_id": str,
                "sources_tried": list[str]
            }

    RESPONSE GUIDANCE:
    - status='delivered': Confirm delivery with date/location from events[0].
    - status='in_transit': Share estimated_delivery and current_location.
    - status='out_for_delivery': High urgency — arriving today.
    - status='failed': Apologize, initiate escalation or reshipment inquiry.
    - status='returned': Order returned to sender — explain next steps.
    """
    logger.info("Tool: get_tracking_info | order_id=%s", order_id)

    normalized_id = order_id.strip().upper()
    if not normalized_id.startswith("ORD-"):
        normalized_id = f"ORD-{normalized_id}"

    sources_tried: list[str] = []

    # ── Primary: AfterShip ────────────────────────────────────────────────
    try:
        tracking_db = _load_tracking()
        sources_tried.append("aftership")

        if normalized_id in tracking_db:
            data = tracking_db[normalized_id]
            status = data.get("status", "unknown")
            summary = _build_summary(status, data)

            return {
                "success": True,
                "source": "aftership",
                "tracking_number": data.get("tracking_number", "N/A"),
                "carrier": data.get("carrier", "Unknown"),
                "status": status,
                "current_location": data.get("current_location", "Unknown"),
                "estimated_delivery": data.get("estimated_delivery"),
                "events": data.get("events", []),
                "summary": summary,
                "order_id": normalized_id,
            }

        logger.warning("AfterShip: no tracking data for %s, trying Shopify fallback.", normalized_id)

    except FileNotFoundError:
        logger.warning("AfterShip mock data file not found, trying fallback.")
    except Exception as exc:
        logger.error("AfterShip lookup error: %s", exc)

    # ── Fallback: Shopify fulfillment data ────────────────────────────────
    try:
        orders = _load_orders()
        sources_tried.append("shopify_fallback")

        if normalized_id in orders:
            order = orders[normalized_id]
            fulfillment = order.get("fulfillment_status", "unknown")
            status_map = {
                "fulfilled": "in_transit",
                "in_transit": "in_transit",
                "delivered": "delivered",
            }
            mapped_status = status_map.get(fulfillment, "pending")

            return {
                "success": True,
                "source": "shopify_fallback",
                "tracking_number": "N/A (Shopify fallback)",
                "carrier": "Unknown",
                "status": mapped_status,
                "current_location": "Information not available",
                "estimated_delivery": None,
                "events": [],
                "summary": (
                    f"Your order is currently '{mapped_status}'. "
                    "Detailed tracking is temporarily unavailable. "
                    "Please check back in a few hours."
                ),
                "order_id": normalized_id,
            }

    except Exception as exc:
        logger.error("Shopify fallback failed: %s", exc)

    # ── Both sources exhausted ────────────────────────────────────────────
    return {
        "success": False,
        "error": f"Unable to retrieve tracking for '{normalized_id}' from any source.",
        "order_id": normalized_id,
        "sources_tried": sources_tried,
    }


def _build_summary(status: str, data: dict) -> str:
    """Generate a ready-to-use human-readable tracking summary."""
    carrier = data.get("carrier", "the carrier")
    location = data.get("current_location", "an unknown location")
    eta = data.get("estimated_delivery", "")
    eta_str = f" Estimated delivery: {eta[:10]}." if eta else ""

    messages = {
        "delivered": f"Your package was delivered by {carrier} to {location}.{eta_str}",
        "out_for_delivery": f"Great news! Your package is out for delivery with {carrier} and arriving today.",
        "in_transit": f"Your package is in transit with {carrier}, currently at {location}.{eta_str}",
        "pending": "Your order has been placed and is awaiting pickup by the carrier.",
        "failed": f"There was a delivery attempt by {carrier} at {location} that was unsuccessful.",
        "returned": f"Your package was returned to the sender by {carrier} from {location}.",
    }
    return messages.get(status, f"Current tracking status: {status}.")
