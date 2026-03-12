"""
Unit Tests — Tool Layer
=======================
Tests each tool in isolation using mock data.
No external API calls, no LLM calls, no database.

Run: pytest tests/test_tools.py -v
"""

import pytest
from unittest.mock import patch, mock_open
import json
from pathlib import Path


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

MOCK_ORDERS = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_email": "alice@example.com",
        "status": "delivered",
        "total_price_usd": 89.99,
        "fulfillment_status": "fulfilled",
        "created_at": "2026-02-20T10:00:00Z",
        "line_items": [{"name": "Headphones", "quantity": 1, "price": 89.99}],
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_email": "carol@example.com",
        "status": "delivered",
        "total_price_usd": 299.00,
        "fulfillment_status": "fulfilled",
        "created_at": "2026-02-10T09:00:00Z",
        "line_items": [{"name": "4K Webcam", "quantity": 1, "price": 299.00}],
    },
    "ORD-2000": {
        "order_id": "ORD-2000",
        "customer_email": "pending@example.com",
        "status": "pending",
        "total_price_usd": 50.00,
        "fulfillment_status": None,
        "created_at": "2026-03-11T09:00:00Z",
        "line_items": [],
    },
}

MOCK_TRACKING = {
    "ORD-1001": {
        "tracking_number": "TRK-ALPHA-001",
        "carrier": "FedEx",
        "status": "delivered",
        "current_location": "Buenos Aires",
        "estimated_delivery": "2026-02-25T18:00:00Z",
        "events": [{"timestamp": "2026-02-25T18:00:00Z", "status": "delivered", "location": "Buenos Aires"}],
    }
}

MOCK_KB = [
    {
        "id": "KB-001",
        "category": "connectivity",
        "title": "Device won't connect to Bluetooth",
        "keywords": ["bluetooth", "connect", "pair", "wireless"],
        "solution": "1. Hold power button 5s. 2. Clear paired devices. 3. Restart.",
    }
]


# ──────────────────────────────────────────────
# Shopify Client Tests
# ──────────────────────────────────────────────

class TestGetOrderInfo:
    def _mock_open_orders(self):
        return mock_open(read_data=json.dumps(MOCK_ORDERS))

    def test_get_existing_order(self):
        from tools.shopify_client import get_order_info
        with patch("builtins.open", self._mock_open_orders()):
            result = get_order_info.invoke({"order_id": "ORD-1001"})
        assert result["success"] is True
        assert result["order_id"] == "ORD-1001"
        assert result["status"] == "delivered"
        assert result["total_price_usd"] == 89.99

    def test_order_id_normalization(self):
        """Tool should normalize '1001' to 'ORD-1001'."""
        from tools.shopify_client import get_order_info
        with patch("builtins.open", self._mock_open_orders()):
            result = get_order_info.invoke({"order_id": "1001"})
        assert result["success"] is True
        assert result["order_id"] == "ORD-1001"

    def test_order_id_case_insensitive(self):
        from tools.shopify_client import get_order_info
        with patch("builtins.open", self._mock_open_orders()):
            result = get_order_info.invoke({"order_id": "ord-1001"})
        assert result["success"] is True

    def test_nonexistent_order(self):
        from tools.shopify_client import get_order_info
        with patch("builtins.open", self._mock_open_orders()):
            result = get_order_info.invoke({"order_id": "ORD-9999"})
        assert result["success"] is False
        assert "not found" in result["error"]


class TestIssueRefund:
    def _mock_open_orders(self):
        return mock_open(read_data=json.dumps(MOCK_ORDERS))

    def test_auto_approved_refund(self):
        """Refund under threshold for delivered order should be auto-approved."""
        from tools.shopify_client import issue_refund
        with patch("builtins.open", self._mock_open_orders()):
            result = issue_refund.invoke({
                "order_id": "ORD-1001",
                "reason": "Product damaged",
                "amount_usd": 89.99,
            })
        assert result["success"] is True
        assert result["status"] == "approved"
        assert result["amount_usd"] == 89.99
        assert "REF-" in result["refund_id"]

    def test_refund_pending_approval_over_threshold(self):
        """Refund over $150 threshold should return pending_approval."""
        from tools.shopify_client import issue_refund
        with patch("builtins.open", self._mock_open_orders()):
            result = issue_refund.invoke({
                "order_id": "ORD-1003",
                "reason": "Wrong item",
                "amount_usd": 299.00,
            })
        assert result["success"] is False
        assert result["status"] == "pending_approval"
        assert result["amount_usd"] == 299.00

    def test_refund_ineligible_status(self):
        """Pending order should not be eligible for refund."""
        from tools.shopify_client import issue_refund
        with patch("builtins.open", self._mock_open_orders()):
            result = issue_refund.invoke({
                "order_id": "ORD-2000",
                "reason": "Changed mind",
            })
        assert result["success"] is False
        assert "not eligible" in result["error"]

    def test_refund_nonexistent_order(self):
        from tools.shopify_client import issue_refund
        with patch("builtins.open", self._mock_open_orders()):
            result = issue_refund.invoke({
                "order_id": "ORD-9999",
                "reason": "Test",
            })
        assert result["success"] is False
        assert "not found" in result["error"]


# ──────────────────────────────────────────────
# AfterShip Client Tests
# ──────────────────────────────────────────────

class TestGetTrackingInfo:
    def test_tracking_found_in_aftership(self):
        from tools.aftership_client import get_tracking_info
        mock_files = {
            "tracking": json.dumps(MOCK_TRACKING),
            "orders": json.dumps(MOCK_ORDERS),
        }

        def side_effect(path, *args, **kwargs):
            path_str = str(path)
            if "tracking" in path_str:
                return mock_open(read_data=mock_files["tracking"])()
            return mock_open(read_data=mock_files["orders"])()

        with patch("builtins.open", side_effect=side_effect):
            result = get_tracking_info.invoke({"order_id": "ORD-1001"})

        assert result["success"] is True
        assert result["source"] == "aftership"
        assert result["status"] == "delivered"
        assert result["carrier"] == "FedEx"
        assert "summary" in result

    def test_fallback_to_shopify(self):
        """When AfterShip has no data, should fall back to Shopify."""
        from tools.aftership_client import get_tracking_info

        empty_tracking = json.dumps({})

        def side_effect(path, *args, **kwargs):
            path_str = str(path)
            if "tracking" in path_str:
                return mock_open(read_data=empty_tracking)()
            return mock_open(read_data=json.dumps(MOCK_ORDERS))()

        with patch("builtins.open", side_effect=side_effect):
            result = get_tracking_info.invoke({"order_id": "ORD-1001"})

        assert result["success"] is True
        assert result["source"] == "shopify_fallback"

    def test_order_not_found_anywhere(self):
        from tools.aftership_client import get_tracking_info
        empty = json.dumps({})

        with patch("builtins.open", mock_open(read_data=empty)):
            result = get_tracking_info.invoke({"order_id": "ORD-9999"})

        assert result["success"] is False
        assert "sources_tried" in result

    def test_order_id_normalization(self):
        from tools.aftership_client import get_tracking_info

        def side_effect(path, *args, **kwargs):
            path_str = str(path)
            if "tracking" in path_str:
                return mock_open(read_data=json.dumps(MOCK_TRACKING))()
            return mock_open(read_data=json.dumps(MOCK_ORDERS))()

        with patch("builtins.open", side_effect=side_effect):
            result = get_tracking_info.invoke({"order_id": "1001"})

        assert result["success"] is True


# ──────────────────────────────────────────────
# Knowledge Base Tests
# ──────────────────────────────────────────────

class TestSearchKnowledgeBase:
    def _mock_kb(self):
        return mock_open(read_data=json.dumps(MOCK_KB))

    def test_exact_keyword_match(self):
        from tools.knowledge_base import search_knowledge_base
        with patch("builtins.open", self._mock_kb()):
            result = search_knowledge_base.invoke({
                "query": "bluetooth not connecting",
                "category": "",
            })
        assert result["success"] is True
        assert result["article_id"] == "KB-001"
        assert result["confidence"] > 0.5

    def test_no_match_returns_failure(self):
        from tools.knowledge_base import search_knowledge_base
        with patch("builtins.open", self._mock_kb()):
            result = search_knowledge_base.invoke({
                "query": "completely unrelated query about cooking",
                "category": "",
            })
        assert result["success"] is False
        assert result["confidence"] == 0.0

    def test_category_filter(self):
        from tools.knowledge_base import search_knowledge_base
        with patch("builtins.open", self._mock_kb()):
            # Filter by non-matching category
            result = search_knowledge_base.invoke({
                "query": "bluetooth",
                "category": "charging",  # Wrong category for bluetooth
            })
        assert result["success"] is False


# ──────────────────────────────────────────────
# Escalation Tool Tests
# ──────────────────────────────────────────────

class TestEscalateToHuman:
    def test_escalation_returns_ticket(self):
        from tools.escalation_tool import escalate_to_human
        result = escalate_to_human.invoke({
            "reason": "Customer requested human agent",
            "priority": "medium",
            "technical_summary": "Test summary",
        })
        assert result["success"] is True
        assert "ESC-" in result["escalation_id"]
        assert result["priority"] == "medium"
        assert result["estimated_wait_minutes"] > 0
        assert "message_for_customer" in result

    def test_critical_priority_fastest_wait(self):
        from tools.escalation_tool import escalate_to_human
        result = escalate_to_human.invoke({
            "reason": "Legal threat",
            "priority": "critical",
        })
        assert result["estimated_wait_minutes"] <= 5

    def test_low_priority_longest_wait(self):
        from tools.escalation_tool import escalate_to_human
        result = escalate_to_human.invoke({
            "reason": "Customer prefers human",
            "priority": "low",
        })
        assert result["estimated_wait_minutes"] >= 30

    @pytest.mark.parametrize("priority", ["low", "medium", "high", "critical"])
    def test_all_priorities_valid(self, priority):
        from tools.escalation_tool import escalate_to_human
        result = escalate_to_human.invoke({
            "reason": "Test",
            "priority": priority,
        })
        assert result["success"] is True
        assert result["priority"] == priority
