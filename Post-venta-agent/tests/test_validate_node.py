"""
Unit Tests — Validate Input Node
=================================
Tests input validation, order_id extraction, and critical keyword detection.
No LLM calls required.

Run: pytest tests/test_validate_node.py -v
"""

import json
import pytest
from unittest.mock import mock_open, patch

MOCK_ORDERS = {
    "ORD-1001": {"order_id": "ORD-1001", "status": "delivered", "total_price_usd": 89.99},
}

BASE_STATE = {
    "ticket_id": "test-ticket-001",
    "thread_id": "thread-001",
    "customer_id": None,
    "order_id": None,
    "messages": [],
    "current_input": "",
    "intent": "unknown",
    "sentiment": "neutral",
    "order_data": None,
    "tracking_data": None,
    "refund_result": None,
    "tool_attempts": 0,
    "last_tool_error": None,
    "human_approval_required": False,
    "approval_status": "not_required",
    "requires_escalation": False,
    "escalation_reason": None,
    "final_response": None,
    "resolution_status": "pending",
    "metadata": {
        "tokens_used": 0, "latency_ms": 0.0,
        "confidence_score": 0.0, "reasoning_step": "init",
        "model_id": "claude-sonnet-4-6", "timestamp_utc": 0.0,
    },
}


def make_state(message: str, **overrides) -> dict:
    return {**BASE_STATE, "current_input": message, **overrides}


class TestValidateInputNode:
    def _mock_db(self):
        return mock_open(read_data=json.dumps(MOCK_ORDERS))

    def test_extracts_order_id_standard_format(self):
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("Where is my order ORD-1001?"))
        assert result["order_id"] == "ORD-1001"

    def test_extracts_numeric_order_id(self):
        """'1001' should be normalized to 'ORD-1001'."""
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("My order number is 1001"))
        assert result["order_id"] == "ORD-1001"

    def test_no_order_id_passes_through(self):
        """Message without order ID should pass through to triage."""
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("I need help with my purchase"))
        assert result.get("order_id") is None
        assert result.get("intent") != "clarify"

    def test_invalid_order_id_routes_to_clarify(self):
        """Order ID not in DB should set intent=clarify."""
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("Where is order ORD-9999?"))
        assert result.get("intent") == "clarify"
        assert result.get("order_id") == "ORD-9999"

    def test_critical_keyword_escalates(self):
        """Legal threats should immediately set requires_escalation."""
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("I'm going to call my lawyer!"))
        assert result["requires_escalation"] is True
        assert result["sentiment"] == "urgent"

    def test_spanish_critical_keyword(self):
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("Voy a llamar a mi abogado"))
        assert result["requires_escalation"] is True

    def test_appends_human_message(self):
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("Test message"))
        from langchain_core.messages import HumanMessage
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], HumanMessage)

    def test_metadata_updated(self):
        from agents.validate_node import validate_input_node
        with patch("builtins.open", self._mock_db()):
            result = validate_input_node(make_state("Hello"))
        assert result["metadata"]["reasoning_step"].startswith("validate:")
        assert result["metadata"]["latency_ms"] > 0
