"""
Pytest configuration and shared fixtures.
"""

import pytest


@pytest.fixture
def base_state():
    """Minimal valid TicketState for testing nodes."""
    return {
        "ticket_id": "test-ticket-001",
        "thread_id": "thread-001",
        "customer_id": None,
        "order_id": "ORD-1001",
        "messages": [],
        "current_input": "Where is my order?",
        "intent": "tracking",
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
            "tokens_used": 0,
            "latency_ms": 0.0,
            "confidence_score": 0.0,
            "reasoning_step": "init",
            "model_id": "claude-sonnet-4-6",
            "timestamp_utc": 0.0,
        },
    }


@pytest.fixture
def refund_state(base_state):
    return {
        **base_state,
        "intent": "refund",
        "current_input": "I want a refund for my damaged product",
        "order_id": "ORD-1001",
    }


@pytest.fixture
def escalation_state(base_state):
    return {
        **base_state,
        "requires_escalation": True,
        "escalation_reason": "Customer threatened legal action",
        "sentiment": "urgent",
        "tool_attempts": 3,
    }
