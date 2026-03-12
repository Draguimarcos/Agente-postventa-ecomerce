"""
Graph State Schema — Autonomous Post-Sales Agent
=================================================
Single source of truth for all state flowing through the LangGraph StateGraph.
Uses TypedDict for LangGraph compatibility + Pydantic models for validation.
"""

from __future__ import annotations

import time
from typing import Annotated, Literal, Optional
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator


# ──────────────────────────────────────────────
# Pydantic sub-models (validation + serialization)
# ──────────────────────────────────────────────

class RunMetadata(BaseModel):
    """Observability metadata captured per graph execution step."""
    tokens_used: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning_step: str = Field(default="init")
    model_id: str = Field(default="claude-sonnet-4-6")
    timestamp_utc: float = Field(default_factory=time.time)

    def update(self, **kwargs) -> "RunMetadata":
        """Return a new RunMetadata with updated fields (immutable pattern)."""
        return self.model_copy(update=kwargs)


class OrderData(BaseModel):
    """Normalized order data returned from Shopify mock."""
    order_id: str
    customer_email: str
    status: Literal["pending", "fulfilled", "delivered", "cancelled", "returned"]
    total_price_usd: float
    line_items: list[dict] = Field(default_factory=list)
    created_at: str = ""
    fulfillment_status: Optional[str] = None


class TrackingData(BaseModel):
    """Normalized tracking data returned from AfterShip mock."""
    tracking_number: str
    carrier: str
    status: Literal["pending", "in_transit", "out_for_delivery", "delivered", "failed", "returned"]
    current_location: str = ""
    estimated_delivery: Optional[str] = None
    events: list[dict] = Field(default_factory=list)


class RefundResult(BaseModel):
    """Result of a refund operation."""
    refund_id: str
    status: Literal["approved", "pending_approval", "rejected", "processing"]
    amount_usd: float
    estimated_processing_days: int = 3
    reason: str = ""


# ──────────────────────────────────────────────
# Core Graph State (TypedDict — LangGraph native)
# ──────────────────────────────────────────────

class TicketState(TypedDict):
    # ── Identification ──────────────────────────────────────────────
    ticket_id: str
    thread_id: str           # LangGraph persistence key
    customer_id: Optional[str]
    order_id: Optional[str]  # Extracted + validated from message

    # ── Conversation ────────────────────────────────────────────────
    # add_messages reducer: appends new messages instead of overwriting
    messages: Annotated[list[BaseMessage], add_messages]
    current_input: str       # Raw user message for current turn

    # ── Classification ──────────────────────────────────────────────
    intent: Literal["tracking", "refund", "technical", "escalate", "clarify", "unknown"]
    sentiment: Literal["positive", "neutral", "negative", "urgent"]

    # ── Enriched Context ────────────────────────────────────────────
    order_data: Optional[dict]    # Serialized OrderData
    tracking_data: Optional[dict] # Serialized TrackingData
    refund_result: Optional[dict] # Serialized RefundResult

    # ── Control Flow ────────────────────────────────────────────────
    tool_attempts: int           # Self-correction counter
    last_tool_error: Optional[str]
    human_approval_required: bool
    approval_status: Literal["not_required", "pending", "approved", "rejected"]
    requires_escalation: bool
    escalation_reason: Optional[str]

    # ── Resolution ──────────────────────────────────────────────────
    final_response: Optional[str]
    resolution_status: Literal[
        "pending",
        "resolved",
        "escalated",
        "awaiting_clarification",
        "awaiting_human_approval",
        "error",
    ]

    # ── Observability ────────────────────────────────────────────────
    metadata: dict  # Serialized RunMetadata


# ──────────────────────────────────────────────
# State factory — clean initial state
# ──────────────────────────────────────────────

def initial_state(thread_id: str, user_message: str) -> TicketState:
    """
    Factory for creating a clean initial TicketState.
    Always use this instead of building dicts manually.
    """
    import uuid
    return TicketState(
        ticket_id=str(uuid.uuid4()),
        thread_id=thread_id,
        customer_id=None,
        order_id=None,
        messages=[],
        current_input=user_message,
        intent="unknown",
        sentiment="neutral",
        order_data=None,
        tracking_data=None,
        refund_result=None,
        tool_attempts=0,
        last_tool_error=None,
        human_approval_required=False,
        approval_status="not_required",
        requires_escalation=False,
        escalation_reason=None,
        final_response=None,
        resolution_status="pending",
        metadata=RunMetadata().model_dump(),
    )
