"""
Custom Exception Hierarchy — Post-Sales Agent
=============================================
All domain errors inherit from GraphBaseError so that any unhandled
exception can be caught at the graph boundary, converted to a structured
payload, and force-routed to the human_escalation node.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GraphBaseError(Exception):
    """
    Base for all graph-level errors.
    Carries enough context for the escalation node to build a
    meaningful summary for the human agent.
    """
    message: str
    node_name: str                     # Which node raised the error
    ticket_id: Optional[str] = None
    order_id: Optional[str] = None
    original_exception: Optional[Exception] = None
    timestamp_utc: float = field(default_factory=time.time)

    def __str__(self) -> str:
        return (
            f"[{self.__class__.__name__}] node={self.node_name} | "
            f"ticket={self.ticket_id} | order={self.order_id} | "
            f"msg={self.message}"
        )

    def to_escalation_summary(self) -> str:
        """Human-readable summary for the support agent."""
        original = str(self.original_exception) if self.original_exception else "N/A"
        return (
            f"**Technical Error Summary**\n"
            f"- Error type: `{self.__class__.__name__}`\n"
            f"- Failed node: `{self.node_name}`\n"
            f"- Ticket ID: `{self.ticket_id}`\n"
            f"- Order ID: `{self.order_id}`\n"
            f"- Message: {self.message}\n"
            f"- Root cause: {original}\n"
            f"- Timestamp (UTC): {self.timestamp_utc}"
        )


@dataclass
class ToolAPIError(GraphBaseError):
    """
    Raised when an external API call fails (Shopify, AfterShip).
    Triggers the self-correction loop (retry or alternate route).
    After MAX_TOOL_RETRIES, escalates to human.
    """
    status_code: Optional[int] = None
    api_name: str = "unknown"


@dataclass
class ValidationError(GraphBaseError):
    """
    Raised when input validation fails (e.g. invalid order_id format).
    Does NOT trigger retry — routes directly to clarification.
    """
    field_name: str = "unknown"
    received_value: str = ""


@dataclass
class ClassificationError(GraphBaseError):
    """
    Raised when the triage agent cannot classify with sufficient confidence.
    Routes to clarify node.
    """
    confidence: float = 0.0


@dataclass
class RefundGuardrailError(GraphBaseError):
    """
    Raised when a refund request exceeds the auto-approval threshold.
    Forces human_approval_required = True in state.
    """
    requested_amount: float = 0.0
    max_auto_amount: float = 150.0


@dataclass
class EscalationError(GraphBaseError):
    """
    Raised when the escalation mechanism itself fails.
    Critical: logged and surfaced directly to ops.
    """
    priority: str = "critical"
