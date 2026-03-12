"""
Escalation Tool — LangChain @tool definition
=============================================
Transfers the conversation to a human support agent.
Persists the full ticket context so the agent has complete information
without asking the customer to repeat themselves.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Literal

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


@tool
def escalate_to_human(
    reason: str,
    priority: Literal["low", "medium", "high", "critical"] = "medium",
    technical_summary: str = "",
) -> dict:
    """
    Transfer this conversation to a human support agent with full context.

    USE THIS TOOL WHEN:
    - The customer explicitly asks to speak to a human agent
    - Sentiment is 'urgent' and the automated resolution is not satisfactory
    - A tool has failed more than MAX_TOOL_RETRIES times (self-correction exhausted)
    - The refund amount exceeds the auto-approval threshold and has been rejected
    - The classification confidence is below the threshold (ambiguous intent)
    - The customer uses language indicating legal threats, fraud, or extreme dissatisfaction
    - Technical support has no matching knowledge base article

    DO NOT USE THIS TOOL WHEN:
    - The issue can be resolved automatically (always prefer automated resolution)
    - The customer has not explicitly requested it and the issue is still solvable
    - You have already called this tool in the current conversation turn

    PRIORITY GUIDELINES:
    - 'critical': Legal threats, suspected fraud, severe service failures
    - 'high':     Failed delivery, refund > threshold, 3+ failed tool attempts
    - 'medium':   Customer frustration, technical issue without KB solution
    - 'low':      General inquiry, customer preference for human contact

    ARGS:
        reason (str):              Clear, specific reason for escalation.
                                   Will be shown to the human agent verbatim.
                                   Examples: 'Customer reported damaged product,
                                   refund tool failed twice', 'Legal threat detected'.
        priority (str):            Urgency level: low | medium | high | critical.
                                   Default: 'medium'.
        technical_summary (str):   Optional. Technical details from failed tool
                                   calls, error messages, or system state for the
                                   agent's reference. Does NOT show to customer.

    RETURNS (dict):
        {
            "success": True,
            "escalation_id": str,      # Unique ticket reference
            "priority": str,
            "estimated_wait_minutes": int,
            "queue": str,              # e.g. "tier-2-support"
            "message_for_customer": str  # Ready to send to the customer
        }
    """
    logger.warning(
        "ESCALATION TRIGGERED | priority=%s | reason=%s", priority, reason
    )

    escalation_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
    wait_times = {"low": 45, "medium": 20, "high": 10, "critical": 3}
    queues = {
        "low": "general-support",
        "medium": "tier-1-support",
        "high": "tier-2-support",
        "critical": "supervisor-queue",
    }

    # In production: POST to Zendesk/Freshdesk/internal webhook
    # Also: INSERT INTO approval_queue with full context
    logger.info(
        "Escalation created | id=%s | queue=%s | technical_summary=%s",
        escalation_id,
        queues[priority],
        technical_summary[:200] if technical_summary else "N/A",
    )

    est_wait = wait_times[priority]
    return {
        "success": True,
        "escalation_id": escalation_id,
        "priority": priority,
        "estimated_wait_minutes": est_wait,
        "queue": queues[priority],
        "reason": reason,
        "message_for_customer": (
            f"I've connected you with our support team (reference: {escalation_id}). "
            f"A specialist will be with you in approximately {est_wait} minutes. "
            "They'll have full context of our conversation so you won't need to repeat anything."
        ),
    }
