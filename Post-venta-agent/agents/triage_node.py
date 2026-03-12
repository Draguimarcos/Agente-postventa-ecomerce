"""
Triage Node — Few-Shot Intent Classification
=============================================
Uses Claude to classify the customer's intent with high precision.

Few-shot examples are embedded in the system prompt so Claude learns
the classification boundary without fine-tuning.

Returns: intent, sentiment, confidence_score → used by routing functions.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from config import settings
from schema.state import RunMetadata, TicketState

logger = logging.getLogger(__name__)

# ── LLM client (shared, stateless) ───────────────────────────────────────────
_llm = ChatAnthropic(
    model=settings.llm_model_id,
    api_key=settings.anthropic_api_key,
    timeout=settings.agent_timeout_seconds,
    max_tokens=256,  # Classification only — short output
)

# ── Few-shot system prompt ────────────────────────────────────────────────────
_TRIAGE_SYSTEM_PROMPT = """You are a post-sales support classifier. Analyze the customer message and return a JSON object.

INTENTS:
- tracking: Customer wants to know shipment status, location, delivery ETA
- refund: Customer wants a refund, return, or money back
- technical: Customer has a technical problem with a product they received
- clarify: Message is too ambiguous to classify, or critical info is missing
- escalate: Extreme dissatisfaction, legal threats, explicit request for human

SENTIMENT:
- positive: Polite, constructive
- neutral: Factual, no strong emotion
- negative: Frustrated, disappointed
- urgent: Angry, threatening, time-critical

FEW-SHOT EXAMPLES:

Input: "Hi, where is my package? Order ORD-1001"
Output: {"intent": "tracking", "sentiment": "neutral", "confidence": 0.98, "reasoning": "Customer asking about package location with order ID"}

Input: "I want my money back. The headphones broke after one day."
Output: {"intent": "refund", "sentiment": "negative", "confidence": 0.95, "reasoning": "Explicit refund request with product complaint"}

Input: "My webcam doesn't work on Zoom, I updated the drivers already"
Output: {"intent": "technical", "sentiment": "neutral", "confidence": 0.92, "reasoning": "Technical issue with product, already attempted troubleshooting"}

Input: "I'm going to call my lawyer if this isn't resolved today"
Output: {"intent": "escalate", "sentiment": "urgent", "confidence": 0.99, "reasoning": "Legal threat detected, immediate escalation required"}

Input: "hello I need help"
Output: {"intent": "clarify", "sentiment": "neutral", "confidence": 0.85, "reasoning": "Message too vague, need more information"}

Input: "El paquete no llegó todavía, ya pasaron 2 semanas"
Output: {"intent": "tracking", "sentiment": "negative", "confidence": 0.93, "reasoning": "Package not received, delayed delivery concern"}

Input: "Quiero devolver el producto, no me gustó"
Output: {"intent": "refund", "sentiment": "neutral", "confidence": 0.96, "reasoning": "Return/refund request in Spanish"}

RULES:
- ALWAYS return valid JSON only, no markdown, no extra text
- confidence must be between 0.0 and 1.0
- If confidence < 0.75, use intent "clarify"
- Support Spanish and English equally
"""


def triage_node(state: TicketState) -> dict:
    """
    Classify customer intent using Claude few-shot classification.

    State mutations returned:
    - intent: classified intent
    - sentiment: detected sentiment
    - metadata: updated with confidence_score, tokens_used, reasoning_step
    """
    start = time.monotonic()
    message = state["current_input"]

    logger.info("triage_node | ticket=%s | message_preview=%s", state["ticket_id"], message[:80])

    try:
        response = _llm.invoke([
            SystemMessage(content=_TRIAGE_SYSTEM_PROMPT),
            HumanMessage(content=f"Customer message: {message}"),
        ])

        raw_output = response.content.strip()
        tokens = response.usage_metadata.get("total_tokens", 0) if response.usage_metadata else 0

        # Parse JSON classification
        classification = json.loads(raw_output)

        intent: str = classification.get("intent", "clarify")
        sentiment: str = classification.get("sentiment", "neutral")
        confidence: float = float(classification.get("confidence", 0.0))
        reasoning: str = classification.get("reasoning", "")

        # Enforce confidence threshold
        if confidence < settings.triage_confidence_threshold:
            intent = "clarify"
            logger.info("Low confidence (%.2f) → routing to clarify", confidence)

        logger.info(
            "triage_node RESULT | intent=%s | sentiment=%s | confidence=%.2f | tokens=%d",
            intent, sentiment, confidence, tokens,
        )

        current_meta = RunMetadata(**state.get("metadata", {}))
        updated_meta = current_meta.update(
            reasoning_step=f"triage:{intent}:{reasoning[:80]}",
            confidence_score=confidence,
            tokens_used=current_meta.tokens_used + tokens,
            latency_ms=(time.monotonic() - start) * 1000,
        )

        return {
            "intent": intent,
            "sentiment": sentiment,
            "metadata": updated_meta.model_dump(),
        }

    except json.JSONDecodeError as exc:
        logger.error("Triage JSON parse error: %s | raw=%s", exc, raw_output[:200])
        return {
            "intent": "clarify",
            "sentiment": "neutral",
            "metadata": _meta_error(state, "triage:json_parse_error", start),
        }
    except Exception as exc:
        logger.exception("triage_node unexpected error: %s", exc)
        return {
            "intent": "escalate",
            "sentiment": "neutral",
            "requires_escalation": True,
            "escalation_reason": f"Triage classification failed: {exc}",
            "metadata": _meta_error(state, "triage:exception", start),
        }


def _meta_error(state: TicketState, step: str, start: float) -> dict:
    return RunMetadata(**state.get("metadata", {})).update(
        reasoning_step=step,
        latency_ms=(time.monotonic() - start) * 1000,
    ).model_dump()
