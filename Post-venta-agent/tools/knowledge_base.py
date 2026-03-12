"""
Knowledge Base Search Tool — LangChain @tool definition
========================================================
Searches the internal product/support knowledge base for articles
relevant to a technical support query.

Mock: keyword matching against /mock_data/knowledge_base.json
Production replacement: vector similarity search (pgvector or Pinecone).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_KB_PATH = Path(__file__).parent.parent / "mock_data" / "knowledge_base.json"


def _load_kb() -> list[dict]:
    with open(_KB_PATH, "r") as f:
        return json.load(f)


def _score_article(article: dict, query: str) -> float:
    """
    Simple keyword relevance scoring.
    In production: replace with cosine similarity on embeddings.
    """
    query_lower = query.lower()
    query_words = set(query_lower.split())
    score = 0.0

    for keyword in article.get("keywords", []):
        if keyword in query_lower:
            score += 1.0
        elif any(kw_part in query_lower for kw_part in keyword.split()):
            score += 0.5

    # Title match bonus
    title_words = set(article.get("title", "").lower().split())
    overlap = query_words & title_words
    score += len(overlap) * 0.75

    return score


@tool
def search_knowledge_base(query: str, category: str = "") -> dict:
    """
    Search the internal knowledge base for solutions to technical product issues.

    USE THIS TOOL WHEN:
    - The customer reports a technical problem with a product they purchased
    - The intent is classified as 'technical'
    - Keywords like: 'not working', 'broken', 'how to', 'connect', 'setup',
      'charge', 'battery', 'sound', 'camera', 'driver', 'reset' are present

    DO NOT USE THIS TOOL WHEN:
    - The issue is about order status, tracking, or refunds
    - The customer is asking about pricing or availability (not a support issue)
    - You already retrieved relevant KB articles in this conversation turn

    ARGS:
        query (str):    The customer's problem description in natural language.
                        Be as specific as possible.
                        Examples: 'bluetooth headphones not pairing with phone',
                                  'webcam not detected on Windows 11'.
        category (str): Optional filter to narrow results.
                        Valid values: 'connectivity', 'charging', 'audio',
                        'webcam', 'returns'. Leave empty to search all categories.

    RETURNS (dict):
        On match found (confidence >= 0.5):
            {
                "success": True,
                "confidence": float,         # 0.0 - 1.0
                "article_id": str,
                "title": str,
                "category": str,
                "solution": str,             # Step-by-step solution — use this in your response
                "alternatives": list[dict]   # Up to 2 secondary matches
            }
        On no match:
            {
                "success": False,
                "confidence": 0.0,
                "message": "No relevant article found. Escalation recommended.",
                "query": str
            }

    RESPONSE GUIDANCE:
    - If confidence >= 0.8: Present the solution directly and confidently.
    - If 0.5 <= confidence < 0.8: Present solution but offer to escalate if it doesn't help.
    - If confidence < 0.5 or success=False: Escalate to human agent immediately.
    """
    logger.info("Tool: search_knowledge_base | query=%s | category=%s", query, category)

    try:
        articles = _load_kb()

        # Optional category filter
        if category:
            articles = [a for a in articles if a.get("category") == category.lower()]

        # Score all articles
        scored = [(a, _score_article(a, query)) for a in articles]
        scored.sort(key=lambda x: x[1], reverse=True)

        if not scored or scored[0][1] < 0.5:
            return {
                "success": False,
                "confidence": 0.0,
                "message": "No relevant knowledge base article found. Escalation recommended.",
                "query": query,
            }

        best_article, best_score = scored[0]
        # Normalize to 0-1 range (max possible score ~ 5.0)
        confidence = min(best_score / 5.0, 1.0)

        alternatives = [
            {"id": a["id"], "title": a["title"], "confidence": round(min(s / 5.0, 1.0), 2)}
            for a, s in scored[1:3]
            if s >= 0.5
        ]

        return {
            "success": True,
            "confidence": round(confidence, 2),
            "article_id": best_article["id"],
            "title": best_article["title"],
            "category": best_article["category"],
            "solution": best_article["solution"],
            "alternatives": alternatives,
        }

    except FileNotFoundError:
        logger.error("Knowledge base file not found at %s", _KB_PATH)
        return {
            "success": False,
            "confidence": 0.0,
            "message": "Knowledge base unavailable. Escalating.",
            "query": query,
        }
    except Exception as exc:
        logger.exception("search_knowledge_base error: %s", exc)
        return {
            "success": False,
            "confidence": 0.0,
            "message": f"KB search error: {exc}",
            "query": query,
        }
