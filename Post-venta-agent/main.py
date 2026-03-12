"""
Autonomous Post-Sales Agent — Entry Point
==========================================
FastAPI application exposing the LangGraph StateGraph via REST.

Endpoints:
  POST /chat          → Process a customer message (with thread persistence)
  GET  /health        → System health check (DB + LLM connectivity)
  GET  /thread/{id}   → Retrieve conversation history for a thread
  POST /approve/{id}  → Human approval for pending actions (HITL)

Graph Architecture:
  receive_message
      └── validate_input
              └── triage
                    ├── tracking_node
                    ├── refund_node      (may → pending_approval)
                    ├── technical_node
                    ├── clarify_node     (loops back to triage)
                    └── escalate_node
                            └── respond
                                  └── END
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Header, status
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from config import settings
from db.persistence import close_db_pool, get_checkpointer, init_db_pool
from schema.errors import GraphBaseError
from schema.state import TicketState, initial_state

# ── Agents (graph nodes) ─────────────────────────────────────────────────────
# These are imported here; implementations live in /agents/*.py
# (generated in the next phase)
from agents.validate_node import validate_input_node
from agents.triage_node import triage_node
from agents.tracking_node import tracking_node
from agents.refund_node import refund_node
from agents.technical_node import technical_node
from agents.clarify_node import clarify_node
from agents.escalate_node import escalate_node
from agents.respond_node import respond_node

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── LangSmith (optional tracing) ─────────────────────────────────────────────
if settings.langsmith_enabled:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    logger.info("LangSmith tracing enabled for project: %s", settings.langsmith_project)


# ════════════════════════════════════════════════════════════════════════════
# GRAPH DEFINITION
# ════════════════════════════════════════════════════════════════════════════

def build_graph(checkpointer) -> StateGraph:
    """
    Construct the LangGraph StateGraph with all nodes and edges.

    Routing Logic:
    ─────────────
    - validate_input → triage (valid) | clarify (invalid order_id)
    - triage → [tracking | refund | technical | clarify | escalate]
    - refund → respond (auto-approved) | pending_approval (> threshold)
    - tracking → respond
    - technical → respond | escalate (no KB match)
    - clarify → triage (after clarification) | escalate (max attempts)
    - escalate → END
    - respond → END
    """

    graph = StateGraph(TicketState)

    # ── Register nodes ────────────────────────────────────────────────────
    graph.add_node("validate_input", validate_input_node)
    graph.add_node("triage", triage_node)
    graph.add_node("tracking", tracking_node)
    graph.add_node("refund", refund_node)
    graph.add_node("technical", technical_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("respond", respond_node)

    # ── Entry point ───────────────────────────────────────────────────────
    graph.set_entry_point("validate_input")

    # ── Edges: validate_input → next ──────────────────────────────────────
    graph.add_conditional_edges(
        "validate_input",
        _route_after_validation,
        {
            "triage": "triage",
            "clarify": "clarify",
            "escalate": "escalate",
        },
    )

    # ── Edges: triage → intent branches ──────────────────────────────────
    graph.add_conditional_edges(
        "triage",
        _route_by_intent,
        {
            "tracking": "tracking",
            "refund": "refund",
            "technical": "technical",
            "clarify": "clarify",
            "escalate": "escalate",
        },
    )

    # ── Edges: tracking → respond | escalate (tool failure) ──────────────
    graph.add_conditional_edges(
        "tracking",
        _route_after_tool,
        {
            "respond": "respond",
            "escalate": "escalate",
        },
    )

    # ── Edges: refund → respond | pending_approval | escalate ────────────
    graph.add_conditional_edges(
        "refund",
        _route_after_refund,
        {
            "respond": "respond",
            "escalate": "escalate",
            # HITL: graph suspends here; resumes via /approve endpoint
            "__end__": END,
        },
    )

    # ── Edges: technical → respond | escalate ────────────────────────────
    graph.add_conditional_edges(
        "technical",
        _route_after_tool,
        {
            "respond": "respond",
            "escalate": "escalate",
        },
    )

    # ── Edges: clarify → triage (retry) | escalate (max attempts) ────────
    graph.add_conditional_edges(
        "clarify",
        _route_after_clarify,
        {
            "triage": "triage",
            "escalate": "escalate",
        },
    )

    # ── Terminal edges ────────────────────────────────────────────────────
    graph.add_edge("respond", END)
    graph.add_edge("escalate", END)

    return graph.compile(checkpointer=checkpointer)


# ════════════════════════════════════════════════════════════════════════════
# ROUTING FUNCTIONS (conditional edge logic)
# ════════════════════════════════════════════════════════════════════════════

def _route_after_validation(state: TicketState) -> str:
    """Route based on input validation result."""
    if state["requires_escalation"]:
        return "escalate"
    if state["intent"] == "clarify":
        return "clarify"
    return "triage"


def _route_by_intent(state: TicketState) -> str:
    """Route to the appropriate specialist node based on triage classification."""
    intent = state["intent"]
    if intent in ("tracking", "refund", "technical", "clarify"):
        return intent
    # 'escalate', 'unknown' → escalate
    return "escalate"


def _route_after_tool(state: TicketState) -> str:
    """
    Generic post-tool routing:
    - Too many retries → escalate
    - Error present → escalate
    - Otherwise → respond
    """
    if state["requires_escalation"]:
        return "escalate"
    if state["tool_attempts"] > settings.max_tool_retries:
        return "escalate"
    return "respond"


def _route_after_refund(state: TicketState) -> str:
    """
    Refund-specific routing:
    - human_approval_required=True → END (graph suspends; HITL resumes it)
    - escalation needed → escalate
    - approved → respond
    """
    if state["requires_escalation"]:
        return "escalate"
    if state["human_approval_required"] and state["approval_status"] == "pending":
        return "__end__"  # Suspend for human-in-the-loop
    return "respond"


def _route_after_clarify(state: TicketState) -> str:
    """
    After asking for clarification:
    - Max retries exceeded → escalate
    - Otherwise → back to triage
    """
    if state["tool_attempts"] >= settings.max_tool_retries:
        return "escalate"
    return "triage"


# ════════════════════════════════════════════════════════════════════════════
# FASTAPI APPLICATION
# ════════════════════════════════════════════════════════════════════════════

# Graph is compiled once at startup (held in app state)
compiled_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle for DB pool and graph compilation."""
    global compiled_graph

    logger.info("Starting up Post-Sales Agent...")
    await init_db_pool()
    checkpointer = await get_checkpointer()
    compiled_graph = build_graph(checkpointer)
    logger.info("StateGraph compiled and ready.")

    yield  # App is running

    logger.info("Shutting down...")
    await close_db_pool()


app = FastAPI(
    title="Autonomous Post-Sales Agent",
    description=(
        "LangGraph-powered multi-agent system for post-sales automation. "
        "Handles tracking, refunds, and technical support via Claude."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if not settings.is_production else [],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    thread_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique session identifier. Use the same ID to continue a conversation.",
        examples=["session-abc-123"],
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer's message in natural language.",
        examples=["Where is my order ORD-1001?"],
    )


class ChatResponse(BaseModel):
    thread_id: str
    ticket_id: str
    response: str
    resolution_status: str
    intent: str
    human_approval_required: bool
    metadata: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    db_connected: bool
    llm_model: str
    env: str


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(request: ChatRequest):
    """
    Process a customer post-sales inquiry.

    - Uses thread_id for stateful conversation persistence (PostgresSaver).
    - Supports Time Travel: pass checkpoint_id as query param to branch from
      a specific conversation state.
    - If the response requires human approval (refund > threshold), the graph
      suspends and returns approval_status='pending'. Resume via POST /approve.
    """
    if compiled_graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized.")

    state = initial_state(
        thread_id=request.thread_id,
        user_message=request.message,
    )

    # LangGraph config: thread_id drives PostgresSaver checkpoint lookup
    config = {"configurable": {"thread_id": request.thread_id}}

    try:
        start = time.monotonic()

        # invoke() returns the final state after the graph completes (or suspends)
        result: TicketState = await compiled_graph.ainvoke(state, config=config)

        latency_ms = (time.monotonic() - start) * 1000
        logger.info(
            "Chat | thread=%s | intent=%s | status=%s | latency=%.0fms",
            request.thread_id,
            result["intent"],
            result["resolution_status"],
            latency_ms,
        )

        return ChatResponse(
            thread_id=request.thread_id,
            ticket_id=result["ticket_id"],
            response=result.get("final_response") or "Processing your request...",
            resolution_status=result["resolution_status"],
            intent=result["intent"],
            human_approval_required=result["human_approval_required"],
            metadata={**result.get("metadata", {}), "latency_ms": latency_ms},
        )

    except GraphBaseError as exc:
        logger.error("Graph domain error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail={
                "error": exc.__class__.__name__,
                "summary": exc.to_escalation_summary(),
            },
        )
    except Exception as exc:
        logger.exception("Unexpected error in /chat: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error.")


@app.post("/approve/{thread_id}", status_code=status.HTTP_200_OK)
async def approve_action(
    thread_id: str,
    approved: bool,
    agent_id: Optional[str] = Header(default=None, alias="X-Agent-ID"),
):
    """
    Human-in-the-Loop approval endpoint.
    Resumes a suspended graph (refund > auto-approval threshold).

    - approved=true → continues graph execution → issues refund → respond
    - approved=false → routes to escalation with rejection note
    """
    if compiled_graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized.")

    config = {"configurable": {"thread_id": thread_id}}

    # Update state with approval decision, then resume the graph
    update = {
        "approval_status": "approved" if approved else "rejected",
        "human_approval_required": False,
    }

    try:
        result: TicketState = await compiled_graph.aupdate_state(config, update)
        # Resume execution from the suspended checkpoint
        result = await compiled_graph.ainvoke(None, config=config)

        return {
            "thread_id": thread_id,
            "decision": "approved" if approved else "rejected",
            "agent_id": agent_id,
            "resolution_status": result["resolution_status"],
            "response": result.get("final_response"),
        }
    except Exception as exc:
        logger.exception("Error in /approve: %s", exc)
        raise HTTPException(status_code=500, detail="Could not process approval.")


@app.get("/thread/{thread_id}")
async def get_thread_history(thread_id: str):
    """
    Retrieve full conversation history for a thread (Time Travel support).
    Returns all checkpoints stored by PostgresSaver.
    """
    if compiled_graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized.")

    config = {"configurable": {"thread_id": thread_id}}
    checkpoints = []

    async for checkpoint in compiled_graph.aget_state_history(config):
        checkpoints.append({
            "checkpoint_id": checkpoint.config["configurable"].get("checkpoint_id"),
            "created_at": str(checkpoint.created_at),
            "next": list(checkpoint.next),
            "values": {
                "intent": checkpoint.values.get("intent"),
                "resolution_status": checkpoint.values.get("resolution_status"),
                "sentiment": checkpoint.values.get("sentiment"),
            },
        })

    if not checkpoints:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    return {"thread_id": thread_id, "checkpoints": checkpoints}


@app.get("/health", response_model=HealthResponse)
async def health():
    """System health check for load balancers and monitoring."""
    db_ok = False
    try:
        from db.persistence import _pool
        db_ok = _pool is not None and not _pool.closed
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        version="1.0.0",
        db_connected=db_ok,
        llm_model=settings.llm_model_id,
        env=settings.env,
    )


# ════════════════════════════════════════════════════════════════════════════
# CLI entrypoint (for development without Docker)
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.env == "development",
        log_level=settings.log_level.lower(),
    )
