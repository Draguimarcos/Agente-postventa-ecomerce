# Autonomous Post-Sales Agent Orchestrator

> Enterprise-grade multi-agent system for automating post-sales customer support. Built with LangGraph, Claude 3.7 Sonnet, FastAPI, and PostgreSQL.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Prerequisites](#prerequisites)
5. [Installation](#installation)
6. [Configuration](#configuration)
7. [Running the System](#running-the-system)
8. [API Reference](#api-reference)
9. [Testing](#testing)
10. [Human-in-the-Loop (HITL)](#human-in-the-loop-hitl)
11. [Time Travel & Debugging](#time-travel--debugging)
12. [Extending the System](#extending-the-system)

---

## Overview

This system automates **80% of post-sales customer inquiries** — tracking, refunds, and technical support — using a multi-agent LangGraph pipeline backed by Claude as the reasoning engine.

### Key capabilities

| Capability | Detail |
|---|---|
| **Intent Classification** | Few-shot classification with Claude (tracking / refund / technical / escalate) |
| **Stateful Conversations** | PostgreSQL-backed persistence via LangGraph `PostgresSaver` |
| **Self-Correction** | Tools retry on failure and fall back to alternate data sources |
| **Human-in-the-Loop** | Refunds above $150 suspend the graph and wait for human approval |
| **Time Travel** | Replay or branch any conversation from any checkpoint |
| **Bilingual** | Full Spanish and English support |
| **Observability** | Per-step metadata: `tokens_used`, `latency_ms`, `confidence_score`, `reasoning_step` |

---

## Architecture

### Graph Decision Map

```
┌─────────────────────────────────────────────────────────┐
│                  POST /chat (FastAPI)                    │
└──────────────────────────┬──────────────────────────────┘
                           │
                    [validate_input]
                    • Regex order_id extraction
                    • DB existence check
                    • Critical keyword detection
                           │
              ┌────────────┴───────────┐
              │                        │
         [triage]              [clarify] ◄──────────┐
         Few-shot                Ask for             │
         classification          missing info        │
              │                        │             │
    ┌─────────┼──────────┐            └─────────────┘
    │         │          │
[tracking] [refund] [technical]
    │         │          │
    │    ┌────┴────┐      │
    │    │  HITL   │      │
    │    │ suspend │      │
    │    └────┬────┘      │
    │         │ /approve  │
    │         ▼           │
    └────► [respond] ◄────┘
               │
             [END]
               │
          [escalate] → [END]
```

### State Machine

Every node reads from and writes to a `TicketState` (TypedDict). The state persists across turns via `PostgresSaver`. Key fields:

```
ticket_id        → Unique per conversation
thread_id        → Session key for PostgresSaver (Time Travel index)
intent           → tracking | refund | technical | clarify | escalate | unknown
sentiment        → positive | neutral | negative | urgent
tool_attempts    → Self-correction counter (max: MAX_TOOL_RETRIES)
human_approval_required → HITL gate for high-value refunds
approval_status  → not_required | pending | approved | rejected
resolution_status → pending | resolved | escalated | awaiting_*
metadata         → tokens_used, latency_ms, confidence_score, reasoning_step
```

### Self-Correction Loop

```
Tool call fails
      │
tool_attempts += 1
      │
      ├─ attempts <= MAX_TOOL_RETRIES → retry / alternate route
      │
      └─ attempts > MAX_TOOL_RETRIES → force escalate_node
```

---

## Project Structure

```
agentes-autonomos-postventa/
│
├── agents/                     # LangGraph node definitions
│   ├── validate_node.py        # Input sanitization, regex, DB check
│   ├── triage_node.py          # Few-shot intent classification (Claude)
│   ├── tracking_node.py        # Shipment status with AfterShip fallback
│   ├── refund_node.py          # Refund processing + HITL guardrail
│   ├── technical_node.py       # KB search + step-by-step troubleshooting
│   ├── clarify_node.py         # Targeted clarification (ES/EN)
│   ├── escalate_node.py        # Human ticket creation + priority routing
│   └── respond_node.py         # Response polishing (final step)
│
├── tools/                      # LangChain @tool definitions (function calling)
│   ├── shopify_client.py       # get_order_info(), issue_refund()
│   ├── aftership_client.py     # get_tracking_info() + Shopify fallback
│   ├── escalation_tool.py      # escalate_to_human()
│   └── knowledge_base.py       # search_knowledge_base()
│
├── schema/
│   ├── state.py                # TicketState (TypedDict) + RunMetadata (Pydantic)
│   └── errors.py               # GraphBaseError hierarchy → force escalation
│
├── db/
│   ├── persistence.py          # PostgresSaver setup + connection pool
│   └── init.sql                # ticket_audit + approval_queue tables
│
├── mock_data/
│   ├── orders.json             # Mock Shopify orders (ORD-1001, 1002, 1003)
│   ├── tracking.json           # Mock AfterShip tracking data
│   └── knowledge_base.json     # Mock support articles (5 categories)
│
├── tests/
│   ├── conftest.py             # Shared fixtures
│   ├── test_tools.py           # 18 unit tests for all tools (no LLM/DB)
│   └── test_validate_node.py   # 8 unit tests for input validation
│
├── main.py                     # FastAPI app + StateGraph definition
├── config.py                   # Settings via pydantic-settings (.env)
├── docker-compose.yml          # postgres:15-alpine + app service
├── Dockerfile                  # Python 3.11-slim, non-root user
├── requirements.txt
└── .env.example
```

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11+ | 3.12 confirmed working |
| Docker / Podman | Any recent | Podman 4.9+ works |
| docker-compose | 1.29+ | |
| Anthropic API Key | — | [console.anthropic.com](https://console.anthropic.com) |
| PostgreSQL | 15 | Provided via Docker — no manual install needed |

---

## Installation

### Step 1 — Clone / navigate to the project

```bash
cd "agentes-autonomos-postventa"
```

### Step 2 — Create the environment file

```bash
cp .env.example .env
```

Open `.env` and set your Anthropic API key:

```env
ANTHROPIC_API_KEY=sk-ant-your-real-key-here
```

All other defaults work for local development as-is.

### Step 3 — Create a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows
```

### Step 4 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Configuration

All settings are loaded from `.env` via `config.py` (pydantic-settings). No hardcoded values anywhere in the codebase.

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | **required** | Your Claude API key |
| `DATABASE_URL` | `postgresql://postventa:postventa_secret@localhost:5432/postventa_db` | PostgreSQL connection string |
| `MAX_AUTO_REFUND_USD` | `150.0` | Refunds above this require human approval |
| `MAX_TOOL_RETRIES` | `2` | Self-correction retry attempts before escalation |
| `TRIAGE_CONFIDENCE_THRESHOLD` | `0.75` | Below this, routes to clarify node |
| `AGENT_TIMEOUT_SECONDS` | `30` | LLM call timeout |
| `LANGSMITH_TRACING` | `false` | Set to `true` + add `LANGSMITH_API_KEY` to enable tracing |
| `ENV` | `development` | `development` or `production` |

---

## Running the System

### Option A — Local development (recommended for first run)

**1. Start PostgreSQL only**

```bash
docker-compose up postgres -d
```

Wait for the health check to pass:
```bash
docker-compose ps       # Status should show "healthy"
```

**2. Start the FastAPI application**

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Expected output:
```
INFO | Starting up Post-Sales Agent...
INFO | PostgreSQL pool ready.
INFO | LangGraph PostgresSaver initialized with Time Travel support.
INFO | StateGraph compiled and ready.
INFO | Uvicorn running on http://0.0.0.0:8000
```

**3. Open the interactive API docs**

Navigate to: **http://localhost:8000/docs**

---

### Option B — Full Docker (PostgreSQL + app together)

```bash
docker-compose up --build
```

Both services start together. The app waits for PostgreSQL's healthcheck before booting.

---

### Option C — Quick smoke test (curl)

```bash
# Tracking inquiry
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "test-001", "message": "Where is my order ORD-1001?"}'

# Refund request
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "test-002", "message": "I want a refund for order ORD-1001, the product arrived damaged"}'

# Technical support
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "test-003", "message": "My headphones won'\''t connect via bluetooth"}'

# Health check
curl http://localhost:8000/health
```

---

## API Reference

### `POST /chat`

Process a customer message. Uses `thread_id` to persist and continue conversations.

**Request body:**
```json
{
  "thread_id": "session-abc-123",
  "message": "Where is my order ORD-1001?"
}
```

**Response:**
```json
{
  "thread_id": "session-abc-123",
  "ticket_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
  "response": "Your package was delivered by FedEx to Buenos Aires on Feb 25. Is there anything else I can help you with?",
  "resolution_status": "resolved",
  "intent": "tracking",
  "human_approval_required": false,
  "metadata": {
    "tokens_used": 312,
    "latency_ms": 1840.5,
    "confidence_score": 0.98,
    "reasoning_step": "respond:complete"
  }
}
```

**Possible `resolution_status` values:**

| Status | Meaning |
|---|---|
| `resolved` | Issue handled automatically |
| `escalated` | Transferred to human agent |
| `awaiting_clarification` | Bot asked a follow-up question |
| `awaiting_human_approval` | Refund pending manager approval |

---

### `POST /approve/{thread_id}`

Resume a suspended conversation after human review of a high-value refund.

```bash
# Approve
curl -X POST "http://localhost:8000/approve/session-abc-123?approved=true" \
  -H "X-Agent-ID: agent-007"

# Reject
curl -X POST "http://localhost:8000/approve/session-abc-123?approved=false" \
  -H "X-Agent-ID: agent-007"
```

---

### `GET /thread/{thread_id}`

Retrieve full conversation checkpoint history (Time Travel).

```bash
curl http://localhost:8000/thread/session-abc-123
```

**Response:**
```json
{
  "thread_id": "session-abc-123",
  "checkpoints": [
    {
      "checkpoint_id": "1ef8a...",
      "created_at": "2026-03-12 10:30:00+00:00",
      "next": [],
      "values": {
        "intent": "tracking",
        "resolution_status": "resolved",
        "sentiment": "neutral"
      }
    }
  ]
}
```

---

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "db_connected": true,
  "llm_model": "claude-sonnet-4-6",
  "env": "development"
}
```

---

## Testing

### Run all tests

```bash
pytest tests/ -v
```

### Run with coverage report

```bash
pytest tests/ -v --cov=. --cov-report=term-missing
```

### Run a specific test file

```bash
pytest tests/test_tools.py -v          # Tool layer only
pytest tests/test_validate_node.py -v  # Input validation only
```

### What the tests cover

| Test file | What it tests | LLM calls | DB calls |
|---|---|---|---|
| `test_tools.py` | All 4 tools (18 cases) | No | No |
| `test_validate_node.py` | Regex, routing, critical keywords (8 cases) | No | No |

All tests use `mock_open` to read fixture data — **no external dependencies needed to run tests.**

---

## Human-in-the-Loop (HITL)

Refunds above `MAX_AUTO_REFUND_USD` (default: $150) trigger a human approval flow:

```
1. Customer requests refund for $299 order
        │
2. refund_node detects amount > threshold
        │
3. Graph suspends (returns to caller with resolution_status="awaiting_human_approval")
        │
4. Human agent reviews at POST /approve/{thread_id}
        │
        ├── approved=true  → Graph resumes → processes refund → responds to customer
        └── approved=false → Graph routes to escalate_node
```

**To adjust the threshold:**

```env
# .env
MAX_AUTO_REFUND_USD=500.0
```

---

## Time Travel & Debugging

LangGraph's `PostgresSaver` stores every checkpoint. You can:

**Replay a conversation from any point:**

```python
# In Python — resume from a specific checkpoint
config = {
    "configurable": {
        "thread_id": "session-abc-123",
        "checkpoint_id": "1ef8a..."   # From GET /thread/{id}
    }
}
result = await graph.ainvoke(new_input, config=config)
```

**Inspect state at any checkpoint via the API:**

```bash
curl http://localhost:8000/thread/session-abc-123
```

**Enable LangSmith for full trace visualization:**

```env
# .env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=ls__your_key_here
LANGSMITH_PROJECT=postventa-agent
```

Then visit [smith.langchain.com](https://smith.langchain.com) to see step-by-step traces, token usage, and latency per node.

---

## Extending the System

### Adding a new intent

1. Add the new intent literal to `schema/state.py` → `TicketState.intent`
2. Create `agents/new_intent_node.py` following the same pattern (returns partial state dict)
3. Register the node in `main.py` → `build_graph()`:
   ```python
   graph.add_node("new_intent", new_intent_node)
   ```
4. Add the routing branch to `_route_by_intent()`:
   ```python
   "new_intent": "new_intent",
   ```
5. Add the edge:
   ```python
   graph.add_edge("new_intent", "respond")
   ```

### Replacing mock APIs with real ones

Each tool in `/tools/` has a clearly marked section:

```python
# Mock: reads from mock_data/orders.json
# Production: replace _load_orders() with:
#   async with httpx.AsyncClient() as client:
#       response = await client.get(f"{settings.shopify_base_url}/orders/{order_id}.json",
#                                   headers={"X-Shopify-Access-Token": settings.shopify_token})
```

No other files need to change — the graph and nodes are decoupled from the data source.

### Adding a new tool for Claude to use

1. Create the function in `/tools/` with the `@tool` decorator
2. Write a detailed docstring with **USE THIS TOOL WHEN** and **DO NOT USE THIS TOOL WHEN** sections
3. Import and add it to the `_TOOLS` list in the relevant node
4. Bind it to the LLM: `_llm.bind_tools(_TOOLS)`

---

## Mock Data Reference

The system ships with 3 test orders ready to use:

| Order ID | Status | Price | Tracking status |
|---|---|---|---|
| `ORD-1001` | delivered | $89.99 | delivered (FedEx) |
| `ORD-1002` | fulfilled | $45.00 | in_transit (DHL) |
| `ORD-1003` | delivered | $299.00 | delivered (Andreani) — triggers HITL refund |

> ORD-1003 is ideal for testing the Human-in-the-Loop flow since $299 exceeds the $150 auto-approval threshold.

---

## Troubleshooting

**`DATABASE_URL` connection refused**
→ Ensure PostgreSQL is running: `docker-compose up postgres -d` and check `docker-compose ps`

**`ANTHROPIC_API_KEY` invalid**
→ Verify the key starts with `sk-ant-` and is set in `.env` (not `.env.example`)

**`ModuleNotFoundError`**
→ Activate the virtual environment: `source .venv/bin/activate`

**Graph returns `intent: unknown`**
→ The triage node confidence was below `TRIAGE_CONFIDENCE_THRESHOLD`. The message was too ambiguous — the clarify node will ask for more details.

**Refund stuck in `awaiting_human_approval`**
→ Call `POST /approve/{thread_id}?approved=true` to resume the graph.
