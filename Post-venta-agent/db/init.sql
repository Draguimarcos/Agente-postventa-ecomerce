-- ============================================================
-- Post-Sales Agent — PostgreSQL Initialization
-- Runs automatically on first Docker Compose startup.
-- LangGraph checkpoint tables are created by PostgresSaver.setup()
-- ============================================================

-- Ticket audit log (separate from LangGraph checkpoints)
CREATE TABLE IF NOT EXISTS ticket_audit (
    id              SERIAL PRIMARY KEY,
    ticket_id       UUID NOT NULL,
    thread_id       TEXT NOT NULL,
    order_id        TEXT,
    intent          TEXT,
    resolution      TEXT,
    escalated       BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    resolved_at     TIMESTAMPTZ,
    metadata        JSONB
);

CREATE INDEX IF NOT EXISTS idx_ticket_thread ON ticket_audit (thread_id);
CREATE INDEX IF NOT EXISTS idx_ticket_order ON ticket_audit (order_id);
CREATE INDEX IF NOT EXISTS idx_ticket_created ON ticket_audit (created_at DESC);

-- Human approval queue
CREATE TABLE IF NOT EXISTS approval_queue (
    id              SERIAL PRIMARY KEY,
    ticket_id       UUID NOT NULL,
    thread_id       TEXT NOT NULL,
    action_type     TEXT NOT NULL,    -- e.g. 'refund', 'cancellation'
    action_payload  JSONB NOT NULL,
    status          TEXT DEFAULT 'pending',  -- pending | approved | rejected
    agent_id        TEXT,
    decision_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_queue (status, created_at DESC);
