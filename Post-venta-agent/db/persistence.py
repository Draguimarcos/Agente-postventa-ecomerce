"""
Database Persistence Layer
==========================
Configures LangGraph's PostgresSaver for:
- Conversation thread persistence (survives restarts)
- Time Travel: ability to replay/branch from any checkpoint
- Async-compatible connection pool via psycopg
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import AsyncConnectionPool

from config import settings

logger = logging.getLogger(__name__)


# Module-level pool singleton (initialized on app startup)
_pool: AsyncConnectionPool | None = None
_checkpointer: PostgresSaver | None = None


async def init_db_pool() -> AsyncConnectionPool:
    """
    Initialize the async connection pool.
    Called once during FastAPI lifespan startup.
    """
    global _pool
    if _pool is not None:
        return _pool

    logger.info("Initializing PostgreSQL connection pool...")
    _pool = AsyncConnectionPool(
        conninfo=settings.DATABASE_URL,
        min_size=2,
        max_size=10,
        open=False,  # We open manually below
    )
    await _pool.open()
    logger.info("PostgreSQL pool ready.")
    return _pool


async def get_checkpointer() -> PostgresSaver:
    """
    Returns a configured PostgresSaver bound to the connection pool.
    PostgresSaver enables:
      - Checkpoint storage per (thread_id, checkpoint_id)
      - Time Travel via config={"configurable": {"thread_id": ..., "checkpoint_id": ...}}
    """
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    pool = await init_db_pool()

    # PostgresSaver uses the pool to store checkpoints in pg tables
    # Tables are auto-created on first use via .setup()
    _checkpointer = PostgresSaver(pool)
    await _checkpointer.setup()
    logger.info("LangGraph PostgresSaver initialized with Time Travel support.")
    return _checkpointer


async def close_db_pool() -> None:
    """Called during FastAPI lifespan shutdown."""
    global _pool, _checkpointer
    if _pool:
        logger.info("Closing PostgreSQL connection pool...")
        await _pool.close()
        _pool = None
        _checkpointer = None
