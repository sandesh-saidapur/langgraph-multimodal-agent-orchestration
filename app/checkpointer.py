"""
Phase 9: choose where paused threads are saved.

CHECKPOINT_BACKEND selects the saver:

  sqlite    (default) SqliteSaver on the file in CHECKPOINT_DB. One instance.
  postgres  PostgresSaver on a connection pool to DATABASE_URL. Several API
            instances can share paused threads.
  memory    MemorySaver. Lost on restart; for tests and evaluation.
"""

from __future__ import annotations

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def make_checkpointer(backend: str | None = None):
    backend = (backend or os.environ.get("CHECKPOINT_BACKEND", "sqlite")).lower()

    if backend == "sqlite":
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        path = os.environ.get("CHECKPOINT_DB", os.path.join(BASE_DIR, "checkpoints.db"))
        return SqliteSaver(sqlite3.connect(path, check_same_thread=False))

    if backend == "postgres":
        return make_postgres_checkpointer(os.environ["DATABASE_URL"])

    if backend == "memory":
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()

    raise ValueError(f"CHECKPOINT_BACKEND must be sqlite, postgres or memory, not {backend!r}")


def make_postgres_checkpointer(database_url: str, max_size: int = 10):
    """A PostgresSaver on a connection pool, with its tables created."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver
