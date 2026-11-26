"""Connection pool and SQL queries. Raw SQL via psycopg 3, no ORM."""

import logging
import os
import time
from pathlib import Path

from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://realjob:realjob@localhost:5432/realjob"
)
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.sql"

pool: ConnectionPool | None = None


def open_pool(retries: int = 10, delay: float = 2.0) -> ConnectionPool:
    """Open the pool, waiting for Postgres to accept connections."""
    global pool
    pool = ConnectionPool(
        DATABASE_URL,
        min_size=1,
        max_size=10,
        open=False,
        # Cloud Postgres (Neon) drops idle connections and suspends idle compute.
        # Test each connection before handing it out; replace it if it is dead.
        check=ConnectionPool.check_connection,
        max_idle=120,
        kwargs={"keepalives": 1, "keepalives_idle": 30},
    )
    for attempt in range(1, retries + 1):
        try:
            pool.open(wait=True, timeout=5)
            return pool
        except Exception as exc:  # DB not ready yet
            log.warning("DB not ready (attempt %d/%d): %s", attempt, retries, exc)
            time.sleep(delay)
    raise RuntimeError("Could not connect to Postgres")


def close_pool() -> None:
    if pool is not None:
        pool.close()


def apply_schema() -> None:
    """Run schema.sql. Idempotent, so it is safe on every start-up."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with pool.connection() as conn:
        conn.execute(sql)


def health_stats() -> dict:
    # Short timeout so /health fails fast (503) instead of hanging when the DB is down.
    with pool.connection(timeout=3) as conn:
        row = conn.execute(
            """
            SELECT count(*) FILTER (WHERE is_active)                          AS active_jobs,
                   count(*) FILTER (WHERE is_active AND embedding IS NULL)    AS missing_embeddings,
                   max(updated_at)                                            AS last_ingest
            FROM jobs
            """
        ).fetchone()
    return {"active_jobs": row[0], "missing_embeddings": row[1], "last_ingest": row[2]}
