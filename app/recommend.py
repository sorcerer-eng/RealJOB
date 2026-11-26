"""'For you' feed from a user's saves and dismisses.

user vector = mean(saved) - 0.5 * mean(dismissed)
then the nearest active jobs to that vector, excluding jobs the user already acted on.

Cold start (no saves yet): the newest jobs among the 50 best matches for the
user's last search. No searches either: the newest jobs overall.
"""

import numpy as np
from psycopg.rows import dict_row

from app import db
from app.embed import to_pgvector
from app.parse import SearchFilters
from app.search import JOB_COLUMNS, _use_iterative_scan, search

LIMIT = 20
DISMISS_WEIGHT = 0.5
COLD_START_POOL = 50

NOT_ACTED = "j.id NOT IN (SELECT job_id FROM feedback WHERE user_id = %(uid)s)"

FEEDBACK_SQL = """
INSERT INTO feedback (user_id, job_id, action) VALUES (%s, %s, %s)
ON CONFLICT (user_id, job_id) DO UPDATE
SET action = EXCLUDED.action, created_at = now()
"""

# pgvector's avg() aggregates vectors in SQL; one round trip for both means.
MEANS_SQL = """
SELECT avg(j.embedding) FILTER (WHERE f.action = 'save')    AS saved,
       avg(j.embedding) FILTER (WHERE f.action = 'dismiss') AS dismissed,
       count(*)         FILTER (WHERE f.action = 'save')    AS n_saved,
       count(*)         FILTER (WHERE f.action = 'dismiss') AS n_dismissed
FROM feedback f JOIN jobs j ON j.id = f.job_id
WHERE f.user_id = %s AND j.embedding IS NOT NULL
"""

PERSONAL_SQL = f"""
SELECT {JOB_COLUMNS},
       1 - (j.embedding <=> %(uvec)s::vector) AS score
FROM jobs j
WHERE j.is_active AND j.embedding IS NOT NULL AND {NOT_ACTED}
ORDER BY j.embedding <=> %(uvec)s::vector
LIMIT %(limit)s
"""

NEWEST_SQL = f"""
SELECT {JOB_COLUMNS}, NULL::float AS score
FROM jobs j
WHERE j.is_active AND {NOT_ACTED}
ORDER BY j.posted_at DESC NULLS LAST, j.id DESC
LIMIT %(limit)s
"""


def record_feedback(user_id: int, job_id: int, action: str) -> None:
    with db.pool.connection() as conn:
        conn.execute(FEEDBACK_SQL, (user_id, job_id, action))


def _parse_vec(v):
    """pgvector returns text like '[0.1,0.2]' when no adapter is registered."""
    if v is None:
        return None
    if isinstance(v, str):
        return np.array([float(x) for x in v.strip("[]").split(",")], dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


def user_vector(user_id: int) -> tuple[np.ndarray | None, int, int]:
    with db.pool.connection() as conn:
        saved, dismissed, n_saved, n_dismissed = conn.execute(
            MEANS_SQL, (user_id,)).fetchone()
    saved, dismissed = _parse_vec(saved), _parse_vec(dismissed)
    if saved is None:
        return None, n_saved, n_dismissed
    vec = saved if dismissed is None else saved - DISMISS_WEIGHT * dismissed
    if not np.any(vec):
        return None, n_saved, n_dismissed
    return vec, n_saved, n_dismissed


def last_filters(user_id: int) -> SearchFilters | None:
    with db.pool.connection() as conn:
        row = conn.execute(
            "SELECT filters FROM search_log WHERE user_id = %s AND filters IS NOT NULL "
            "ORDER BY created_at DESC LIMIT 1", (user_id,)).fetchone()
    if not row:
        return None
    try:
        return SearchFilters.model_validate(row[0])
    except Exception:
        return None


def acted_ids(user_id: int) -> set[int]:
    with db.pool.connection() as conn:
        return {r[0] for r in conn.execute(
            "SELECT job_id FROM feedback WHERE user_id = %s", (user_id,)).fetchall()}


def recommend(user_id: int, limit: int = LIMIT) -> dict:
    vec, n_saved, n_dismissed = user_vector(user_id)
    counts = {"saved": n_saved, "dismissed": n_dismissed}

    if vec is not None:
        with db.pool.connection() as conn:
            _use_iterative_scan(conn)
            rows = conn.cursor(row_factory=dict_row).execute(
                PERSONAL_SQL, {"uvec": to_pgvector(vec), "uid": user_id, "limit": limit}
            ).fetchall()
        return {"mode": "personalized", **counts, "results": rows}

    filters = last_filters(user_id)
    if filters is not None:
        skip = acted_ids(user_id)
        pool = [r for r in search(filters, limit=COLD_START_POOL) if r["id"] not in skip]
        pool.sort(key=lambda r: r["posted_at"].timestamp() if r["posted_at"] else 0,
                  reverse=True)
        return {"mode": "cold_start_last_search", **counts,
                "based_on": filters.model_dump(), "results": pool[:limit]}

    with db.pool.connection() as conn:
        rows = conn.cursor(row_factory=dict_row).execute(
            NEWEST_SQL, {"uid": user_id, "limit": limit}).fetchall()
    return {"mode": "cold_start_newest", **counts, "results": rows}
