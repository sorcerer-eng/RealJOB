"""Filters + vector ranking, in one SQL query each. Raw SQL via psycopg 3."""

from psycopg.rows import dict_row

from app import db
from app.embed import embed_query
from app.parse import SearchFilters

LIMIT = 20
SIMILAR_LIMIT = 10

# Users type the new name, Adzuna often lists the old one (or the reverse).
CITY_ALIASES = [
    {"bengaluru", "bangalore"},
    {"gurugram", "gurgaon"},
    {"mumbai", "bombay"},
    {"chennai", "madras"},
    {"kolkata", "calcutta"},
    {"puducherry", "pondicherry"},
    {"thiruvananthapuram", "trivandrum"},
    {"vadodara", "baroda"},
]


def location_patterns(location: str | None) -> list[str] | None:
    """'Bengaluru' -> ['%bangalore%', '%bengaluru%'] for ILIKE ANY(...)."""
    if not location or not location.strip():
        return None
    loc = location.strip().lower()
    names = {loc}
    for group in CITY_ALIASES:
        if loc in group:
            names |= group
    return [f"%{n}%" for n in sorted(names)]


JOB_COLUMNS = """j.id, j.title, j.company, j.location, j.is_remote, j.job_type,
       j.salary_min, j.salary_max, j.url, j.posted_at,
       left(j.description, 240) AS snippet"""

# Searches can run on the live table or on the frozen eval snapshot (evals/snapshot.py).
TABLES = {"jobs", "eval_jobs"}

# Every parameter is cast so Postgres knows its type even when it is NULL.
# Missing salary never matches a min-salary filter (NULL >= x is not true).
SEARCH_SQL = """
SELECT {cols},
       1 - (j.embedding <=> %(qvec)s::vector) AS score
FROM {table} j
WHERE j.is_active
  AND j.embedding IS NOT NULL
  AND (%(loc)s::text[]  IS NULL OR j.location ILIKE ANY(%(loc)s::text[]))
  AND (%(remote)s::bool IS NULL OR j.is_remote = %(remote)s::bool)
  AND (%(job_type)s::text IS NULL OR j.job_type = %(job_type)s::text)
  AND (%(min_sal)s::int IS NULL OR j.salary_max >= %(min_sal)s::int)
ORDER BY j.embedding <=> %(qvec)s::vector
LIMIT %(limit)s
"""

# Keyword baseline: Postgres full-text search on the tsv column (title weighted
# above description), ranked by ts_rank_cd. Query words are OR-ed, not AND-ed,
# so long queries still match something: a fair baseline, not a strawman.
KEYWORD_SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq
)
SELECT {cols},
       ts_rank_cd(j.tsv, q.tsq) AS score
FROM {table} j, q
WHERE j.is_active AND j.tsv @@ q.tsq
ORDER BY score DESC, j.id
LIMIT %(limit)s
"""


def _table(table: str) -> str:
    if table not in TABLES:
        raise ValueError(f"unknown table {table!r}")
    return table

SIMILAR_SQL = f"""
SELECT {JOB_COLUMNS},
       1 - (j.embedding <=> src.embedding) AS score
FROM jobs j, (SELECT embedding FROM jobs WHERE id = %(id)s) src
WHERE j.is_active
  AND j.embedding IS NOT NULL
  AND j.id <> %(id)s
ORDER BY j.embedding <=> src.embedding
LIMIT %(limit)s
"""


def _use_iterative_scan(conn) -> None:
    # HNSW returns ~ef_search nearest rows and *then* applies WHERE. With tight
    # filters that can leave 0 rows. pgvector >= 0.8 can keep scanning the index
    # until LIMIT rows pass the filters. SET LOCAL lasts for this transaction only.
    conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")


def search_with_vector(filters: SearchFilters, qvec: str, limit: int = LIMIT,
                       table: str = "jobs") -> list[dict]:
    params = {
        "qvec": qvec,
        "loc": location_patterns(filters.location),
        "remote": filters.remote,
        "job_type": filters.job_type,
        "min_sal": filters.min_salary,
        "limit": limit,
    }
    sql = SEARCH_SQL.format(cols=JOB_COLUMNS, table=_table(table))
    with db.pool.connection() as conn:
        _use_iterative_scan(conn)
        return conn.cursor(row_factory=dict_row).execute(sql, params).fetchall()


def search(filters: SearchFilters, limit: int = LIMIT, table: str = "jobs") -> list[dict]:
    """LLM filters + vector ranking."""
    return search_with_vector(filters, embed_query(filters.semantic_query), limit, table)


def vector_search(query: str, limit: int = LIMIT, table: str = "jobs") -> list[dict]:
    """Plain vector search on the raw query, no filters (eval baseline)."""
    return search(SearchFilters(semantic_query=query), limit, table)


def keyword_search(query: str, limit: int = LIMIT, table: str = "jobs") -> list[dict]:
    """Postgres full-text search, no embeddings (eval baseline)."""
    sql = KEYWORD_SQL.format(cols=JOB_COLUMNS, table=_table(table))
    with db.pool.connection() as conn:
        return conn.cursor(row_factory=dict_row).execute(
            sql, {"q": query, "limit": limit}).fetchall()


def similar(job_id: int, limit: int = SIMILAR_LIMIT) -> list[dict] | None:
    """Nearest jobs by embedding. None if the job is unknown or not embedded yet."""
    with db.pool.connection() as conn:
        row = conn.execute(
            "SELECT embedding IS NOT NULL FROM jobs WHERE id = %s", (job_id,)
        ).fetchone()
        if not row or not row[0]:
            return None
        _use_iterative_scan(conn)
        return conn.cursor(row_factory=dict_row).execute(
            SIMILAR_SQL, {"id": job_id, "limit": limit}
        ).fetchall()


def get_or_create_user(name: str) -> dict:
    with db.pool.connection() as conn:
        return conn.cursor(row_factory=dict_row).execute(
            """
            INSERT INTO users (name) VALUES (%s)
            ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
            RETURNING id, name, created_at
            """,
            (name,),
        ).fetchone()


def log_search(user_id, query: str, filters: SearchFilters,
               fallback: bool, latency_ms: int, n_results: int | None = None) -> None:
    from psycopg.types.json import Jsonb

    with db.pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO search_log (user_id, query, filters, parse_fallback,
                                    latency_ms, n_results)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (user_id, query, Jsonb(filters.model_dump()), fallback, latency_ms, n_results),
        )


def save_site_feedback(user_id, message: str) -> None:
    with db.pool.connection() as conn:
        conn.execute("INSERT INTO site_feedback (user_id, message) VALUES (%s, %s)",
                     (user_id, message))
