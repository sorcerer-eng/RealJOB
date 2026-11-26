"""DB tests for upsert / re-embed / deactivate. Needs Postgres (docker compose up -d db).

Uses fake vectors, so the embedding model is not loaded.
"""

import pytest

from app import db, ingest
from app.embed import DIM, to_pgvector


def make_row(source_id: str, description: str = "Build APIs") -> dict:
    return ingest.normalise({
        "id": source_id,
        "title": "Backend Developer",
        "company": {"display_name": "TestCo"},
        "location": {"display_name": "Pune"},
        "description": description,
        "redirect_url": f"https://example.com/{source_id}",
        "created": "2026-11-20T10:00:00Z",
    })


@pytest.fixture
def pool():
    db.open_pool()
    db.apply_schema()
    ids = ("test-1", "test-2")
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM jobs WHERE source = 'adzuna' AND source_id = ANY(%s)", (list(ids),))
    yield db.pool
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM jobs WHERE source = 'adzuna' AND source_id = ANY(%s)", (list(ids),))
    db.close_pool()


def fetch(pool, source_id):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT id, embedding IS NOT NULL, is_active FROM jobs "
            "WHERE source = 'adzuna' AND source_id = %s", (source_id,),
        ).fetchall()


def set_fake_embedding(pool, job_id):
    with pool.connection() as conn:
        conn.execute("UPDATE jobs SET embedding = %s::vector WHERE id = %s",
                     (to_pgvector([0.1] * DIM), job_id))


def test_second_upsert_adds_no_duplicates(pool):
    assert ingest.upsert([make_row("test-1")]) == (1, 0)
    assert ingest.upsert([make_row("test-1")]) == (0, 1)
    assert len(fetch(pool, "test-1")) == 1


def test_unchanged_job_keeps_embedding(pool):
    ingest.upsert([make_row("test-1")])
    job_id = fetch(pool, "test-1")[0][0]
    set_fake_embedding(pool, job_id)
    ingest.upsert([make_row("test-1")])
    assert fetch(pool, "test-1")[0][1] is True


def test_changed_job_is_queued_for_re_embedding(pool):
    ingest.upsert([make_row("test-1")])
    job_id = fetch(pool, "test-1")[0][0]
    set_fake_embedding(pool, job_id)
    ingest.upsert([make_row("test-1", description="Now with Kafka")])
    assert fetch(pool, "test-1")[0][1] is False


def test_stale_jobs_are_deactivated(pool):
    ingest.upsert([make_row("test-1"), make_row("test-2")])
    with pool.connection() as conn:
        conn.execute("UPDATE jobs SET updated_at = now() - interval '15 days' "
                     "WHERE source_id = 'test-1'")
    ingest.deactivate_stale(14)
    assert fetch(pool, "test-1")[0][2] is False
    assert fetch(pool, "test-2")[0][2] is True
