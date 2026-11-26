"""DB tests for the recommender. Needs Postgres.

Two clusters of fake jobs: A near axis 0, B near axis 1. Real (dense, normalised)
embeddings are far from both axes, so the test jobs rank first.
"""

import pytest

from app import db, recommend, search
from app.embed import DIM, to_pgvector

USER = "pytest-recommend-user"


def vec(axis: int, wobble: float) -> str:
    v = [0.0] * DIM
    v[axis] = 1.0
    v[2] = wobble
    return to_pgvector(v)


JOBS = {f"a{i}": vec(0, i / 10) for i in range(5)} | {f"b{i}": vec(1, i / 10) for i in range(5)}


@pytest.fixture
def env():
    db.open_pool()
    db.apply_schema()
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM feedback WHERE user_id IN (SELECT id FROM users WHERE name = %s)", (USER,))
        conn.execute("DELETE FROM search_log WHERE user_id IN (SELECT id FROM users WHERE name = %s)", (USER,))
        conn.execute("DELETE FROM users WHERE name = %s", (USER,))
        conn.execute("DELETE FROM jobs WHERE source = 'test'")
        for sid, v in JOBS.items():
            conn.execute(
                "INSERT INTO jobs (source, source_id, title, url, content_hash, embedding, posted_at) "
                "VALUES ('test', %s, %s, 'https://example.com', 'h', %s::vector, now())",
                (sid, f"Job {sid}", v))
        ids = dict(conn.execute("SELECT source_id, id FROM jobs WHERE source = 'test'").fetchall())
    uid = search.get_or_create_user(USER)["id"]
    yield uid, ids
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM feedback WHERE user_id = %s", (uid,))
        conn.execute("DELETE FROM search_log WHERE user_id = %s", (uid,))
        conn.execute("DELETE FROM users WHERE id = %s", (uid,))
        conn.execute("DELETE FROM jobs WHERE source = 'test'")
    db.close_pool()


def top_test_ids(result, ids, n=3):
    names = {v: k for k, v in ids.items()}
    return [names[r["id"]] for r in result["results"] if r["id"] in names][:n]


def test_new_user_gets_newest_jobs(env):
    uid, _ = env
    out = recommend.recommend(uid)
    assert out["mode"] == "cold_start_newest"
    assert 0 < len(out["results"]) <= recommend.LIMIT


def test_saving_three_jobs_changes_the_feed(env):
    uid, ids = env
    before = [r["id"] for r in recommend.recommend(uid)["results"]]
    for sid in ("a0", "a1", "a2"):
        recommend.record_feedback(uid, ids[sid], "save")
    out = recommend.recommend(uid)
    after = [r["id"] for r in out["results"]]
    assert out["mode"] == "personalized" and out["saved"] == 3
    assert after != before
    assert set(top_test_ids(out, ids, 2)) == {"a3", "a4"}   # rest of cluster A first
    assert not {ids["a0"], ids["a1"], ids["a2"]} & set(after)  # acted-on jobs excluded


def test_dismiss_pushes_cluster_down(env):
    uid, ids = env
    recommend.record_feedback(uid, ids["a0"], "save")
    recommend.record_feedback(uid, ids["b0"], "save")
    recommend.record_feedback(uid, ids["b1"], "dismiss")
    out = recommend.recommend(uid)
    assert top_test_ids(out, ids, 1)[0].startswith("a")
    assert ids["b1"] not in {r["id"] for r in out["results"]}


def test_feedback_upsert_changes_mind(env):
    uid, ids = env
    recommend.record_feedback(uid, ids["a0"], "save")
    recommend.record_feedback(uid, ids["a0"], "dismiss")
    _, n_saved, n_dismissed = recommend.user_vector(uid)
    assert (n_saved, n_dismissed) == (0, 1)


def test_only_dismisses_is_still_cold_start(env):
    uid, ids = env
    recommend.record_feedback(uid, ids["b0"], "dismiss")
    out = recommend.recommend(uid)
    assert out["mode"] == "cold_start_newest"
    assert ids["b0"] not in {r["id"] for r in out["results"]}
