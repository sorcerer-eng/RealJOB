"""API tests for Phase 5 endpoints. Needs Postgres; no LLM or model calls."""

import pytest
from fastapi.testclient import TestClient

from app import db, main


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        main._hits.clear()
        yield c
    main._hits.clear()


def test_index_serves_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "RealJOB" in r.text


def test_site_feedback_saved(client):
    r = client.post("/site-feedback", json={"user": None, "message": "pytest feedback"})
    assert r.status_code == 200
    with db.pool.connection() as conn:
        n = conn.execute("SELECT count(*) FROM site_feedback WHERE message = 'pytest feedback'").fetchone()[0]
        conn.execute("DELETE FROM site_feedback WHERE message = 'pytest feedback'")
    assert n >= 1


def test_rate_limit(client):
    for _ in range(5):
        assert client.post("/site-feedback", json={"message": "pytest rl"}).status_code == 200
    assert client.post("/site-feedback", json={"message": "pytest rl"}).status_code == 429
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM site_feedback WHERE message = 'pytest rl'")


def test_blank_user_rejected(client):
    assert client.post("/feedback", json={"user": "   ", "job_id": 1, "action": "save"}).status_code == 422
    assert client.get("/recommend/%20%20").status_code == 422


def test_bad_action_rejected(client):
    assert client.post("/feedback", json={"user": "x", "job_id": 1, "action": "like"}).status_code == 422
