"""DB tests for filtered vector search. Needs Postgres (docker compose up -d db).

Test jobs share a one-hot fake vector, so they rank above real jobs and the
embedding model is never loaded.
"""

import pytest

from app import db, search
from app.embed import DIM, to_pgvector
from app.parse import SearchFilters

VEC = to_pgvector([1.0] + [0.0] * (DIM - 1))

JOBS = [
    # source_id, title, location, is_remote, job_type, salary_min, salary_max
    ("ok",        "Backend Intern",   "Remote",            True,  "internship", 30000, 35000),
    ("onsite",    "Backend Intern",   "Pune, Maharashtra", False, "internship", 40000, 40000),
    ("nosalary",  "Backend Intern",   "Remote",            True,  "internship", None,  None),
    ("low",       "Backend Intern",   "Remote",            True,  "internship", 10000, 20000),
    ("fulltime",  "Backend Engineer", "Remote",            True,  "full_time",  80000, 90000),
    ("blr",       "Data Analyst",     "Bangalore, Karnataka", False, "full_time", 50000, 60000),
]


@pytest.fixture
def jobs():
    db.open_pool()
    db.apply_schema()
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM jobs WHERE source = 'test'")
        for sid, title, loc, remote, jt, smin, smax in JOBS:
            conn.execute(
                """INSERT INTO jobs (source, source_id, title, location, is_remote, job_type,
                                     salary_min, salary_max, url, content_hash, embedding)
                   VALUES ('test', %s, %s, %s, %s, %s, %s, %s, 'https://example.com', 'h', %s::vector)""",
                (sid, title, loc, remote, jt, smin, smax, VEC),
            )
        ids = dict(conn.execute(
            "SELECT source_id, id FROM jobs WHERE source = 'test'").fetchall())
    yield ids
    with db.pool.connection() as conn:
        conn.execute("DELETE FROM jobs WHERE source = 'test'")
    db.close_pool()


def found(results, ids):
    by_id = {v: k for k, v in ids.items()}
    return {by_id[r["id"]] for r in results if r["id"] in by_id}


def test_remote_internship_30k_plus(jobs):
    f = SearchFilters(semantic_query="backend", remote=True,
                      job_type="internship", min_salary=30000)
    results = search.search_with_vector(f, VEC)
    assert found(results, jobs) == {"ok"}
    for r in results:  # real jobs too: every row must satisfy the filters
        assert r["is_remote"] and r["job_type"] == "internship"
        assert r["salary_max"] >= 30000


def test_no_filters_returns_all_test_jobs(jobs):
    results = search.search_with_vector(SearchFilters(semantic_query="x"), VEC)
    assert found(results, jobs) == set(jobs)


def test_city_alias_matches(jobs):
    f = SearchFilters(semantic_query="x", location="Bengaluru")
    assert found(search.search_with_vector(f, VEC), jobs) == {"blr"}


def test_keyword_search_ors_terms(jobs):
    # "analyst" matches only the Data Analyst job; "zzzz" matches nothing (OR, not AND)
    results = search.keyword_search("analyst zzzz", 5000)  # real DB has many analysts
    assert jobs["blr"] in {r["id"] for r in results}
    assert all(r["score"] > 0 for r in results)
    assert search.keyword_search("the and of", 5) == []   # only stopwords


def test_unknown_table_rejected():
    with pytest.raises(ValueError):
        search.keyword_search("x", 5, table="users; DROP TABLE jobs")


def test_similar_excludes_self(jobs):
    results = search.similar(jobs["ok"])
    assert jobs["ok"] not in {r["id"] for r in results}
    assert len(results) <= search.SIMILAR_LIMIT


def test_similar_unknown_job(jobs):
    assert search.similar(-1) is None


def test_location_patterns():
    assert location_patterns_eq("Bengaluru", ["%bangalore%", "%bengaluru%"])
    assert search.location_patterns(None) is None
    assert search.location_patterns("  ") is None


def location_patterns_eq(loc, expected):
    return search.location_patterns(loc) == expected
