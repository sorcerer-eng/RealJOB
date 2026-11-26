"""Parser tests.

Offline tests use a fake LLM to check validation, retries, fallback and cache.
The 15 live cases call the real LLM and are skipped when LLM_API_KEY is not set.
"""

import json
import os

import pytest

from app import parse
from app.parse import SearchFilters, parse_query
from app.search import location_patterns


@pytest.fixture(autouse=True)
def clear_cache():
    parse._cache.clear()
    yield
    parse._cache.clear()


def fake_llm(*replies):
    """An LLM that returns the given replies in order and counts calls."""
    calls = []

    def llm(query):
        calls.append(query)
        r = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(r, Exception):
            raise r
        return r
    llm.calls = calls
    return llm


GOOD = json.dumps({"semantic_query": "machine learning", "location": None,
                   "remote": True, "job_type": "internship", "min_salary": 20000})


# ---------- offline ----------

def test_valid_output_is_parsed():
    f, fallback = parse_query("remote ML internship 20k+", llm=fake_llm(GOOD))
    assert not fallback
    assert f == SearchFilters(semantic_query="machine learning", remote=True,
                              job_type="internship", min_salary=20000)


def test_invalid_json_retries_then_succeeds():
    llm = fake_llm("not json", GOOD)
    f, fallback = parse_query("remote ML internship 20k+", llm=llm)
    assert not fallback and len(llm.calls) == 2


def test_schema_violation_retries():
    bad = json.dumps({"semantic_query": "ml", "job_type": "part_time"})
    llm = fake_llm(bad, GOOD)
    _, fallback = parse_query("q", llm=llm)
    assert not fallback and len(llm.calls) == 2


def test_three_failures_fall_back_to_vector_only():
    llm = fake_llm("nope")
    f, fallback = parse_query("remote ML internship 20k+", llm=llm)
    assert fallback and len(llm.calls) == 3
    assert f == SearchFilters(semantic_query="remote ML internship 20k+")


def test_non_retryable_error_falls_back_at_once():
    llm = fake_llm(parse.NonRetryable("401 bad key"))
    _, fallback = parse_query("q", llm=llm)
    assert fallback and len(llm.calls) == 1


def test_no_api_key_falls_back(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    f, fallback = parse_query("python developer")
    assert fallback and f.semantic_query == "python developer"


def test_cache_skips_second_llm_call():
    llm = fake_llm(GOOD)
    parse_query("Remote ML internship 20k+", llm=llm)
    parse_query("  remote   ml internship 20k+ ", llm=llm)
    assert len(llm.calls) == 1


def test_negative_salary_rejected():
    llm = fake_llm(json.dumps({"semantic_query": "x", "min_salary": -5}))
    _, fallback = parse_query("q", llm=llm)
    assert fallback


@pytest.mark.parametrize("query,expected", [
    ("devops engineer 18 LPA", 150000),
    ("SRE Gurugram 25 lpa", 208333),
    ("SQL developer at least 6 LPA", 50000),
    ("analyst 10 lakh per annum", 83333),
    ("analyst 12 lakhs a year", 100000),
    ("remote data engineer 1 lakh per month", 100000),
    ("data engineer 1.5 lakh a month", 150000),
    ("remote ML internship 20k+", 20000),
    ("frontend intern 15k stipend", 15000),
    ("python developer", None),
    ("work from home data entry 20000 per month", None),  # plain number: LLM decides
])
def test_extract_salary(query, expected):
    assert parse.extract_salary(query) == expected


def test_rule_salary_overrides_llm_arithmetic():
    wrong = json.dumps({"semantic_query": "devops", "min_salary": 15000})
    f, _ = parse_query("devops engineer 18 LPA", llm=fake_llm(wrong))
    assert f.min_salary == 150000


# ---------- live: 15 real queries ----------

def same_city(a, b):
    if a is None or b is None:
        return a is None and b is None
    return bool(set(location_patterns(a)) & set(location_patterns(b)))


# (query, location, remote, job_type, min_salary) -- INR per month
LIVE_CASES = [
    ("remote ML internship 20k+",                      None,        True,  "internship", 20000),
    ("remote backend internships paying 30k+",         None,        True,  "internship", 30000),
    ("python developer",                               None,        None,  None,         None),
    ("data analyst jobs in Bengaluru",                 "Bengaluru", None,  None,         None),
    ("full time frontend developer in Pune",           "Pune",      None,  "full_time",  None),
    ("contract devops role, work from home",           None,        True,  "contract",   None),
    ("something with AI in Bangalore",                 "Bangalore", None,  None,         None),
    ("software engineer 12 LPA mumbai",                "Mumbai",    None,  None,         100000),
    ("summer internship in data science at Hyderabad", "Hyderabad", None,  "internship", None),
    ("remote data engineer 1 lakh per month",          None,        True,  None,         100000),
    ("entry level java developer delhi",               "Delhi",     None,  None,         None),
    ("ML intern paying at least 15000 a month in Chennai", "Chennai", None, "internship", 15000),
    ("work from office backend jobs in Gurgaon",       "Gurgaon",   False, None,         None),
    ("full stack developer, full-time, 50k+ per month", None,       None,  "full_time",  50000),
    ("remote internships",                             None,        True,  "internship", None),
]


@pytest.mark.skipif(not os.environ.get("LLM_API_KEY"), reason="LLM_API_KEY not set")
@pytest.mark.parametrize("query,location,remote,job_type,min_salary", LIVE_CASES)
def test_live_parser(query, location, remote, job_type, min_salary):
    f, fallback = parse_query(query)
    assert not fallback, "LLM call failed (check key / model name in .env)"
    assert f.semantic_query.strip()
    assert same_city(f.location, location), f
    assert f.remote == remote, f
    assert f.job_type == job_type, f
    assert f.min_salary == min_salary, f
