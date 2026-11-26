"""Unit tests for Adzuna normalisation. No DB or network needed."""

from app.ingest import (
    annual_to_monthly, clean_text, content_hash, detect_job_type,
    detect_remote, normalise,
)
from app.embed import job_text, to_pgvector

RAW = {
    "id": "4567",
    "title": "<strong>Python</strong> Backend Intern",
    "company": {"display_name": "Acme &amp; Co"},
    "location": {"display_name": "Bengaluru, Karnataka"},
    "description": "Work from home.  Build   APIs with FastAPI.",
    "redirect_url": "https://www.adzuna.in/details/4567",
    "created": "2026-11-20T10:00:00Z",
    "salary_min": 240000,
    "salary_max": 360000,
    "salary_is_predicted": "0",
    "contract_time": "full_time",
}


def test_clean_text_strips_html_and_whitespace():
    assert clean_text("<strong>Data</strong>   Scientist &amp; ML") == "Data Scientist & ML"
    assert clean_text(None) == ""


def test_salary_annual_to_monthly():
    assert annual_to_monthly(360000, "0") == 30000
    assert annual_to_monthly(None, "0") is None


def test_predicted_salary_is_unknown():
    assert annual_to_monthly(600000, "1") is None


def test_detect_remote():
    assert detect_remote("Backend Dev", "This is a remote role", "")
    assert detect_remote("Backend Dev (WFH)", "", "")
    assert not detect_remote("Backend Dev", "Office in Pune", "Pune")
    assert not detect_remote("Backend Dev", "remotely related", "")  # word boundary


def test_detect_job_type():
    assert detect_job_type("ML Intern", None, "full_time") == "internship"
    assert detect_job_type("SDE", "contract", None) == "contract"
    assert detect_job_type("SDE", "permanent", None) == "full_time"
    assert detect_job_type("SDE", None, None) is None


def test_content_hash_changes_only_with_content():
    a = content_hash("SDE", "Acme", "desc")
    assert a == content_hash("SDE", "Acme", "desc")
    assert a != content_hash("SDE", "Acme", "desc v2")


def test_normalise_full_row():
    row = normalise(RAW)
    assert row["source"] == "adzuna"
    assert row["source_id"] == "4567"
    assert row["title"] == "Python Backend Intern"
    assert row["company"] == "Acme & Co"
    assert row["is_remote"] is True
    assert row["job_type"] == "internship"
    assert (row["salary_min"], row["salary_max"]) == (20000, 30000)
    assert row["posted_at"].year == 2026
    assert len(row["content_hash"]) == 64


def test_normalise_rejects_missing_fields():
    assert normalise({**RAW, "redirect_url": None}) is None
    assert normalise({**RAW, "id": None}) is None


def test_normalise_fills_one_sided_salary():
    row = normalise({**RAW, "salary_max": None})
    assert row["salary_min"] == row["salary_max"] == 20000


def test_job_text_and_vector_literal():
    assert job_text("SDE", "Acme", "Build things") == "SDE at Acme. Build things"
    assert job_text("SDE", None, None) == "SDE"
    assert to_pgvector([0.5, -1]) == "[0.500000,-1.000000]"
