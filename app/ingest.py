"""Fetch tech jobs from Adzuna India, normalise them, and upsert into Postgres.

Run:  python -m app.ingest                 (full backfill)
      python -m app.ingest --max-days-old 2 (light incremental run)

Safe to rerun: rows are keyed on UNIQUE (source, source_id), so a second run
updates existing rows instead of adding duplicates.
"""

import argparse
import hashlib
import html
import logging
import os
import re
import time
from datetime import datetime

import httpx

from app import db

log = logging.getLogger(__name__)

SOURCE = "adzuna"
API_URL = "https://api.adzuna.com/v1/api/jobs/in/search/{page}"
RESULTS_PER_PAGE = 50
REQUEST_GAP_S = 2.5  # stay well under Adzuna's per-minute limit
STALE_AFTER_DAYS = 14

# Each phrase is one Adzuna "what" search (all words must match).
TECH_QUERIES = [
    "software engineer",
    "software developer",
    "backend developer",
    "python developer",
    "full stack developer",
    "frontend developer",
    "data scientist",
    "data analyst",
    "data engineer",
    "machine learning",
    "devops engineer",
    "intern",
]

REMOTE_RE = re.compile(
    r"\b(remote|work from home|work-from-home|wfh|fully remote|remote-first)\b",
    re.IGNORECASE,
)
INTERN_RE = re.compile(r"\b(intern|internship|trainee)\b", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


# ---------- normalisation (pure functions, unit-tested) ----------

def clean_text(s: str | None) -> str:
    """Strip HTML tags (Adzuna wraps matched words in <strong>) and squash whitespace."""
    if not s:
        return ""
    return SPACE_RE.sub(" ", html.unescape(TAG_RE.sub("", s))).strip()


def annual_to_monthly(value, predicted) -> int | None:
    """Adzuna gives annual INR. Store INR per month.

    Adzuna estimates salary when the listing has none (salary_is_predicted = "1").
    We store those as unknown so min-salary filters never match a guess.
    """
    if value in (None, "") or str(predicted) == "1":
        return None
    try:
        return round(float(value) / 12)
    except (TypeError, ValueError):
        return None


def detect_remote(title: str, description: str, location: str) -> bool:
    return bool(REMOTE_RE.search(f"{title} {description} {location}"))


def detect_job_type(title: str, contract_type, contract_time) -> str | None:
    if INTERN_RE.search(title):
        return "internship"
    if contract_type == "contract":
        return "contract"
    if contract_time == "full_time" or contract_type == "permanent":
        return "full_time"
    return None


def content_hash(title: str, company: str, description: str) -> str:
    return hashlib.sha256(f"{title}\x1f{company}\x1f{description}".encode()).hexdigest()


def parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def normalise(raw: dict) -> dict | None:
    """Turn one Adzuna result into a row for the jobs table. None if unusable."""
    source_id = str(raw.get("id") or "").strip()
    title = clean_text(raw.get("title"))
    url = raw.get("redirect_url")
    if not (source_id and title and url):
        return None

    company = clean_text((raw.get("company") or {}).get("display_name"))
    location = clean_text((raw.get("location") or {}).get("display_name"))
    description = clean_text(raw.get("description"))
    predicted = raw.get("salary_is_predicted")

    sal_min = annual_to_monthly(raw.get("salary_min"), predicted)
    sal_max = annual_to_monthly(raw.get("salary_max"), predicted)
    if sal_min is not None and sal_max is None:
        sal_max = sal_min
    if sal_max is not None and sal_min is None:
        sal_min = sal_max

    return {
        "source": SOURCE,
        "source_id": source_id,
        "title": title,
        "company": company or None,
        "location": location or None,
        "is_remote": detect_remote(title, description, location),
        "job_type": detect_job_type(
            title, raw.get("contract_type"), raw.get("contract_time")
        ),
        "salary_min": sal_min,
        "salary_max": sal_max,
        "description": description or None,
        "url": url,
        "posted_at": parse_date(raw.get("created")),
        "content_hash": content_hash(title, company, description),
    }


# ---------- fetching ----------

class RateLimited(Exception):
    pass


def fetch_page(client: httpx.Client, what: str, page: int, max_days_old: int) -> list[dict]:
    params = {
        "app_id": os.environ["ADZUNA_APP_ID"],
        "app_key": os.environ["ADZUNA_KEY"],
        "results_per_page": RESULTS_PER_PAGE,
        "what": what,
        "max_days_old": max_days_old,
        "sort_by": "date",
        "content-type": "application/json",
    }
    for attempt in range(3):
        r = client.get(API_URL.format(page=page), params=params)
        if r.status_code == 429:
            raise RateLimited("Adzuna rate limit hit")
        if r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json().get("results", [])
    r.raise_for_status()
    return []


def fetch_by_query(pages: int, max_days_old: int):
    """Page through each query; yield (query, rows keyed by source_id) per query.

    Yielding per query lets the caller save as it goes, so a late failure
    does not throw away everything fetched so far.
    """
    with httpx.Client(timeout=30) as client:
        for what in TECH_QUERIES:
            rows: dict[str, dict] = {}
            for page in range(1, pages + 1):
                try:
                    results = fetch_page(client, what, page, max_days_old)
                except RateLimited:
                    log.warning("Rate limited; stopping fetch")
                    yield what, rows
                    return
                for raw in results:
                    row = normalise(raw)
                    if row:
                        rows[row["source_id"]] = row
                log.info("%-22s page %d: %d results", what, page, len(results))
                time.sleep(REQUEST_GAP_S)
                if len(results) < RESULTS_PER_PAGE:
                    break  # last page for this query
            yield what, rows


# ---------- database ----------

UPSERT_SQL = """
INSERT INTO jobs (source, source_id, title, company, location, is_remote, job_type,
                  salary_min, salary_max, description, url, posted_at, content_hash)
VALUES (%(source)s, %(source_id)s, %(title)s, %(company)s, %(location)s, %(is_remote)s,
        %(job_type)s, %(salary_min)s, %(salary_max)s, %(description)s, %(url)s,
        %(posted_at)s, %(content_hash)s)
ON CONFLICT (source, source_id) DO UPDATE SET
    title        = EXCLUDED.title,
    company      = EXCLUDED.company,
    location     = EXCLUDED.location,
    is_remote    = EXCLUDED.is_remote,
    job_type     = EXCLUDED.job_type,
    salary_min   = EXCLUDED.salary_min,
    salary_max   = EXCLUDED.salary_max,
    description  = EXCLUDED.description,
    url          = EXCLUDED.url,
    posted_at    = EXCLUDED.posted_at,
    content_hash = EXCLUDED.content_hash,
    -- keep the old vector only if the text it was built from is unchanged
    embedding    = CASE WHEN jobs.content_hash = EXCLUDED.content_hash
                        THEN jobs.embedding END,
    is_active    = TRUE,
    updated_at   = now()                 -- doubles as "last seen"
RETURNING (xmax = 0) AS inserted
"""

DEACTIVATE_SQL = """
UPDATE jobs SET is_active = FALSE
WHERE is_active AND updated_at < now() - make_interval(days => %s)
"""


def upsert(rows: list[dict]) -> tuple[int, int]:
    if not rows:
        return 0, 0
    inserted = updated = 0
    # executemany pipelines the statements: one network round trip, not one per row
    # (matters with a cloud DB such as Neon).
    with db.pool.connection() as conn, conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, rows, returning=True)
        while True:
            if cur.fetchone()[0]:
                inserted += 1
            else:
                updated += 1
            if not cur.nextset():
                break
    return inserted, updated


def deactivate_stale(days: int = STALE_AFTER_DAYS) -> int:
    with db.pool.connection() as conn:
        return conn.execute(DEACTIVATE_SQL, (days,)).rowcount


def run(pages: int = 5, max_days_old: int = 30) -> dict:
    seen: set[str] = set()
    inserted = updated = 0
    for what, rows in fetch_by_query(pages, max_days_old):
        new = [r for sid, r in rows.items() if sid not in seen]  # dedupe across queries
        seen.update(rows)
        i, u = upsert(new)
        inserted += i
        updated += u
        log.info("%-22s saved: %d new, %d updated (%d unique this run)",
                 what, i, u, len(seen))
    stale = deactivate_stale()
    stats = {"fetched": len(seen), "inserted": inserted,
             "updated": updated, "deactivated": stale}
    log.info("Ingest done: %s", stats)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Ingest Adzuna India tech jobs")
    p.add_argument("--pages", type=int, default=5, help="max pages per query (50 jobs each)")
    p.add_argument("--max-days-old", type=int, default=30)
    p.add_argument("--no-embed", action="store_true", help="skip the embed step")
    args = p.parse_args()

    db.open_pool()
    db.apply_schema()
    try:
        run(args.pages, args.max_days_old)
        if not args.no_embed:
            from app import embed
            embed.run()
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
