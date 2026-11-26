"""Build the labelling pool: top 20 from each of the 3 methods, per query.

Run:  python -m evals.pool                                (one file, all queries)
      python -m evals.pool --parts 1-20,21-30,31-40       (one file per labeller)

Writes evals/labels/pool_qA-B.csv. Open it in Excel or Google Sheets and fill the
`label` column: 2 = great fit, 1 = okay, 0 = wrong. Jobs are listed by id, with
no rank or method shown, so the labeller cannot tell which method found them.
Existing files are never overwritten (they may hold labels); use --force.
"""

import argparse
import csv
import json
from pathlib import Path

from psycopg.rows import dict_row

from app import db, parse
from app.search import keyword_search, search, vector_search

EVALS = Path(__file__).resolve().parent
LABELS_DIR = EVALS / "labels"
TABLE = "eval_jobs"
POOL_DEPTH = 20
COLUMNS = ["query_id", "query", "job_id", "title", "company", "location", "remote",
           "job_type", "salary_per_month", "description", "label"]


def load_queries() -> list[dict]:
    return json.loads((EVALS / "queries.json").read_text(encoding="utf-8"))


def pool_for(query: str) -> tuple[list[int], dict]:
    filters, fallback = parse.parse_query(query)
    ids: list[int] = []
    for results in (
        keyword_search(query, POOL_DEPTH, TABLE),
        vector_search(query, POOL_DEPTH, TABLE),
        search(filters, POOL_DEPTH, TABLE),
    ):
        ids += [r["id"] for r in results if r["id"] not in ids]
    return sorted(ids), {"filters": filters.model_dump(), "fallback": fallback}


def job_details(ids: list[int]) -> dict[int, dict]:
    with db.pool.connection() as conn:
        rows = conn.cursor(row_factory=dict_row).execute(
            f"SELECT id, title, company, location, is_remote, job_type, salary_min, "
            f"salary_max, left(description, 400) AS description FROM {TABLE} "
            f"WHERE id = ANY(%s)", (ids,)).fetchall()
    return {r["id"]: r for r in rows}


def salary_text(r: dict) -> str:
    lo, hi = r["salary_min"], r["salary_max"]
    if lo is None and hi is None:
        return "unknown"
    return f"{lo:,}" if lo == hi else f"{lo:,} - {hi:,}"


def parse_parts(spec: str | None, n: int) -> list[tuple[int, int]]:
    if not spec:
        return [(1, n)]
    out = []
    for part in spec.split(","):
        a, b = part.split("-")
        out.append((int(a), int(b)))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parts", help="query id ranges, e.g. 1-20,21-30,31-40")
    p.add_argument("--force", action="store_true", help="overwrite existing pool files")
    args = p.parse_args()

    queries = load_queries()
    parts = parse_parts(args.parts, len(queries))
    LABELS_DIR.mkdir(exist_ok=True)
    targets = [LABELS_DIR / f"pool_q{a:02d}-{b:02d}.csv" for a, b in parts]
    existing = [t for t in targets if t.exists()]
    if existing and not args.force:
        raise SystemExit(f"Refusing to overwrite {existing[0].name} (may hold labels). Use --force.")

    db.open_pool()
    try:
        parsed = {}
        for (a, b), target in zip(parts, targets):
            rows_out = []
            for q in queries:
                if not a <= q["id"] <= b:
                    continue
                ids, info = pool_for(q["query"])
                parsed[q["id"]] = info
                details = job_details(ids)
                for jid in ids:
                    r = details[jid]
                    rows_out.append({
                        "query_id": q["id"], "query": q["query"], "job_id": jid,
                        "title": r["title"], "company": r["company"] or "",
                        "location": r["location"] or "",
                        "remote": "yes" if r["is_remote"] else "no",
                        "job_type": r["job_type"] or "unknown",
                        "salary_per_month": salary_text(r),
                        "description": (r["description"] or "").replace("\n", " "),
                        "label": "",
                    })
                print(f"q{q['id']:02d} {q['query']!r}: {len(ids)} jobs to label")
            # utf-8-sig so Excel opens it with the right encoding
            with target.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows(rows_out)
            print(f"Wrote {target.relative_to(EVALS.parent)} ({len(rows_out)} rows)")
        (EVALS / "pool_filters.json").write_text(
            json.dumps(parsed, indent=1), encoding="utf-8")
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
