"""Freeze the jobs table into eval_jobs so eval results stay comparable.

Run:  python -m evals.snapshot          (refuses if a snapshot already exists)
      python -m evals.snapshot --force  (rebuild; existing labels may no longer match)

Ingest keeps changing `jobs` (new rows, edits, expiry). Labels are tied to job
ids in this frozen copy, so every eval run scores against the same data.
"""

import argparse

from app import db

SQL = """
DROP TABLE IF EXISTS eval_jobs;
CREATE TABLE eval_jobs AS
    SELECT * FROM jobs WHERE is_active AND embedding IS NOT NULL;
ALTER TABLE eval_jobs ADD PRIMARY KEY (id);
CREATE INDEX eval_jobs_hnsw ON eval_jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX eval_jobs_tsv  ON eval_jobs USING gin (tsv);
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    db.open_pool()
    db.apply_schema()
    try:
        with db.pool.connection() as conn:
            exists = conn.execute("SELECT to_regclass('eval_jobs') IS NOT NULL").fetchone()[0]
            if exists and not args.force:
                n = conn.execute("SELECT count(*) FROM eval_jobs").fetchone()[0]
                print(f"eval_jobs already exists ({n} jobs). Use --force to rebuild.")
                return
            conn.execute(SQL)
            n = conn.execute("SELECT count(*) FROM eval_jobs").fetchone()[0]
        print(f"Snapshot created: eval_jobs with {n} jobs")
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
