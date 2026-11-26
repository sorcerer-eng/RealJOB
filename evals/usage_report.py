"""Launch numbers from search_log and feedback (the 'N students used it' resume line).

Run:  python -m evals.usage_report            (all time)
      python -m evals.usage_report --days 14  (last 14 days)
"""

import argparse

from app import db

SQL = {
    "Users who searched": """
        SELECT count(DISTINCT user_id) FROM search_log
        WHERE user_id IS NOT NULL AND created_at > now() - make_interval(days => %(d)s)""",
    "Searches": """
        SELECT count(*) FROM search_log WHERE created_at > now() - make_interval(days => %(d)s)""",
    "Searches per user": """
        SELECT round(count(*)::numeric / nullif(count(DISTINCT user_id), 0), 1) FROM search_log
        WHERE user_id IS NOT NULL AND created_at > now() - make_interval(days => %(d)s)""",
    "Jobs shown in searches": """
        SELECT coalesce(sum(n_results), 0) FROM search_log
        WHERE created_at > now() - make_interval(days => %(d)s)""",
    "Saves": """
        SELECT count(*) FROM feedback WHERE action = 'save'
        AND created_at > now() - make_interval(days => %(d)s)""",
    "Dismisses": """
        SELECT count(*) FROM feedback WHERE action = 'dismiss'
        AND created_at > now() - make_interval(days => %(d)s)""",
    "Save rate (saves / jobs shown)": """
        SELECT round(100.0 * (SELECT count(*) FROM feedback WHERE action = 'save'
                              AND created_at > now() - make_interval(days => %(d)s))
               / nullif(sum(n_results), 0), 2) || '%%'
        FROM search_log WHERE created_at > now() - make_interval(days => %(d)s)""",
    # users whose activity spans at least 7 days (came back a week or more after first visit)
    "Returning users (7+ days later)": """
        SELECT count(*) FROM (
            SELECT user_id FROM search_log WHERE user_id IS NOT NULL
            GROUP BY user_id HAVING max(created_at) - min(created_at) >= interval '7 days') r""",
    "p95 search latency (ms)": """
        SELECT percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_ms) FROM search_log
        WHERE created_at > now() - make_interval(days => %(d)s)""",
    "LLM fallback rate": """
        SELECT round(100.0 * count(*) FILTER (WHERE parse_fallback) / nullif(count(*), 0), 1) || '%%'
        FROM search_log WHERE created_at > now() - make_interval(days => %(d)s)""",
    "Site feedback messages": """
        SELECT count(*) FROM site_feedback WHERE created_at > now() - make_interval(days => %(d)s)""",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=36500)
    args = p.parse_args()
    db.open_pool()
    db.apply_schema()
    try:
        with db.pool.connection() as conn:
            label = "all time" if args.days >= 36500 else f"last {args.days} days"
            print(f"RealJOB usage ({label})\n")
            for name, sql in SQL.items():
                value = conn.execute(sql, {"d": args.days}).fetchone()[0]
                print(f"{name:34} {value if value is not None else '—'}")
            print("\nLatest feedback messages:")
            for msg, at in conn.execute(
                    "SELECT message, created_at FROM site_feedback ORDER BY created_at DESC LIMIT 10"):
                print(f"  {at:%Y-%m-%d}  {msg}")
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
