"""nDCG@10, Recall@10 and p95 latency for 3 methods, plus parser accuracy.

Run:  python -m evals.run_evals
      python -m evals.run_evals --skip-parser      (no LLM calls for the 50 parser cases)

Ranking is scored on the frozen eval_jobs snapshot, using labels from every
evals/labels/*.csv (if two people labelled the same job, their labels are averaged).
Results go to evals/results.md and into the README between the EVALS markers.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from app import db, parse
from app.embed import embed_query
from app.search import (keyword_search, location_patterns, search, search_with_vector,
                        vector_search)
from evals.metrics import mean, ndcg_at_k, p95, recall_at_k

EVALS = Path(__file__).resolve().parent
ROOT = EVALS.parent
TABLE = "eval_jobs"
K = 10
FIELDS = ["location", "remote", "job_type", "min_salary"]


def load_labels() -> dict[int, dict[int, float]]:
    """{query_id: {job_id: label}}, averaging when several labellers rated a job."""
    raw: dict[tuple[int, int], list[float]] = defaultdict(list)
    for path in sorted((EVALS / "labels").glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                label = (row.get("label") or "").strip()
                if label in {"0", "1", "2"}:
                    raw[(int(row["query_id"]), int(row["job_id"]))].append(float(label))
    out: dict[int, dict[int, float]] = defaultdict(dict)
    for (qid, jid), vals in raw.items():
        out[qid][jid] = sum(vals) / len(vals)
    return out


def llm_method(q: str) -> list[dict]:
    parse._cache.clear()  # time the real LLM call, not a cache hit
    filters, _ = parse.parse_query(q)
    return search(filters, K, TABLE)


def llm_filters_raw_query(q: str) -> list[dict]:
    """LLM filters, but embed the user's own words instead of the LLM's semantic_query."""
    parse._cache.clear()
    filters, _ = parse.parse_query(q)
    return search_with_vector(filters, embed_query(q), K, TABLE)


METHODS = {
    "Keyword (Postgres full-text)": lambda q: keyword_search(q, K, TABLE),
    "Vector search only": lambda q: vector_search(q, K, TABLE),
    "LLM filters + vector search": llm_method,
    "LLM filters + vector (raw query text)": llm_filters_raw_query,
}


def run_ranking(queries: list[dict], labels: dict) -> tuple[list[str], dict]:
    vector_search("warm up the embedding model", 1, TABLE)
    rows, detail = [], {}
    for name, fn in METHODS.items():
        ndcgs, recalls, times, unjudged = [], [], [], 0
        by_kind: dict[str, list] = defaultdict(list)
        for q in queries:
            t = time.perf_counter()
            ids = [r["id"] for r in fn(q["query"])]
            times.append((time.perf_counter() - t) * 1000)
            lab = labels.get(q["id"], {})
            if lab:
                nd = ndcg_at_k(ids, lab, K)
                ndcgs.append(nd)
                by_kind[q["kind"]].append(nd)
                recalls.append(recall_at_k(ids, lab, K))
                unjudged += sum(1 for i in ids[:K] if i not in lab)
        n, r = mean(ndcgs), mean(recalls)
        detail[name] = {"ndcg": n, "recall": r, "p95_ms": p95(times), "unjudged": unjudged,
                        "by_kind": {k: mean(v) for k, v in by_kind.items()}}
        fmt = lambda v: "—" if v is None else f"{v:.3f}"
        rows.append(f"| {name} | {fmt(n)} | {fmt(r)} | {p95(times):.0f} |")
        print(rows[-1])
    return rows, detail


def same_location(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(set(location_patterns(a)) & set(location_patterns(b)))


def run_parser() -> list[str]:
    cases = json.loads((EVALS / "parser_cases.json").read_text(encoding="utf-8"))
    correct = {f: 0 for f in FIELDS}
    all_correct = fallbacks = 0
    misses = []
    for c in cases:
        parse._cache.clear()
        f, fb = parse.parse_query(c["query"])
        fallbacks += fb
        got = f.model_dump()
        ok = {
            "location": same_location(got["location"], c["expected"]["location"]),
            **{k: got[k] == c["expected"][k] for k in FIELDS if k != "location"},
        }
        for k, v in ok.items():
            correct[k] += v
        all_correct += all(ok.values())
        if not all(ok.values()):
            misses.append(f"- `{c['query']}`: " + ", ".join(
                f"{k} expected {c['expected'][k]!r} got {got[k]!r}" for k in FIELDS if not ok[k]))
    n = len(cases)
    lines = [
        f"Parser accuracy on {n} hand-written queries (exact match per field):",
        "",
        "| Field | Accuracy |",
        "|---|---|",
        *[f"| {k} | {correct[k] / n:.0%} |" for k in FIELDS],
        f"| **all 4 fields right** | **{all_correct / n:.0%}** |",
        "",
        f"Validation failures that hit the vector-only fallback: {fallbacks} / {n}",
    ]
    if misses:
        lines += ["", "<details><summary>Misses</summary>", "", *misses, "", "</details>"]
    print("\n".join(lines))
    return lines


def update_readme(block: str) -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- EVALS:START -->", "<!-- EVALS:END -->"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        readme.write_text(f"{head}{start}\n{block}\n{end}{tail}", encoding="utf-8")
        print("README updated")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-parser", action="store_true")
    p.add_argument("--skip-ranking", action="store_true")
    args = p.parse_args()

    queries = json.loads((EVALS / "queries.json").read_text(encoding="utf-8"))
    labels = load_labels()
    labelled_q = sum(1 for q in queries if labels.get(q["id"]))
    n_labels = sum(len(v) for v in labels.values())

    db.open_pool()
    try:
        with db.pool.connection() as conn:
            n_jobs = conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]
        out = [f"Snapshot: {n_jobs} jobs · {len(queries)} queries · "
               f"{labelled_q} labelled ({n_labels} judgements)", ""]
        if not args.skip_ranking:
            rows, detail = run_ranking(queries, labels)
            out += ["| Method | nDCG@10 | Recall@10 | p95 latency (ms) |",
                    "|---|---|---|---|", *rows, ""]
            kinds = ["easy", "filtered", "vague"]
            counts = {k: sum(1 for q in queries if q["kind"] == k and labels.get(q["id"]))
                      for k in kinds}
            fmt = lambda v: "—" if v is None else f"{v:.3f}"
            out += ["nDCG@10 by query type (labelled queries per type: "
                    + ", ".join(f"{k} {counts[k]}" for k in kinds) + "):", "",
                    "| Method | " + " | ".join(kinds) + " |",
                    "|---|" + "---|" * len(kinds),
                    *[f"| {m} | " + " | ".join(fmt(d["by_kind"].get(k)) for k in kinds) + " |"
                      for m, d in detail.items()], ""]
            if labelled_q < len(queries):
                out += [f"nDCG and Recall use the {labelled_q} labelled queries only "
                        "(— = no labels yet).", ""]
            unjudged = {k: v["unjudged"] for k, v in detail.items() if v["unjudged"]}
            if unjudged and labelled_q:
                out += [f"Unjudged jobs in labelled top-10s (scored as 0): {unjudged}", ""]
        if not args.skip_parser:
            out += run_parser()
    finally:
        db.close_pool()

    block = "\n".join(out)
    (EVALS / "results.md").write_text(block + "\n", encoding="utf-8")
    update_readme(block)


if __name__ == "__main__":
    main()
