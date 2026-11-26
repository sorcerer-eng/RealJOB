# RealJOB

**Type the job you want in plain English and get live Indian tech jobs back, plus a "For you" feed that learns from every save and dismiss.**

**Live:** _add your Render URL here_ · **Stack:** FastAPI · PostgreSQL + pgvector · psycopg 3 (raw SQL) · sentence-transformers · LLM structured outputs · Docker · GitHub Actions

<!-- Demo GIF: record ~20 s (search → save 3 → For you), save as docs/demo.gif -->
![Demo](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
  subgraph every6h["Every 6 h · GitHub Actions"]
    A[Adzuna India API] --> I[ingest.py<br/>dedupe + upsert] --> E[embed.py<br/>bge-small 384-d]
  end
  subgraph request["Each request · FastAPI on Render"]
    W[index.html] --> F[FastAPI]
    F <--> P[parse.py<br/>LLM → SearchFilters]
    F --> S[search.py<br/>filters + cosine]
    F --> R[recommend.py<br/>saves − 0.5·dismisses]
  end
  E --> DB[(Neon Postgres + pgvector<br/>jobs · users · feedback · search_log<br/>HNSW + GIN indexes)]
  S --> DB
  R --> DB
```

## Deploy

1. **Database:** Neon (pgvector is built in). The app creates its own schema on start-up.
2. **Repo secrets** (GitHub → Settings → Secrets → Actions): `DATABASE_URL`, `ADZUNA_APP_ID`, `ADZUNA_KEY`, and optionally `LLM_API_KEY` so CI runs the live parser tests.
3. **Job refresh:** [.github/workflows/ingest.yml](.github/workflows/ingest.yml) runs every 6 h (last 2 days, 2 pages) plus a full refresh on Sundays. You can also start it by hand from the Actions tab. Embedding runs there, so the web app only embeds queries.
4. **App:** on Render, choose New → Blueprint → this repo ([render.yaml](render.yaml)), then enter `DATABASE_URL` and `LLM_API_KEY`. Render builds the Dockerfile, which downloads the model at build time.
5. **Launch numbers:** `python -m evals.usage_report --days 14` reports users, searches, save rate, returning users and feedback messages.

Public-facing safeguards: `/search` is limited to 20 requests per minute per IP (each search is an LLM call), and parsed filters are cached by query text. The page inserts job data only as text, never as HTML, and allows only `http(s)` links.

## Run locally

```bash
cp .env.example .env        # fill in keys (not needed for Phase 1)
docker compose up --build
curl http://localhost:8000/health
```

Without Docker (Python 3.11 + a Neon database; put `DATABASE_URL` in `.env`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m app.ingest                       # fetch + embed
.\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

`/health` returns:

```json
{"status": "ok", "db": "ok", "active_jobs": 0, "missing_embeddings": 0, "last_ingest": null}
```

The app applies `schema.sql` on every start-up. The file is idempotent, so restarting is safe.

## Load jobs

Needs `ADZUNA_APP_ID` and `ADZUNA_KEY` in `.env` (free account at developer.adzuna.com).

```bash
docker compose run --rm app python -m app.ingest          # fetch + upsert + embed
docker compose run --rm app python -m app.ingest --max-days-old 2 --pages 2   # light refresh
docker compose run --rm app python -m app.embed           # embed only
```

How it works:

- **Fetch:** 12 tech searches against Adzuna India, up to 5 pages of 50 each, deduped by Adzuna id.
- **Normalise:** HTML stripped, annual salary → INR per month. Adzuna's *predicted* salaries are stored as unknown, so a min-salary filter never matches a guess. `is_remote` comes from keywords. `job_type` comes from the title and the contract fields.
- **Upsert:** on `UNIQUE (source, source_id)`, so reruns update rows instead of duplicating them. `updated_at` acts as "last seen".
- **Re-embed only on change:** `content_hash = sha256(title, company, description)`. When the hash changes, the upsert sets `embedding` to NULL. `embed.py` only embeds rows where `embedding IS NULL`, 64 at a time, with `BAAI/bge-small-en-v1.5` (384-d, normalised).
- **Expire:** jobs not seen for 14 days get `is_active = FALSE`.

Each fetch makes about 60 API calls, and Adzuna's free tier has daily and weekly call limits. Use the light refresh for frequent runs. Ingest stops cleanly if it gets rate limited.

Phase 2 check (should show 2000+ jobs, 0 without embeddings, 0 duplicates):

```bash
curl http://localhost:8000/health
docker compose exec db psql -U realjob -c "SELECT count(*) - count(DISTINCT (source, source_id)) AS dupes FROM jobs;"
```

## Search

| Method | Path | Does |
|---|---|---|
| POST | `/users` | `{"name"}` → create or fetch a user |
| POST | `/search` | `{"user", "q"}` → LLM parses filters → one SQL query (filters + cosine ranking) → top 20, logged to `search_log` |
| GET | `/jobs/{id}/similar` | 10 nearest jobs by embedding |

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/search -ContentType application/json `
  -Body '{"user": "navneet", "q": "remote backend internships paying 30k+"}'
```

How it works:

- **Parser** ([app/parse.py](app/parse.py)): any OpenAI-compatible LLM with a JSON-schema response format, validated by the Pydantic `SearchFilters` model. It makes up to 3 attempts, then falls back to vector-only search. Errors such as a bad key or bad model name fall back at once. Results are cached by query text. `search_log.parse_fallback` records every fallback.
- **One SQL query** ([app/search.py](app/search.py)): the WHERE filters (location, remote, job_type, min salary) and `ORDER BY embedding <=> query`. Missing salary never matches a min-salary filter.
- **City aliases:** a search for "Bengaluru" also matches "Bangalore", and the same for Gurugram/Gurgaon, Mumbai/Bombay and others.
- **Filtered HNSW:** HNSW finds about 40 nearest rows and then applies WHERE, so tight filters could return nothing. `SET LOCAL hnsw.iterative_scan = strict_order` (pgvector ≥ 0.8) keeps scanning until 20 rows pass the filters.

## Recommender

| Method | Path | Does |
|---|---|---|
| POST | `/feedback` | `{"user", "job_id", "action": "save" \| "dismiss"}`. Saving again with the other action changes your mind |
| GET | `/recommend/{user}` | "For you" feed |

- **User vector** = mean(saved) − 0.5 × mean(dismissed), computed with pgvector's `avg()` in one query. The feed is the nearest active jobs to it, excluding jobs the user already saved or dismissed.
- **Cold start** (no saves yet): the newest jobs among the 50 best matches for the user's last search. With no searches either, the newest jobs overall. The response's `mode` says which one was used.

## Evals

```powershell
python -m evals.snapshot                          # freeze jobs -> eval_jobs (once)
python -m evals.pool --parts 1-20,21-30,31-40     # CSVs to label: 2 great / 1 okay / 0 wrong
python -m evals.run_evals                         # scores -> evals/results.md + this README
```

- **Frozen snapshot:** ingest keeps changing `jobs`, so evals run on `eval_jobs`, a copy frozen once. This plays the role of the plan's `pg_dump`.
- **40 queries** ([evals/queries.json](evals/queries.json)): 12 easy, 16 with filters, 12 vague.
- **Labelling pool:** the top 20 from each of the 3 methods for each query. Jobs are listed by id with no rank or method shown, so labelling is blind. If several people label the same job, the labels are averaged.
- **Keyword baseline:** Postgres full-text search with OR-ed terms (title weighted above description), ranked by `ts_rank_cd`.
- **Metrics:** nDCG@10 uses graded gains (2^label − 1). Recall@10 counts a job as relevant when its label is ≥ 1. Latency is the wall time per query; for the LLM method it includes the LLM call.
- **Labels in the repo:** [evals/labels/judgements.csv](evals/labels/judgements.csv) holds only `query_id, job_id, label`. The full labelling sheets contain Adzuna listing text, so they stay local (gitignored). After new labels come in, rebuild `judgements.csv` from the sheets before committing.
- **Parser accuracy:** 50 hand-written queries with the expected filters ([evals/parser_cases.json](evals/parser_cases.json)).

<!-- EVALS:START -->
Snapshot: 1993 jobs · 40 queries · 30 labelled (1224 judgements)

| Method | nDCG@10 | Recall@10 | p95 latency (ms) |
|---|---|---|---|
| Keyword (Postgres full-text) | 0.521 | 0.255 | 683 |
| Vector search only | 0.691 | 0.328 | 977 |
| LLM filters + vector search | 0.659 | 0.284 | 3117 |
| LLM filters + vector (raw query text) | 0.647 | 0.286 | 3581 |

nDCG@10 by query type (labelled queries per type: easy 12, filtered 8, vague 10):

| Method | easy | filtered | vague |
|---|---|---|---|
| Keyword (Postgres full-text) | 0.606 | 0.387 | 0.527 |
| Vector search only | 0.888 | 0.511 | 0.599 |
| LLM filters + vector search | 0.888 | 0.484 | 0.524 |
| LLM filters + vector (raw query text) | 0.888 | 0.345 | 0.599 |

nDCG and Recall use the 30 labelled queries only (— = no labels yet).

Unjudged jobs in labelled top-10s (scored as 0): {'LLM filters + vector search': 7, 'LLM filters + vector (raw query text)': 16}

Parser accuracy on 50 hand-written queries (exact match per field):

| Field | Accuracy |
|---|---|
| location | 100% |
| remote | 100% |
| job_type | 100% |
| min_salary | 100% |
| **all 4 fields right** | **100%** |

Validation failures that hit the vector-only fallback: 0 / 50
<!-- EVALS:END -->

## Tests

```bash
docker compose up -d db
pip install -r requirements.txt
pytest
```

`tests/conftest.py` loads `.env`. With `LLM_API_KEY` set, 15 live parser cases run against the real LLM (a fraction of a cent). Without it, they are skipped.

## Status

- [x] Phase 1: Foundation (schema, `/health`; Docker Compose not yet run locally)
- [x] Phase 2: Data and embeddings (1,993 jobs, all embedded, 0 duplicates)
- [x] Phase 3: Search
- [x] Phase 4: Evals and recommender (30/40 queries labelled; 21–30 pending)
- [ ] Phase 5: Ship (code done: web UI, scheduled refresh, deploy config; needs deploy + launch)
