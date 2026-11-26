"""FastAPI routes."""

import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import db, recommend, search
from app.parse import SearchFilters, parse_query

logging.basicConfig(level=logging.INFO)

INDEX_HTML = Path(__file__).resolve().parent.parent / "web" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.open_pool()
    db.apply_schema()
    if os.environ.get("PRELOAD_MODEL") == "1":
        # Load the embedding model in the background so the first search is fast.
        from app.embed import get_model
        threading.Thread(target=get_model, daemon=True).start()
    yield
    db.close_pool()


app = FastAPI(title="RealJOB", lifespan=lifespan)


# ---------- rate limit (every search costs an LLM call) ----------

RATE_LIMIT = int(os.environ.get("SEARCH_RATE_LIMIT", "20"))  # requests per minute per IP
_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def check_rate_limit(request: Request, limit: int = RATE_LIMIT) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _hits_lock:
        q = _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, "Too many searches. Try again in a minute.")
        q.append(now)


def get_user(name: str | None) -> dict | None:
    name = (name or "").strip()
    return search.get_or_create_user(name) if name else None


def require_user(name: str) -> dict:
    user = get_user(name)
    if user is None:
        raise HTTPException(422, "name is empty")
    return user


# ---------- models ----------

class UserIn(BaseModel):
    name: str = Field(min_length=1, max_length=50)


class SearchIn(BaseModel):
    user: str | None = Field(default=None, max_length=50)
    q: str = Field(min_length=1, max_length=300)


class SearchOut(BaseModel):
    query: str
    filters: SearchFilters
    parse_fallback: bool
    latency_ms: int
    results: list[dict]


class FeedbackIn(BaseModel):
    user: str = Field(min_length=1, max_length=50)
    job_id: int
    action: Literal["save", "dismiss"]


class SiteFeedbackIn(BaseModel):
    user: str | None = Field(default=None, max_length=50)
    message: str = Field(min_length=1, max_length=500)


# ---------- routes ----------

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    try:
        stats = db.health_stats()
    except Exception as exc:
        return JSONResponse(
            status_code=503, content={"status": "error", "db": str(exc)}
        )
    return {"status": "ok", "db": "ok", **stats}


@app.post("/users")
def create_user(body: UserIn):
    return require_user(body.name)


@app.post("/search", response_model=SearchOut)
def run_search(body: SearchIn, request: Request):
    check_rate_limit(request)
    start = time.perf_counter()
    user = get_user(body.user)

    filters, fallback = parse_query(body.q)
    results = search.search(filters)
    latency_ms = round((time.perf_counter() - start) * 1000)

    search.log_search(user["id"] if user else None, body.q, filters, fallback,
                      latency_ms, len(results))
    return SearchOut(query=body.q, filters=filters, parse_fallback=fallback,
                     latency_ms=latency_ms, results=results)


@app.post("/feedback")
def feedback(body: FeedbackIn):
    user = require_user(body.user)
    try:
        recommend.record_feedback(user["id"], body.job_id, body.action)
    except psycopg.errors.ForeignKeyViolation:
        raise HTTPException(404, "job not found")
    return {"ok": True, "user_id": user["id"], "job_id": body.job_id, "action": body.action}


@app.get("/recommend/{user}")
def recommend_for(user: str):
    u = require_user(user)
    return {"user": u["name"], **recommend.recommend(u["id"])}


@app.get("/jobs/{job_id}/similar")
def similar_jobs(job_id: int):
    results = search.similar(job_id)
    if results is None:
        raise HTTPException(404, "job not found or not embedded yet")
    return {"job_id": job_id, "results": results}


@app.post("/site-feedback")
def site_feedback(body: SiteFeedbackIn, request: Request):
    check_rate_limit(request, limit=5)
    user = get_user(body.user)
    search.save_site_feedback(user["id"] if user else None, body.message.strip())
    return {"ok": True}
