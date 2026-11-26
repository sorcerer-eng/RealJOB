"""LLM: plain-English query -> validated SearchFilters.

Calls any OpenAI-compatible chat completions API (OpenAI by default; Gemini works
through its OpenAI-compatible endpoint) with a JSON-schema response format, then
validates with Pydantic. Up to 3 attempts; after that, or with no API key, it falls
back to vector-only search (semantic_query = the raw query, no filters).
"""

import json
import logging
import os
import re
from collections import OrderedDict
from typing import Callable, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

log = logging.getLogger(__name__)

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
MAX_ATTEMPTS = 3
CACHE_SIZE = 1000


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantic_query: str = Field(min_length=1, description="role and skills to embed")
    location: str | None = None          # "Bengaluru"
    remote: bool | None = None
    job_type: Literal["internship", "full_time", "contract"] | None = None
    min_salary: int | None = Field(default=None, ge=0)  # INR per month


SYSTEM_PROMPT = """You turn a job seeker's search into JSON filters for an Indian job board.

Fields:
- semantic_query: the role, skills and domain only, e.g. "python backend developer".
  Drop location, salary, remote and job-type words. If no role is given, use "software jobs".
- location: an Indian city if one is named, as written by the user ("Bengaluru", "Pune"), else null.
- remote: true for remote / work from home / WFH; false only if the user explicitly wants
  office or on-site work; otherwise null.
- job_type: "internship" (intern, internship, trainee), "full_time" (full time, permanent),
  "contract" (contract, freelance); otherwise null.
  "full stack" is a kind of developer, NOT full time: "full stack developer" has job_type null.
- min_salary: minimum pay in INR PER MONTH as an integer, else null.
  1 lakh = 100000. "k" = 1000.
  Amounts are monthly unless the user says yearly: "20k" = 20000, "1 lakh per month" = 100000,
  "1.5 lakh a month" = 150000. Do NOT divide a monthly amount by 12.
  Only yearly amounts (LPA, lakh per annum, per year, CTC) are divided by 12 and rounded:
  "12 LPA" = 100000, "5 LPA" = 41667.

Never guess a value the user did not state. Return only the JSON object.

Examples:
"remote ML internship 20k+" ->
{"semantic_query": "machine learning", "location": null, "remote": true, "job_type": "internship", "min_salary": 20000}
"data analyst jobs in Bengaluru" ->
{"semantic_query": "data analyst", "location": "Bengaluru", "remote": null, "job_type": null, "min_salary": null}
"cloud engineer 2 lakh per month" ->
{"semantic_query": "cloud engineer", "location": null, "remote": null, "job_type": null, "min_salary": 200000}
"""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "SearchFilters", "schema": SearchFilters.model_json_schema()},
}


# LLMs are unreliable at arithmetic (evals caught "18 LPA" -> 15000). When the
# query states an amount in a clear unit, compute INR/month in Python instead.
_NUM = r"(\d+(?:\.\d+)?)"
SALARY_PATTERNS = [
    # yearly: 12 LPA, 12 lpa, 12 lakh per annum, 12 lakhs a year, 12 lakh p.a., 12 lakh CTC
    (re.compile(_NUM + r"\s*(?:lpa\b|lakhs?\s*(?:per\s+annum|p\.?\s?a\b\.?|per\s+year|a\s+year|"
                r"yearly|annually|ctc))", re.I), 100000 / 12),
    # monthly lakh (the default for lakh without a yearly word): 1.5 lakh, 2 lakh per month
    (re.compile(_NUM + r"\s*lakhs?\b", re.I), 100000),
    # k: 20k, 20k+, 30 k
    (re.compile(_NUM + r"\s*k\b", re.I), 1000),
]


def extract_salary(query: str) -> int | None:
    """INR per month from an amount with a clear unit, else None (leave it to the LLM)."""
    for pattern, multiplier in SALARY_PATTERNS:
        m = pattern.search(query)
        if m:
            return round(float(m.group(1)) * multiplier)
    return None


class NonRetryable(Exception):
    pass


def call_llm(query: str) -> str:
    """Send one query to the LLM and return the raw JSON text it produced."""
    key = os.environ.get("LLM_API_KEY")
    r = httpx.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": LLM_MODEL,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            "response_format": RESPONSE_FORMAT,
        },
        timeout=15,
    )
    if 400 <= r.status_code < 500 and r.status_code != 429:
        # bad key, bad model name, bad request: retrying will not help
        raise NonRetryable(f"LLM HTTP {r.status_code}: {r.text[:300]}")
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


_cache: "OrderedDict[str, SearchFilters]" = OrderedDict()


def parse_query(
    query: str, llm: Callable[[str], str] | None = None
) -> tuple[SearchFilters, bool]:
    """Return (filters, used_fallback)."""
    query = query.strip()
    key = " ".join(query.lower().split())
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key], False

    fallback = SearchFilters(semantic_query=query or "software jobs")
    if llm is None:
        if not os.environ.get("LLM_API_KEY"):
            log.warning("LLM_API_KEY not set; using vector-only search")
            return fallback, True
        llm = call_llm

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            filters = SearchFilters.model_validate(json.loads(llm(query)))
        except NonRetryable as exc:
            log.error("LLM parse failed, not retrying: %s", exc)
            break
        except (httpx.HTTPError, json.JSONDecodeError, ValidationError,
                KeyError, TypeError) as exc:
            log.warning("LLM parse attempt %d/%d failed: %s", attempt, MAX_ATTEMPTS, exc)
            continue
        rule_salary = extract_salary(query)
        if rule_salary is not None:
            filters.min_salary = rule_salary
        _cache[key] = filters
        if len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
        return filters, False

    return fallback, True
