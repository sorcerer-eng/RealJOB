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
