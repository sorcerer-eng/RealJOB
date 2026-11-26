"""Embed new or changed jobs with BAAI/bge-small-en-v1.5 (384 dims).

Run:  python -m app.embed

Only rows with embedding IS NULL are embedded. ingest.py clears the embedding
whenever content_hash changes, so unchanged jobs are never re-embedded.
"""

import logging
from functools import lru_cache

from app import db

log = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384
BATCH_SIZE = 64
MAX_TOKENS = 512  # bge-small's limit; longer text is truncated by the model
# bge recommends this prefix on queries (not on documents) for retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_model():
    # Imported lazily so the API and tests start without loading torch.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = MAX_TOKENS
    return model


def job_text(title: str, company: str | None, description: str | None) -> str:
    parts = [title]
    if company:
        parts.append(f"at {company}")
    head = " ".join(parts)
    return f"{head}. {description}" if description else head


def to_pgvector(vec) -> str:
    """Format a vector as a pgvector literal, e.g. '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def embed_texts(texts: list[str]):
    return get_model().encode(
        texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
        show_progress_bar=False,
    )


def embed_query(q: str) -> str:
    """Embed a search query; returns a pgvector literal for SQL."""
    return to_pgvector(embed_texts([QUERY_PREFIX + q])[0])


SELECT_PENDING_SQL = """
SELECT id, title, company, description, content_hash
FROM jobs
WHERE embedding IS NULL AND is_active
ORDER BY id
LIMIT %s
"""

# content_hash guard: if the row changed after we read it, skip; the next run picks it up.
UPDATE_SQL = """
UPDATE jobs SET embedding = %s::vector
WHERE id = %s AND content_hash = %s
"""


def run(batch_size: int = BATCH_SIZE) -> int:
    done = 0
    while True:
        with db.pool.connection() as conn:
            rows = conn.execute(SELECT_PENDING_SQL, (batch_size,)).fetchall()
        if not rows:
            break
        vectors = embed_texts([job_text(r[1], r[2], r[3]) for r in rows])
        with db.pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                UPDATE_SQL,
                [(to_pgvector(v), r[0], r[4]) for r, v in zip(rows, vectors)],
            )
        done += len(rows)
        log.info("Embedded %d jobs", done)
    log.info("Embed done: %d jobs embedded", done)
    return done


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    db.open_pool()
    db.apply_schema()
    try:
        run()
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
