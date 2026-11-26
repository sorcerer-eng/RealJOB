-- RealJOB schema. Safe to run on every start-up (everything is IF NOT EXISTS).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT NOT NULL,                 -- 'adzuna'
    source_id     TEXT NOT NULL,
    title         TEXT NOT NULL,
    company       TEXT,
    location      TEXT,
    is_remote     BOOLEAN DEFAULT FALSE,
    job_type      TEXT,                          -- internship / full_time / contract
    salary_min    INTEGER,                       -- INR per month
    salary_max    INTEGER,
    description   TEXT,
    url           TEXT NOT NULL,
    posted_at     TIMESTAMPTZ,
    content_hash  TEXT NOT NULL,                 -- re-embed only when this changes
    embedding     VECTOR(384),
    is_active     BOOLEAN DEFAULT TRUE,
    updated_at    TIMESTAMPTZ DEFAULT now(),
    UNIQUE (source, source_id)
);

CREATE TABLE IF NOT EXISTS users (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT UNIQUE NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    user_id     BIGINT REFERENCES users(id),
    job_id      BIGINT REFERENCES jobs(id),
    action      TEXT CHECK (action IN ('save', 'dismiss')),
    created_at  TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (user_id, job_id)
);

CREATE TABLE IF NOT EXISTS search_log (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT REFERENCES users(id),
    query       TEXT,
    filters     JSONB,                           -- what the LLM parsed
    parse_fallback BOOLEAN,                      -- TRUE when the LLM failed and we used vector-only
    latency_ms  INTEGER,
    created_at  TIMESTAMPTZ DEFAULT now()
);
-- for databases created before parse_fallback existed
ALTER TABLE search_log ADD COLUMN IF NOT EXISTS parse_fallback BOOLEAN;
-- jobs shown per search, for save rate = saves / jobs shown
ALTER TABLE search_log ADD COLUMN IF NOT EXISTS n_results INTEGER;

-- one-line feedback box on the page
CREATE TABLE IF NOT EXISTS site_feedback (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT REFERENCES users(id),
    message     TEXT NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS jobs_embedding_hnsw   ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS jobs_active_posted    ON jobs (is_active, posted_at DESC);
CREATE INDEX IF NOT EXISTS jobs_location         ON jobs (location);

-- Full-text column for the keyword baseline (title weighted above description).
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(company, '')), 'B') ||
    setweight(to_tsvector('english', coalesce(description, '')), 'C')
) STORED;
CREATE INDEX IF NOT EXISTS jobs_tsv ON jobs USING gin (tsv);

CREATE INDEX IF NOT EXISTS feedback_user ON feedback (user_id, action);
CREATE INDEX IF NOT EXISTS search_log_user ON search_log (user_id, created_at DESC);
