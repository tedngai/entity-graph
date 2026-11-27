-- 008: portable entity and fact embeddings for semantic resolution and GraphRAG search (D53).
--
-- Uses standard PostgreSQL REAL[] arrays so init-db works on EVERY Postgres server
-- (with or without pgvector) and across ANY embedding model dimension without DDL
-- migrations. Rows track (model, content_hash) so re-embedding is idempotent.

CREATE TABLE IF NOT EXISTS entity_embeddings (
    entity_id    BIGINT PRIMARY KEY REFERENCES entities (id) ON DELETE CASCADE,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL CHECK (dim > 0),
    content_hash TEXT NOT NULL,
    source_text  TEXT NOT NULL,
    embedding    REAL[] NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_entity_embeddings_model ON entity_embeddings (model);

CREATE TABLE IF NOT EXISTS fact_embeddings (
    fact_id      BIGINT PRIMARY KEY REFERENCES facts (id) ON DELETE CASCADE,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL CHECK (dim > 0),
    content_hash TEXT NOT NULL,
    source_text  TEXT NOT NULL,
    embedding    REAL[] NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_fact_embeddings_model ON fact_embeddings (model);
