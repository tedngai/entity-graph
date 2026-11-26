-- 004: claim ledger for critical / skeptical reading.
--
-- A *claim* is an atomic proposition a document asserts, alleges, quotes or
-- denies. It is deliberately NOT a relationship: it records what the author
-- said, at a character offset, with the verbatim span, so the statement can be
-- tested against independent evidence later without re-reading the source.
--
-- Provenance invariant (AGENTS.md §4.1): char_start/char_end index the stored
-- documents.raw_text, and quote is re-validated against it before insert.
-- Claims are never deleted; a claim refuted by evidence keeps its row and gains
-- a claim_verdicts row.

CREATE TABLE IF NOT EXISTS claims (
    id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id        BIGINT NOT NULL REFERENCES documents (id),
    chunk_index        INTEGER NOT NULL,              -- which slice of the doc
    char_start         INTEGER NOT NULL,              -- absolute offset in raw_text
    char_end           INTEGER NOT NULL,
    quote              TEXT NOT NULL,                 -- verbatim span (validated)
    proposition        TEXT NOT NULL,                 -- normalised claim
    modality           TEXT NOT NULL,                 -- asserts|alleges|quotes|denies|questions|prescribes
    claim_type         TEXT NOT NULL,                 -- scriptural|historical_event|fabricated_tradition|economic|theological|statistical|internal_consistency|rhetoric
    subject            TEXT,
    predicate          TEXT,
    object             TEXT,
    verifiability       TEXT NOT NULL,                -- checkable|unfalsifiable|doctrinal|rhetorical
    verification_route TEXT,                          -- what evidence would settle it
    extractor          TEXT NOT NULL,
    model              TEXT,
    confidence         REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, char_start, char_end, proposition)
);

CREATE INDEX IF NOT EXISTS claims_document_idx ON claims (document_id);
CREATE INDEX IF NOT EXISTS claims_type_idx ON claims (claim_type);
CREATE INDEX IF NOT EXISTS claims_modality_idx ON claims (modality);
CREATE INDEX IF NOT EXISTS claims_proposition_trgm
    ON claims USING gin (proposition gin_trgm_ops);

-- One row per verification attempt. Latest row wins in the view; history is kept
-- because a verdict can change when scholarship does.
CREATE TABLE IF NOT EXISTS claim_verdicts (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    claim_id    BIGINT NOT NULL REFERENCES claims (id) ON DELETE CASCADE,
    verdict     TEXT NOT NULL CHECK (verdict IN (
                    'SUPPORTED',
                    'CONTRADICTED',
                    'UNVERIFIABLE',
                    'NO_CONTEMPORANEOUS_SOURCE',
                    'INTERNAL_CONTRADICTION',
                    'DOCTRINAL',
                    'PRESCRIPTION'
                )),
    confidence  REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    rationale   TEXT,
    sources     JSONB NOT NULL DEFAULT '[]'::jsonb,   -- [{title,url,locator}]
    verifier    TEXT NOT NULL,
    verified_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS claim_verdicts_claim_idx ON claim_verdicts (claim_id);

CREATE OR REPLACE VIEW v_claims AS
SELECT
    c.id                AS claim_id,
    d.id                AS document_id,
    d.title             AS document_title,
    c.chunk_index,
    c.char_start,
    c.char_end,
    c.quote,
    c.proposition,
    c.modality,
    c.claim_type,
    c.verifiability,
    c.verification_route,
    c.subject,
    c.predicate,
    c.object,
    v.verdict,
    v.confidence        AS verdict_confidence,
    v.rationale,
    v.sources
FROM claims c
JOIN documents d ON d.id = c.document_id
LEFT JOIN LATERAL (
    SELECT verdict, confidence, rationale, sources
    FROM claim_verdicts cv
    WHERE cv.claim_id = c.id
    ORDER BY cv.verified_at DESC, cv.id DESC
    LIMIT 1
) v ON TRUE;

-- Counts per document, for the ledger header.
CREATE OR REPLACE VIEW v_claim_stats AS
SELECT
    d.id                                   AS document_id,
    d.title,
    count(c.id)                            AS claims,
    count(*) FILTER (WHERE c.modality = 'alleges')             AS allegations,
    count(*) FILTER (WHERE c.verifiability = 'checkable')      AS checkable,
    count(*) FILTER (WHERE c.verifiability = 'unfalsifiable')  AS unfalsifiable,
    count(*) FILTER (WHERE c.verifiability = 'doctrinal')      AS doctrinal,
    count(*) FILTER (WHERE c.verifiability = 'rhetorical')     AS rhetorical,
    count(v.verdict)                       AS verified
FROM documents d
LEFT JOIN claims c ON c.document_id = d.id
LEFT JOIN LATERAL (
    SELECT verdict FROM claim_verdicts cv
    WHERE cv.claim_id = c.id
    ORDER BY cv.verified_at DESC, cv.id DESC
    LIMIT 1
) v ON TRUE
GROUP BY d.id, d.title;
