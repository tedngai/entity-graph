-- 007: modular entity facets and evidence-backed assessments (D52).
--
-- Composition over inheritance: one canonical row in `entities` can carry any
-- combination of domain-specific facets (e.g. alumni_donor + prospect_grad,
-- or prospect_hs_summer + prospect_ug) without duplicating the person.
--
-- Assessments store versioned, reproducible scores (donor capacity/affinity/
-- propensity, prospect application likelihood) with mandatory evidence links
-- (fact_ids and/or facet_ids) and a coverage ratio separating "low" from
-- "insufficient data". Nothing is hard-deleted: updates supersede old rows
-- via is_current = FALSE (invariant #2).

CREATE TABLE IF NOT EXISTS entity_facets (
    id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entity_id          BIGINT NOT NULL REFERENCES entities (id) ON DELETE CASCADE,
    facet_type         TEXT NOT NULL,
    facet_key          TEXT NOT NULL DEFAULT 'default',
    schema_version     TEXT NOT NULL,
    properties         JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_document_id BIGINT REFERENCES documents (id),
    source_record_key  TEXT,
    evidence_fact_ids  BIGINT[] NOT NULL DEFAULT '{}',
    is_current         BOOLEAN NOT NULL DEFAULT TRUE,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_entity_facets_current
    ON entity_facets (entity_id, facet_type, facet_key)
    WHERE is_current;
CREATE INDEX IF NOT EXISTS idx_entity_facets_entity ON entity_facets (entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_facets_type   ON entity_facets (facet_type) WHERE is_current;
CREATE INDEX IF NOT EXISTS idx_entity_facets_props  ON entity_facets USING gin (properties);

CREATE TABLE IF NOT EXISTS assessments (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entity_id    BIGINT NOT NULL REFERENCES entities (id) ON DELETE CASCADE,
    spec_name    TEXT NOT NULL,
    spec_version TEXT NOT NULL,
    score        REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    band         TEXT NOT NULL,
    coverage     REAL NOT NULL DEFAULT 1.0 CHECK (coverage BETWEEN 0 AND 1),
    components   JSONB NOT NULL DEFAULT '{}'::jsonb,
    fact_ids     BIGINT[] NOT NULL DEFAULT '{}',
    facet_ids    BIGINT[] NOT NULL DEFAULT '{}',
    rationale    TEXT NOT NULL DEFAULT '',
    is_current   BOOLEAN NOT NULL DEFAULT TRUE,
    computed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT assessments_evidence_required
        CHECK (cardinality(fact_ids) > 0 OR cardinality(facet_ids) > 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_assessments_current
    ON assessments (entity_id, spec_name, spec_version)
    WHERE is_current;
CREATE INDEX IF NOT EXISTS idx_assessments_entity ON assessments (entity_id);
CREATE INDEX IF NOT EXISTS idx_assessments_spec   ON assessments (spec_name, score DESC)
    WHERE is_current;

CREATE OR REPLACE VIEW v_entity_facets AS
SELECT ef.id AS facet_id,
       ef.entity_id,
       e.canonical_name AS entity_name,
       e.entity_type,
       ef.facet_type,
       ef.facet_key,
       ef.schema_version,
       ef.properties,
       ef.source_document_id,
       ef.source_record_key,
       ef.evidence_fact_ids,
       ef.updated_at
FROM entity_facets ef
JOIN entities e ON e.id = ef.entity_id
WHERE ef.is_current
  AND e.merged_into IS NULL
  AND NOT e.is_hidden;

CREATE OR REPLACE VIEW v_entity_assessments AS
SELECT a.id AS assessment_id,
       a.entity_id,
       e.canonical_name AS entity_name,
       e.entity_type,
       a.spec_name,
       a.spec_version,
       a.score,
       a.band,
       a.coverage,
       a.components,
       a.fact_ids,
       a.facet_ids,
       a.rationale,
       a.computed_at
FROM assessments a
JOIN entities e ON e.id = a.entity_id
WHERE a.is_current
  AND e.merged_into IS NULL
  AND NOT e.is_hidden;
