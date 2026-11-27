"""Schema invariants for entity_facets and assessments (pure SQL checks, no DB)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SQL = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
MIGRATION_SQL = (ROOT / "db" / "migrations" / "007_facets_and_assessments.sql").read_text(
    encoding="utf-8"
)


def test_migration_007_defines_facets_assessments_and_views() -> None:
    for sql in (SCHEMA_SQL, MIGRATION_SQL):
        assert "CREATE TABLE IF NOT EXISTS entity_facets" in sql
        assert "CREATE TABLE IF NOT EXISTS assessments" in sql
        assert "CREATE OR REPLACE VIEW v_entity_facets" in sql
        assert "CREATE OR REPLACE VIEW v_entity_assessments" in sql
        assert "assessments_evidence_required" in sql
        assert "cardinality(fact_ids) > 0 OR cardinality(facet_ids) > 0" in sql
        assert "uq_entity_facets_current" in sql
        assert "uq_assessments_current" in sql


def test_views_exclude_merged_and_hidden_entities() -> None:
    for view_name in ("v_entity_facets", "v_entity_assessments"):
        section = MIGRATION_SQL.split(f"CREATE OR REPLACE VIEW {view_name}")[1]
        block = section.split(";")[0]
        assert "merged_into IS NULL" in block
        assert "NOT e.is_hidden" in block
        assert "is_current" in block
