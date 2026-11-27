"""Structured table ingestion (CSV/TSV/JSON/JSONL) into entities, facets, and facts (D52).

Registers each structured file in ``documents`` (sha256-idempotent, Invariant #5),
resolves every person, organization, program, event, and location through the
existing entity resolution pipeline (exact/alias/trigram + optional Jev), upserts
the typed ``entity_facets`` row, and emits matching graph ``relationships`` and
``facts`` so NetworkX analytics and assessments see one unified graph across
structured CRM exports and unstructured prose.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config, load_config
from .db import connect
from .extract.jev import SystemOneClient
from .extract.ontology import is_symmetric, stored_relation
from .facets import FacetBase, parse_facet, upsert_facet
from .graph_store import record_fact, upsert_relationship
from .resolve import add_alias, ensure_entity

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RelationRule:
    """Declarative rule mapping a table column into a graph relationship + fact."""

    column: str
    relation: str
    target_type: str
    direction: str = "person_to_target"  # or "target_to_person" (e.g. guardian PARENT_OF student)
    multi: bool = True
    offered_by_institution: bool = False  # if target_type == PROGRAM, also emit OFFERED_BY


@dataclass(frozen=True)
class ColumnMapping:
    """How a structured table maps onto a facet type and graph relations."""

    facet_type: str
    source_system: str = "csv"
    name_column: str = "name"
    first_name_column: str = "first_name"
    last_name_column: str = "last_name"
    record_id_column: str = "record_id"
    aliases_column: str = "aliases"
    facet_key_columns: tuple[str, ...] = ()
    field_map: dict[str, str] = field(default_factory=dict)
    relations: tuple[RelationRule, ...] = ()
    institution_name: str = "Pratt Institute"
    link_person_educated_at_institution: bool = False
    keep_unmapped_in_extra: bool = True


@dataclass(frozen=True)
class ExtractedEdge:
    """One graph edge derived from a structured row before DB persistence."""

    source_name: str
    source_type: str
    relation: str
    target_name: str
    target_type: str
    evidence: str


@dataclass(frozen=True)
class ParsedRecord:
    """One validated structured row ready to be resolved and persisted."""

    row_index: int
    record_key: str
    person_name: str
    aliases: tuple[str, ...]
    facet_type: str
    facet_key: str
    facet: FacetBase
    edges: tuple[ExtractedEdge, ...]


# ---------------------------------------------------------------------------
# Default mappings for the 5 Pratt person-profiling tracks
# ---------------------------------------------------------------------------

_COMMON_PROSPECT_FIELDS: dict[str, str] = {
    "funnel_stage": "funnel_stage",
    "stage": "funnel_stage",
    "target_entry_term": "target_entry_term",
    "entry_term": "target_entry_term",
    "primary_discipline": "primary_discipline",
    "discipline": "primary_discipline",
    "target_program_names": "target_program_names",
    "target_programs": "target_program_names",
    "target_program": "target_program_names",
    "touchpoint_count": "touchpoint_count",
    "touchpoints": "touchpoint_count",
    "last_touchpoint_date": "last_touchpoint_date",
    "inquiry_source": "inquiry_source",
    "source": "inquiry_source",
    "financial_aid_interest": "financial_aid_interest",
}

_COMMON_PROSPECT_RELATIONS: tuple[RelationRule, ...] = (
    RelationRule("target_program_names", "INTERESTED_IN", "PROGRAM", offered_by_institution=True),
    RelationRule("target_programs", "INTERESTED_IN", "PROGRAM", offered_by_institution=True),
    RelationRule("target_program", "INTERESTED_IN", "PROGRAM", offered_by_institution=True),
    RelationRule("attended_events", "PARTICIPATED_IN", "EVENT"),
    RelationRule("events", "PARTICIPATED_IN", "EVENT"),
    RelationRule("location", "LOCATED_IN", "PLACE", multi=False),
    RelationRule("city", "LOCATED_IN", "PLACE", multi=False),
)

DEFAULT_MAPPINGS: dict[str, ColumnMapping] = {
    "alumni_donor": ColumnMapping(
        facet_type="alumni_donor",
        source_system="alumni_csv",
        link_person_educated_at_institution=True,
        field_map={
            "graduation_years": "graduation_years",
            "grad_year": "graduation_years",
            "class_year": "graduation_years",
            "degrees": "degrees",
            "degree": "degrees",
            "program": "degrees",
            "school_department": "school_department",
            "department": "school_department",
            "career_seniority": "career_seniority",
            "seniority": "career_seniority",
            "industry": "industry",
            "giving_history_band": "giving_history_band",
            "giving_band": "giving_history_band",
            "lifetime_giving_usd": "lifetime_giving_usd",
            "lifetime_giving": "lifetime_giving_usd",
            "last_gift_year": "last_gift_year",
            "board_or_volunteer_roles": "board_or_volunteer_roles",
            "board_roles": "board_or_volunteer_roles",
            "wealth_signals": "wealth_signals",
        },
        relations=(
            RelationRule("degrees", "ENROLLED_IN", "PROGRAM", offered_by_institution=True),
            RelationRule("degree", "ENROLLED_IN", "PROGRAM", offered_by_institution=True),
            RelationRule("program", "ENROLLED_IN", "PROGRAM", offered_by_institution=True),
            RelationRule("employer", "WORKS_FOR", "ORG", multi=False),
            RelationRule("current_employer", "WORKS_FOR", "ORG", multi=False),
            RelationRule("leads_org", "LEADS", "ORG"),
            RelationRule("founded_org", "FOUNDED", "ORG"),
            RelationRule("board_or_volunteer_roles", "MEMBER_OF", "ORG"),
            RelationRule("board_roles", "MEMBER_OF", "ORG"),
            RelationRule("donated_to", "DONATED_TO", "ORG"),
            RelationRule("attended_events", "PARTICIPATED_IN", "EVENT"),
            RelationRule("location", "LOCATED_IN", "PLACE", multi=False),
            RelationRule("city", "LOCATED_IN", "PLACE", multi=False),
        ),
    ),
    "prospect_ug": ColumnMapping(
        facet_type="prospect_ug",
        source_system="prospect_ug_csv",
        facet_key_columns=("target_entry_term",),
        field_map={
            **_COMMON_PROSPECT_FIELDS,
            "high_school_name": "high_school_name",
            "high_school": "high_school_name",
            "expected_hs_grad_year": "expected_hs_grad_year",
            "hs_grad_year": "expected_hs_grad_year",
            "feeder_school_tier": "feeder_school_tier",
            "portfolio_status": "portfolio_status",
            "art_awards": "art_awards",
            "is_legacy": "is_legacy",
            "attended_pre_college": "attended_pre_college",
        },
        relations=(
            *_COMMON_PROSPECT_RELATIONS,
            RelationRule("high_school_name", "EDUCATED_AT", "ORG", multi=False),
            RelationRule("high_school", "EDUCATED_AT", "ORG", multi=False),
            RelationRule("legacy_parent", "PARENT_OF", "PERSON", direction="target_to_person"),
            RelationRule("guardian_names", "PARENT_OF", "PERSON", direction="target_to_person"),
        ),
    ),
    "prospect_grad": ColumnMapping(
        facet_type="prospect_grad",
        source_system="prospect_grad_csv",
        facet_key_columns=("target_entry_term",),
        field_map={
            **_COMMON_PROSPECT_FIELDS,
            "undergrad_institution": "undergrad_institution",
            "undergrad_school": "undergrad_institution",
            "undergrad_degree": "undergrad_degree",
            "undergrad_grad_year": "undergrad_grad_year",
            "years_work_experience": "years_work_experience",
            "current_role": "current_role",
            "current_employer": "current_employer",
            "employer": "current_employer",
            "motivation_type": "motivation_type",
            "exhibitions_or_publications": "exhibitions_or_publications",
            "fellowship_interest": "fellowship_interest",
        },
        relations=(
            *_COMMON_PROSPECT_RELATIONS,
            RelationRule("undergrad_institution", "EDUCATED_AT", "ORG", multi=False),
            RelationRule("undergrad_school", "EDUCATED_AT", "ORG", multi=False),
            RelationRule("current_employer", "WORKS_FOR", "ORG", multi=False),
            RelationRule("employer", "WORKS_FOR", "ORG", multi=False),
        ),
    ),
    "prospect_ce": ColumnMapping(
        facet_type="prospect_ce",
        source_system="prospect_ce_csv",
        facet_key_columns=("target_entry_term",),
        field_map={
            **_COMMON_PROSPECT_FIELDS,
            "current_role": "current_role",
            "current_employer": "current_employer",
            "employer": "current_employer",
            "industry": "industry",
            "goal_type": "goal_type",
            "format_preference": "format_preference",
            "employer_sponsor_signal": "employer_sponsor_signal",
            "prior_ce_courses": "prior_ce_courses",
            "metro_commuter": "metro_commuter",
        },
        relations=(
            *_COMMON_PROSPECT_RELATIONS,
            RelationRule("current_employer", "WORKS_FOR", "ORG", multi=False),
            RelationRule("employer", "WORKS_FOR", "ORG", multi=False),
            RelationRule("prior_ce_courses", "ENROLLED_IN", "PROGRAM", offered_by_institution=True),
        ),
    ),
    "prospect_hs_summer": ColumnMapping(
        facet_type="prospect_hs_summer",
        source_system="prospect_hs_summer_csv",
        facet_key_columns=("target_entry_term",),
        field_map={
            **_COMMON_PROSPECT_FIELDS,
            "current_grade_level": "current_grade_level",
            "grade": "current_grade_level",
            "high_school_name": "high_school_name",
            "high_school": "high_school_name",
            "guardian_names": "guardian_names",
            "guardian": "guardian_names",
            "format_preference": "format_preference",
            "prior_summer_sessions": "prior_summer_sessions",
            "scholarship_interest": "scholarship_interest",
        },
        relations=(
            *_COMMON_PROSPECT_RELATIONS,
            RelationRule("high_school_name", "EDUCATED_AT", "ORG", multi=False),
            RelationRule("high_school", "EDUCATED_AT", "ORG", multi=False),
            RelationRule("guardian_names", "PARENT_OF", "PERSON", direction="target_to_person"),
            RelationRule("guardian", "PARENT_OF", "PERSON", direction="target_to_person"),
            RelationRule(
                "prior_summer_sessions", "ENROLLED_IN", "PROGRAM", offered_by_institution=True
            ),
        ),
    ),
}


def get_default_mapping(facet_type: str, source_system: str | None = None) -> ColumnMapping:
    key = facet_type.strip().lower()
    if key not in DEFAULT_MAPPINGS:
        known = ", ".join(sorted(DEFAULT_MAPPINGS))
        raise ValueError(f"Unknown facet_type {facet_type!r} (expected one of: {known})")
    base = DEFAULT_MAPPINGS[key]
    if source_system:
        return ColumnMapping(
            facet_type=base.facet_type,
            source_system=source_system,
            name_column=base.name_column,
            first_name_column=base.first_name_column,
            last_name_column=base.last_name_column,
            record_id_column=base.record_id_column,
            aliases_column=base.aliases_column,
            facet_key_columns=base.facet_key_columns,
            field_map=dict(base.field_map),
            relations=base.relations,
            institution_name=base.institution_name,
            link_person_educated_at_institution=base.link_person_educated_at_institution,
            keep_unmapped_in_extra=base.keep_unmapped_in_extra,
        )
    return base


def load_mapping(path: str | Path) -> ColumnMapping:
    """Load a custom JSON mapping file, optionally extending a default facet mapping."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    facet_type = str(data["facet_type"]).strip().lower()
    base = DEFAULT_MAPPINGS.get(facet_type)
    field_map = dict(base.field_map) if (base and data.get("extend_defaults", True)) else {}
    field_map.update({str(k): str(v) for k, v in data.get("field_map", {}).items()})

    relations = list(base.relations) if (base and data.get("extend_defaults", True)) else []
    for raw_rule in data.get("relations", []):
        relations.append(
            RelationRule(
                column=str(raw_rule["column"]),
                relation=stored_relation(str(raw_rule["relation"])),
                target_type=str(raw_rule["target_type"]).upper(),
                direction=str(raw_rule.get("direction", "person_to_target")),
                multi=bool(raw_rule.get("multi", True)),
                offered_by_institution=bool(raw_rule.get("offered_by_institution", False)),
            )
        )

    return ColumnMapping(
        facet_type=facet_type,
        source_system=str(data.get("source_system", base.source_system if base else "csv")),
        name_column=str(data.get("name_column", base.name_column if base else "name")),
        first_name_column=str(
            data.get("first_name_column", base.first_name_column if base else "first_name")
        ),
        last_name_column=str(
            data.get("last_name_column", base.last_name_column if base else "last_name")
        ),
        record_id_column=str(
            data.get("record_id_column", base.record_id_column if base else "record_id")
        ),
        aliases_column=str(
            data.get("aliases_column", base.aliases_column if base else "aliases")
        ),
        facet_key_columns=tuple(
            data.get("facet_key_columns", base.facet_key_columns if base else ())
        ),
        field_map=field_map,
        relations=tuple(relations),
        institution_name=str(
            data.get("institution_name", base.institution_name if base else "Pratt Institute")
        ),
        link_person_educated_at_institution=bool(
            data.get(
                "link_person_educated_at_institution",
                base.link_person_educated_at_institution if base else False,
            )
        ),
        keep_unmapped_in_extra=bool(data.get("keep_unmapped_in_extra", True)),
    )


_PLACEHOLDER_VALUES = frozenset({"unknown", "none", "n/a", "na", "null", "-", "--"})


def _split_multi(value: Any, multi: bool) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(v).strip() for v in value if str(v).strip()]
    else:
        text = str(value).strip()
        if not text:
            return []
        items = [text] if not multi else [p.strip() for p in text.replace(";", "|").split("|") if p.strip()]
    return [item for item in items if item.lower() not in _PLACEHOLDER_VALUES]


def _ci_lookup(row: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower(): v for k, v in row.items() if k is not None}


def parse_structured_rows(
    rows: Iterable[Mapping[str, Any]],
    mapping: ColumnMapping,
) -> list[ParsedRecord]:
    """Pure parser: convert raw table dicts into typed facets and graph edges."""
    parsed: list[ParsedRecord] = []
    field_map_ci = {k.strip().lower(): v for k, v in mapping.field_map.items()}
    special_cols = {
        mapping.name_column.lower(),
        mapping.first_name_column.lower(),
        mapping.last_name_column.lower(),
        mapping.record_id_column.lower(),
        mapping.aliases_column.lower(),
    }
    relation_cols = {rule.column.lower() for rule in mapping.relations}

    for idx, raw_row in enumerate(rows, start=1):
        row = _ci_lookup(raw_row)
        person_name = str(row.get(mapping.name_column.lower()) or "").strip()
        if not person_name:
            first = str(row.get(mapping.first_name_column.lower()) or "").strip()
            last = str(row.get(mapping.last_name_column.lower()) or "").strip()
            person_name = f"{first} {last}".strip()
        if not person_name:
            log.warning("Skipping structured row %d: missing person name", idx)
            continue

        record_key = str(row.get(mapping.record_id_column.lower()) or f"row-{idx}").strip()
        aliases = tuple(_split_multi(row.get(mapping.aliases_column.lower()), multi=True))

        key_parts = [
            str(row.get(col.lower()) or "").strip()
            for col in mapping.facet_key_columns
        ]
        facet_key = ":".join(p for p in key_parts if p) or "default"

        facet_payload: dict[str, Any] = {}
        for col_ci, value in row.items():
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if col_ci in field_map_ci:
                target_field = field_map_ci[col_ci]
                if target_field not in facet_payload:
                    facet_payload[target_field] = value
            elif (
                mapping.keep_unmapped_in_extra
                and col_ci not in special_cols
                and col_ci not in relation_cols
            ):
                facet_payload[col_ci] = value

        facet = parse_facet(mapping.facet_type, facet_payload)

        edges: list[ExtractedEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()

        def _add_edge(
            src: str, src_t: str, rel: str, dst: str, dst_t: str, ev: str
        ) -> None:
            if not src or not dst or src.casefold() == dst.casefold():
                return
            rname = stored_relation(rel)
            key = (src.casefold(), rname, dst.casefold())
            if key in seen_edges:
                return
            seen_edges.add(key)
            edges.append(ExtractedEdge(src, src_t, rname, dst, dst_t, ev))

        if mapping.link_person_educated_at_institution and mapping.institution_name:
            _add_edge(
                person_name, "PERSON", "EDUCATED_AT", mapping.institution_name, "ORG",
                f"{mapping.source_system} record {record_key}: {mapping.facet_type} alumnus of {mapping.institution_name}",
            )

        for rule in mapping.relations:
            values = _split_multi(row.get(rule.column.lower()), multi=rule.multi)
            for target_val in values:
                ev = f"{mapping.source_system} record {record_key}: {rule.column}={target_val}"
                if rule.direction == "target_to_person":
                    _add_edge(
                        target_val, rule.target_type, rule.relation, person_name, "PERSON", ev
                    )
                else:
                    _add_edge(
                        person_name, "PERSON", rule.relation, target_val, rule.target_type, ev
                    )
                if (
                    rule.offered_by_institution
                    and rule.target_type == "PROGRAM"
                    and mapping.institution_name
                ):
                    _add_edge(
                        target_val, "PROGRAM", "OFFERED_BY", mapping.institution_name, "ORG",
                        f"{mapping.source_system} record {record_key}: program {target_val} offered by {mapping.institution_name}",
                    )

        parsed.append(
            ParsedRecord(
                row_index=idx,
                record_key=record_key,
                person_name=person_name,
                aliases=aliases,
                facet_type=mapping.facet_type,
                facet_key=facet_key,
                facet=facet,
                edges=tuple(edges),
            )
        )
    return parsed


def read_table_rows(path: str | Path) -> tuple[list[dict[str, Any]], str, str]:
    """Read CSV/TSV/JSON/JSONL file. Returns ``(rows, content_type, raw_text)``."""
    src = Path(path)
    raw_text = src.read_text(encoding="utf-8-sig", errors="replace")
    suffix = src.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        reader = csv.DictReader(raw_text.splitlines(), delimiter=delimiter)
        return [dict(r) for r in reader], suffix.lstrip("."), raw_text
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        return rows, "jsonl", raw_text
    if suffix == ".json":
        payload = json.loads(raw_text)
        if isinstance(payload, list):
            return [dict(r) for r in payload], "json", raw_text
        if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            return [dict(r) for r in payload["rows"]], "json", raw_text
        raise ValueError(f"JSON file {src} must contain a list of row objects or {{'rows': [...]}}")
    raise ValueError(f"Unsupported structured file suffix {suffix!r} (expected .csv/.tsv/.json/.jsonl)")


def _record_structured_fact(
    cur,
    relationship_id: int,
    document_id: int,
    statement: str,
    evidence: str,
    extractor: str,
) -> int:
    """Insert a structured fact unless an identical current fact already exists for this doc."""
    cur.execute(
        """
        SELECT id FROM facts
        WHERE relationship_id = %s AND document_id = %s AND statement = %s AND is_current
        LIMIT 1
        """,
        (relationship_id, document_id, statement),
    )
    row = cur.fetchone()
    if row:
        return int(row[0])
    return int(record_fact(cur, relationship_id, document_id, statement, evidence, extractor, 1.0))


def ingest_structured_file(
    path: str | Path,
    *,
    facet_type: str | None = None,
    mapping_path: str | Path | None = None,
    source_system: str | None = None,
    config: Config | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest a structured CSV/TSV/JSON/JSONL file into documents, entities, facets, and facts."""
    config = config or load_config()
    src = Path(path)
    if mapping_path:
        mapping = load_mapping(mapping_path)
        if source_system:
            mapping = ColumnMapping(**{**mapping.__dict__, "source_system": source_system})
    elif facet_type:
        mapping = get_default_mapping(facet_type, source_system=source_system)
    else:
        raise ValueError("Provide either facet_type or mapping_path")

    rows, content_type, raw_text = read_table_rows(src)
    records = parse_structured_rows(rows, mapping)
    checksum = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    doc_key = f"structured:{mapping.source_system}:{src.resolve()}"
    meta = {
        "source_system": mapping.source_system,
        "facet_type": mapping.facet_type,
        "row_count": len(records),
        "structured": True,
    }
    extractor = f"structured:{mapping.source_system}"
    client = SystemOneClient(config)
    jev_client = client if client.enabled else None
    embed_client = None
    if config.embeddings_enabled:
        from .embeddings import EmbeddingClient
        embed_client = EmbeddingClient(config)

    with connect(config) as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM documents WHERE checksum = %s LIMIT 1", (checksum,))
        existing_doc = cur.fetchone()
        if existing_doc and not force:
            log.info("Skipped %s (duplicate checksum; doc %s)", src.name, existing_doc[0])
            return {
                "document_id": int(existing_doc[0]),
                "skipped_duplicate": True,
                "records": 0,
                "facets_upserted": 0,
                "facts_recorded": 0,
            }
        if existing_doc:
            doc_id = int(existing_doc[0])
        else:
            cur.execute(
                """
                INSERT INTO documents
                    (doc_key, title, source_uri, content_type, raw_text, checksum, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (doc_key) DO UPDATE
                    SET raw_text = EXCLUDED.raw_text,
                        checksum = EXCLUDED.checksum,
                        metadata = EXCLUDED.metadata
                RETURNING id
                """,
                (
                    doc_key,
                    src.stem,
                    src.resolve().as_uri(),
                    content_type,
                    raw_text,
                    checksum,
                    json.dumps(meta),
                ),
            )
            doc_id = int(cur.fetchone()[0])

        facets_upserted = 0
        facts_recorded = 0
        entity_cache: dict[tuple[str, str], int] = {}

        def _resolve(name: str, etype: str) -> int:
            ckey = (name.casefold(), etype)
            if ckey in entity_cache:
                return entity_cache[ckey]
            eid = ensure_entity(
                cur, name, etype, client=jev_client, document_id=doc_id,
                embed_client=embed_client, embed_threshold=config.embed_candidate_threshold,
            )
            entity_cache[ckey] = eid
            return eid

        for rec in records:
            person_id = _resolve(rec.person_name, "PERSON")
            for alias in rec.aliases:
                add_alias(cur, person_id, alias, source=extractor)
            # Store external source record key in entity attributes without clobbering existing keys.
            cur.execute(
                """
                UPDATE entities
                SET attributes = jsonb_set(
                    COALESCE(attributes, '{}'::jsonb),
                    ARRAY['external_ids'],
                    COALESCE(attributes->'external_ids', '{}'::jsonb) || %s::jsonb,
                    TRUE
                )
                WHERE id = %s
                """,
                (json.dumps({mapping.source_system: rec.record_key}), person_id),
            )

            row_fact_ids: list[int] = []
            for edge in rec.edges:
                src_id = (
                    person_id
                    if edge.source_name.casefold() == rec.person_name.casefold()
                    and edge.source_type == "PERSON"
                    else _resolve(edge.source_name, edge.source_type)
                )
                dst_id = (
                    person_id
                    if edge.target_name.casefold() == rec.person_name.casefold()
                    and edge.target_type == "PERSON"
                    else _resolve(edge.target_name, edge.target_type)
                )
                if src_id == dst_id:
                    continue
                symmetric = is_symmetric(edge.relation)
                if symmetric and src_id > dst_id:
                    src_id, dst_id = dst_id, src_id
                rel_id = upsert_relationship(
                    cur, src_id, dst_id, edge.relation, is_directed=not symmetric
                )
                statement = (
                    f"{edge.source_name} {edge.relation.lower().replace('_', ' ')} "
                    f"{edge.target_name}"
                )
                fid = _record_structured_fact(
                    cur, rel_id, doc_id, statement, edge.evidence, extractor
                )
                row_fact_ids.append(fid)
                facts_recorded += 1

            upsert_facet(
                cur,
                person_id,
                rec.facet,
                facet_key=rec.facet_key,
                source_document_id=doc_id,
                source_record_key=rec.record_key,
                evidence_fact_ids=row_fact_ids,
                prefer_incoming=True,
            )
            facets_upserted += 1

    summary = {
        "document_id": doc_id,
        "skipped_duplicate": False,
        "records": len(records),
        "facets_upserted": facets_upserted,
        "facts_recorded": facts_recorded,
    }
    log.info("Structured ingest %s: %s", src.name, summary)
    return summary
