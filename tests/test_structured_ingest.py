"""Pure unit tests for structured table ingestion and column mappings (no DB)."""

from __future__ import annotations

import json
from pathlib import Path

from entity_graph.facets import (
    AlumniDonorFacet,
    ProspectCEFacet,
    ProspectGradFacet,
    ProspectHSSummerFacet,
    ProspectUGFacet,
)
from entity_graph.structured_ingest import (
    get_default_mapping,
    load_mapping,
    parse_structured_rows,
    read_table_rows,
)


def test_parse_alumni_row_emits_facet_program_and_org_edges() -> None:
    mapping = get_default_mapping("alumni_donor", source_system="raisers_edge")
    rows = [
        {
            "record_id": "RE-1001",
            "first_name": "Elena",
            "last_name": "Vance",
            "aliases": "E. Vance|Elena Vance-Chen",
            "grad_year": "1998",
            "degrees": "B.Arch",
            "career_seniority": "founder",
            "employer": "Vance Studio Architects",
            "founded_org": "Vance Studio Architects",
            "board_roles": "Pratt Board of Trustees|Architectural League",
            "donated_to": "Pratt Institute|Brooklyn Museum",
            "giving_band": "major",
            "lifetime_giving_usd": "$250,000",
            "last_gift_year": "2026",
            "location": "Brooklyn, NY",
            "custom_tag": "architecture-vip",
        }
    ]
    records = parse_structured_rows(rows, mapping)
    assert len(records) == 1
    rec = records[0]
    assert rec.person_name == "Elena Vance"
    assert rec.record_key == "RE-1001"
    assert rec.aliases == ("E. Vance", "Elena Vance-Chen")
    assert isinstance(rec.facet, AlumniDonorFacet)
    assert rec.facet.graduation_years == [1998]
    assert rec.facet.lifetime_giving_usd == 250000.0
    assert rec.facet.extra["custom_tag"] == "architecture-vip"

    triples = {(e.source_name, e.relation, e.target_name, e.target_type) for e in rec.edges}
    assert ("Elena Vance", "EDUCATED_AT", "Pratt Institute", "ORG") in triples
    assert ("Elena Vance", "ENROLLED_IN", "B.Arch", "PROGRAM") in triples
    assert ("B.Arch", "OFFERED_BY", "Pratt Institute", "ORG") in triples
    assert ("Elena Vance", "FOUNDED", "Vance Studio Architects", "ORG") in triples
    assert ("Elena Vance", "DONATED_TO", "Brooklyn Museum", "ORG") in triples
    assert ("Elena Vance", "LOCATED_IN", "Brooklyn, NY", "PLACE") in triples


def test_parse_prospect_ug_reverses_parent_of_direction_and_sets_facet_key() -> None:
    mapping = get_default_mapping("prospect_ug", source_system="slate")
    rows = [
        {
            "record_id": "SL-201",
            "name": "Maya Vance",
            "funnel_stage": "applicant",
            "target_entry_term": "2027-Fall",
            "target_program": "B.Arch",
            "high_school": "LaGuardia High School",
            "portfolio_status": "reviewed_npd",
            "legacy_parent": "Elena Vance",
            "attended_events": "National Portfolio Day NYC|Pratt Fall Open House",
            "touchpoints": "7",
        }
    ]
    records = parse_structured_rows(rows, mapping)
    assert len(records) == 1
    rec = records[0]
    assert rec.facet_key == "2027-Fall"
    assert isinstance(rec.facet, ProspectUGFacet)
    assert rec.facet.touchpoint_count == 7
    triples = {(e.source_name, e.relation, e.target_name) for e in rec.edges}
    assert ("Elena Vance", "PARENT_OF", "Maya Vance") in triples
    assert ("Maya Vance", "INTERESTED_IN", "B.Arch") in triples
    assert ("Maya Vance", "EDUCATED_AT", "LaGuardia High School") in triples
    assert ("Maya Vance", "PARTICIPATED_IN", "National Portfolio Day NYC") in triples


def test_parse_grad_ce_and_hs_summer_tracks() -> None:
    grad = parse_structured_rows(
        [{
            "name": "Devon Park",
            "target_program": "MFA Communications Design",
            "undergrad_school": "RISD",
            "employer": "Pentagram",
            "years_work_experience": "5",
            "funnel_stage": "event_attendee",
        }],
        get_default_mapping("prospect_grad"),
    )
    assert isinstance(grad[0].facet, ProspectGradFacet)
    assert any(e.relation == "WORKS_FOR" and e.target_name == "Pentagram" for e in grad[0].edges)

    ce = parse_structured_rows(
        [{
            "name": "Jordan Patel",
            "target_program": "SCPS UX Design Certificate",
            "prior_ce_courses": "Design Thinking Intensive",
            "employer_sponsor_signal": "yes",
            "metro_commuter": "true",
        }],
        get_default_mapping("prospect_ce"),
    )
    assert isinstance(ce[0].facet, ProspectCEFacet)
    assert any(
        e.relation == "ENROLLED_IN" and e.target_name == "Design Thinking Intensive"
        for e in ce[0].edges
    )

    hs = parse_structured_rows(
        [{
            "name": "Chloe Lin",
            "target_program": "Pre-College Summer Architecture",
            "grade": "11",
            "guardian": "David Lin",
            "high_school": "Stuyvesant High School",
        }],
        get_default_mapping("prospect_hs_summer"),
    )
    assert isinstance(hs[0].facet, ProspectHSSummerFacet)
    assert any(
        e.source_name == "David Lin" and e.relation == "PARENT_OF" and e.target_name == "Chloe Lin"
        for e in hs[0].edges
    )


def test_custom_json_mapping_and_file_readers(tmp_path: Path) -> None:
    mapping_file = tmp_path / "slate_custom.json"
    mapping_file.write_text(
        json.dumps({
            "facet_type": "prospect_ug",
            "source_system": "slate_prod",
            "name_column": "Full Name",
            "record_id_column": "Slate Ref",
            "field_map": {"HS Name": "high_school_name", "Stage": "funnel_stage"},
            "relations": [
                {"column": "HS Name", "relation": "EDUCATED_AT", "target_type": "ORG", "multi": False}
            ],
        }),
        encoding="utf-8",
    )
    csv_file = tmp_path / "export.csv"
    csv_file.write_text(
        "Slate Ref,Full Name,HS Name,Stage\n"
        "S99,Samira Okafor,Brooklyn Tech,applicant\n",
        encoding="utf-8",
    )
    mapping = load_mapping(mapping_file)
    rows, ctype, _ = read_table_rows(csv_file)
    assert ctype == "csv"
    records = parse_structured_rows(rows, mapping)
    assert len(records) == 1
    assert records[0].person_name == "Samira Okafor"
    assert records[0].record_key == "S99"
    assert any(e.target_name == "Brooklyn Tech" for e in records[0].edges)
