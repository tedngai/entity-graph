"""Pure unit tests for alumni donor & prospect scoring assessments (no DB)."""

from __future__ import annotations

import networkx as nx

from entity_graph.assessments import (
    ASSESSMENT_SPECS,
    EntityContext,
    FactRecord,
    GraphSignals,
    compute_graph_signals,
)
from entity_graph.facets import (
    AlumniDonorFacet,
    ProspectCEFacet,
    ProspectGradFacet,
    ProspectHSSummerFacet,
    ProspectUGFacet,
    StoredFacet,
)


def _sf(fid: int, eid: int, facet) -> StoredFacet:
    return StoredFacet(
        facet_id=fid,
        entity_id=eid,
        facet_type=facet.FACET_TYPE,
        facet_key="default",
        schema_version=facet.SCHEMA_VERSION,
        facet=facet,
    )


def test_donor_propensity_quadrants_and_warm_intro_path() -> None:
    # High capacity + high affinity -> priority_major
    major_ctx = EntityContext(
        entity_id=1,
        entity_name="Elena Vance",
        entity_type="PERSON",
        facts=(
            FactRecord(10, "out", "EDUCATED_AT", 99, "Pratt Institute", "ORG"),
            FactRecord(11, "out", "FOUNDED", 50, "Vance Studio", "ORG"),
            FactRecord(12, "out", "DONATED_TO", 99, "Pratt Institute", "ORG"),
            FactRecord(13, "out", "MEMBER_OF", 99, "Pratt Board of Trustees", "ORG"),
        ),
        facets=(
            _sf(100, 1, AlumniDonorFacet(
                graduation_years=[1998],
                degrees=["B.Arch"],
                career_seniority="founder",
                giving_history_band="major",
                lifetime_giving_usd=250_000.0,
                last_gift_year=2025,
                board_or_volunteer_roles=["Pratt Board of Trustees"],
                wealth_signals=["firm_founder"],
            )),
        ),
        as_of_year=2026,
    )
    prop = ASSESSMENT_SPECS["donor_propensity"].evaluate(major_ctx)
    assert prop is not None
    assert prop.band == "priority_major"
    assert prop.score >= 0.70
    assert 100 in prop.facet_ids
    assert 11 in prop.fact_ids

    # High capacity + low affinity -> cultivate_warm with intro path in rationale
    cultivate_ctx = EntityContext(
        entity_id=2,
        entity_name="Marcus Sterling",
        entity_type="PERSON",
        facts=(
            FactRecord(20, "out", "EDUCATED_AT", 99, "Pratt Institute", "ORG"),
            FactRecord(21, "out", "FOUNDED", 51, "Sterling Ventures", "ORG"),
            FactRecord(22, "out", "DONATED_TO", 52, "MoMA", "ORG"),
            FactRecord(23, "out", "INVESTED_IN", 53, "DesignTech Co", "ORG"),
        ),
        facets=(
            _sf(101, 2, AlumniDonorFacet(
                graduation_years=[2002],
                career_seniority="founder",
                giving_history_band="non_donor",
                wealth_signals=["startup_exit", "angel_investor"],
            )),
        ),
        graph_signals=GraphSignals(
            warm_intro_hops=2,
            warm_intro_path=("Marcus Sterling", "Architectural League", "Elena Vance"),
        ),
        as_of_year=2026,
    )
    prop2 = ASSESSMENT_SPECS["donor_propensity"].evaluate(cultivate_ctx)
    assert prop2 is not None
    assert prop2.band == "cultivate_warm"
    assert "Architectural League" in prop2.rationale


def test_thin_alumni_profile_reports_insufficient_evidence_for_capacity() -> None:
    thin_ctx = EntityContext(
        entity_id=3,
        entity_name="Alex Quiet",
        entity_type="PERSON",
        facts=(FactRecord(30, "out", "EDUCATED_AT", 99, "Pratt Institute", "ORG"),),
        facets=(_sf(102, 3, AlumniDonorFacet(graduation_years=[2019])),),
    )
    cap = ASSESSMENT_SPECS["donor_capacity"].evaluate(thin_ctx)
    assert cap is not None
    assert cap.band == "insufficient_evidence"
    assert cap.coverage == 0.0


def test_ug_prospect_gets_cross_facet_precollege_and_legacy_lift() -> None:
    base = EntityContext(
        entity_id=10,
        entity_name="Maya Vance",
        entity_type="PERSON",
        facts=(
            FactRecord(40, "out", "INTERESTED_IN", 200, "B.Arch", "PROGRAM"),
            FactRecord(41, "out", "PARTICIPATED_IN", 201, "National Portfolio Day", "EVENT"),
            FactRecord(42, "in", "PARENT_OF", 1, "Elena Vance", "PERSON"),
        ),
        facets=(
            _sf(200, 10, ProspectUGFacet(
                funnel_stage="applicant",
                target_program_names=["B.Arch"],
                high_school_name="LaGuardia High School",
                portfolio_status="reviewed_npd",
                art_awards=["Scholastic Gold Key"],
                touchpoint_count=6,
            )),
            _sf(201, 10, ProspectHSSummerFacet(
                funnel_stage="enrolled",
                prior_summer_sessions=["Pre-College Summer Architecture 2025"],
            )),
        ),
        graph_signals=GraphSignals(
            feeder_school_alumni_count=3,
            has_pratt_legacy_parent=True,
            legacy_parent_names=("Elena Vance",),
            attended_pre_college=True,
        ),
    )
    res = ASSESSMENT_SPECS["prospect_ug_likelihood"].evaluate(base)
    assert res is not None
    assert res.band == "high"
    assert res.score >= 0.80
    assert res.components["pre_college_pipeline"] == 0.2
    assert 201 in res.facet_ids  # cross-facet evidence cited!
    assert "Pratt Pre-College alum" in res.rationale
    assert "Elena Vance" in res.rationale


def test_grad_ce_and_hs_summer_scorers_and_lost_stage() -> None:
    grad_ctx = EntityContext(
        entity_id=11,
        entity_name="Devon Park",
        entity_type="PERSON",
        facts=(FactRecord(50, "out", "WORKS_FOR", 300, "Pentagram", "ORG"),),
        facets=(
            _sf(210, 11, ProspectGradFacet(
                funnel_stage="applicant",
                target_program_names=["MFA Communications Design"],
                undergrad_institution="RISD",
                years_work_experience=5,
                motivation_type="career_advancement",
                exhibitions_or_publications=["NY Art Book Fair"],
                touchpoint_count=5,
            )),
        ),
        graph_signals=GraphSignals(employer_pratt_alumni_count=2),
    )
    grad_res = ASSESSMENT_SPECS["prospect_grad_likelihood"].evaluate(grad_ctx)
    assert grad_res is not None and grad_res.band == "high"

    ce_ctx = EntityContext(
        entity_id=12,
        entity_name="Jordan Patel",
        entity_type="PERSON",
        facts=(FactRecord(60, "out", "ENROLLED_IN", 301, "Design Thinking Intensive", "PROGRAM"),),
        facets=(
            _sf(220, 12, ProspectCEFacet(
                funnel_stage="event_attendee",
                target_program_names=["SCPS UX Design Certificate"],
                goal_type="certificate",
                format_preference="evening",
                metro_commuter=True,
                employer_sponsor_signal=True,
                prior_ce_courses=["Design Thinking Intensive"],
                touchpoint_count=4,
            )),
        ),
        graph_signals=GraphSignals(employer_pratt_alumni_count=1),
    )
    ce_res = ASSESSMENT_SPECS["prospect_ce_likelihood"].evaluate(ce_ctx)
    assert ce_res is not None and ce_res.band == "high"

    hs_ctx = EntityContext(
        entity_id=13,
        entity_name="Chloe Lin",
        entity_type="PERSON",
        facts=(FactRecord(70, "in", "PARENT_OF", 14, "David Lin", "PERSON"),),
        facets=(
            _sf(230, 13, ProspectHSSummerFacet(
                funnel_stage="applicant",
                current_grade_level=11,
                high_school_name="LaGuardia High School",
                guardian_names=["David Lin"],
                format_preference="commuter",
                prior_summer_sessions=["Pre-College 2025"],
                touchpoint_count=5,
            )),
        ),
        graph_signals=GraphSignals(feeder_school_alumni_count=2),
    )
    hs_res = ASSESSMENT_SPECS["prospect_hs_summer_likelihood"].evaluate(hs_ctx)
    assert hs_res is not None and hs_res.band == "high"

    lost_ctx = EntityContext(
        entity_id=14,
        entity_name="Lost Lead",
        entity_type="PERSON",
        facets=(_sf(240, 14, ProspectUGFacet(funnel_stage="lost")),),
    )
    lost_res = ASSESSMENT_SPECS["prospect_ug_likelihood"].evaluate(lost_ctx)
    assert lost_res is not None and lost_res.band == "lost" and lost_res.score == 0.0


def test_compute_graph_signals_excludes_pratt_supernode_for_warm_intros() -> None:
    g = nx.MultiDiGraph()
    g.add_node(1, name="Elena Vance", type="PERSON")
    g.add_node(2, name="Marcus Sterling", type="PERSON")
    g.add_node(3, name="Maya Vance", type="PERSON")
    g.add_node(99, name="Pratt Institute", type="ORG")
    g.add_node(50, name="Architectural League", type="ORG")
    g.add_node(60, name="LaGuardia High School", type="ORG")
    # Both Elena and Marcus went to Pratt, AND both are members of Architectural League.
    g.add_edge(1, 99, key="EDUCATED_AT", relation="EDUCATED_AT")
    g.add_edge(2, 99, key="EDUCATED_AT", relation="EDUCATED_AT")
    g.add_edge(1, 50, key="MEMBER_OF", relation="MEMBER_OF")
    g.add_edge(2, 50, key="MEMBER_OF", relation="MEMBER_OF")
    g.add_edge(1, 60, key="EDUCATED_AT", relation="EDUCATED_AT")
    g.add_edge(3, 60, key="EDUCATED_AT", relation="EDUCATED_AT")
    g.add_edge(1, 3, key="PARENT_OF", relation="PARENT_OF")

    facts_by_entity = {
        1: [
            FactRecord(1, "out", "EDUCATED_AT", 99, "Pratt Institute", "ORG"),
            FactRecord(2, "out", "EDUCATED_AT", 60, "LaGuardia High School", "ORG"),
            FactRecord(3, "out", "MEMBER_OF", 50, "Architectural League", "ORG"),
            FactRecord(4, "out", "PARENT_OF", 3, "Maya Vance", "PERSON"),
        ],
        2: [
            FactRecord(5, "out", "EDUCATED_AT", 99, "Pratt Institute", "ORG"),
            FactRecord(6, "out", "MEMBER_OF", 50, "Architectural League", "ORG"),
        ],
        3: [
            FactRecord(7, "out", "EDUCATED_AT", 60, "LaGuardia High School", "ORG"),
            FactRecord(4, "in", "PARENT_OF", 1, "Elena Vance", "PERSON"),
        ],
    }
    facets_by_entity = {
        1: [_sf(1, 1, AlumniDonorFacet(giving_history_band="major"))],
        2: [_sf(2, 2, AlumniDonorFacet(giving_history_band="non_donor"))],
        3: [_sf(3, 3, ProspectUGFacet(funnel_stage="applicant"))],
    }

    marcus_sig = compute_graph_signals(
        g, 2, facts_by_entity=facts_by_entity, facets_by_entity=facets_by_entity
    )
    assert marcus_sig.warm_intro_hops == 2
    assert marcus_sig.warm_intro_path == ("Marcus Sterling", "Architectural League", "Elena Vance")
    assert "Pratt Institute" not in marcus_sig.warm_intro_path

    maya_sig = compute_graph_signals(
        g, 3, facts_by_entity=facts_by_entity, facets_by_entity=facets_by_entity
    )
    assert maya_sig.feeder_school_alumni_count == 1
    assert maya_sig.has_pratt_legacy_parent is True
    assert maya_sig.legacy_parent_names == ("Elena Vance",)

    # Sharing only a city via LOCATED_IN must NOT count as a warm intro even if untyped.
    g.add_node(4, name="Trevor Blake", type="PERSON")
    g.add_node(70, name="Brooklyn NY", type="MISC")
    g.add_edge(1, 70, key="LOCATED_IN", relation="LOCATED_IN")
    g.add_edge(4, 70, key="LOCATED_IN", relation="LOCATED_IN")
    facts_by_entity[4] = [FactRecord(8, "out", "LOCATED_IN", 70, "Brooklyn NY", "MISC")]
    facets_by_entity[4] = [_sf(4, 4, AlumniDonorFacet())]
    trevor_sig = compute_graph_signals(
        g, 4, facts_by_entity=facts_by_entity, facets_by_entity=facets_by_entity
    )
    assert trevor_sig.warm_intro_hops is None
    assert trevor_sig.warm_intro_path == ()
