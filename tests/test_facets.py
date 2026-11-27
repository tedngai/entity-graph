"""Pure unit tests for modular typed entity facets (no DB required)."""

from __future__ import annotations

import pytest

from entity_graph.facets import (
    FACET_REGISTRY,
    AlumniDonorFacet,
    ProspectCEFacet,
    ProspectGradFacet,
    ProspectHSSummerFacet,
    ProspectUGFacet,
    get_facet_class,
    parse_facet,
)


def test_registry_contains_all_five_v1_facets() -> None:
    assert set(FACET_REGISTRY) == {
        "alumni_donor",
        "prospect_ug",
        "prospect_grad",
        "prospect_ce",
        "prospect_hs_summer",
    }
    assert get_facet_class("ALUMNI_DONOR") is AlumniDonorFacet
    with pytest.raises(ValueError):
        get_facet_class("unknown_facet")


def test_alumni_donor_coercion_and_unknown_overflow_roundtrip() -> None:
    raw = {
        "graduation_years": "2004, 2008",
        "degrees": "B.Arch|MFA",
        "career_seniority": "C-Suite",
        "giving_history_band": "Leadership",
        "lifetime_giving_usd": "$125,000",
        "last_gift_year": "2025",
        "board_or_volunteer_roles": "Pratt Alumni Council; Brooklyn Museum Board",
        "wealth_signals": ["company_exit", "Company_Exit"],
        # Undeclared future field should survive in extra and serialize flat.
        "art_collector_focus": "contemporary sculpture",
    }
    facet = parse_facet("alumni_donor", raw)
    assert isinstance(facet, AlumniDonorFacet)
    assert facet.graduation_years == [2004, 2008]
    assert facet.degrees == ["B.Arch", "MFA"]
    assert facet.career_seniority == "c_suite"
    assert facet.giving_history_band == "leadership"
    assert facet.lifetime_giving_usd == 125000.0
    assert facet.last_gift_year == 2025
    assert facet.board_or_volunteer_roles == ["Pratt Alumni Council", "Brooklyn Museum Board"]
    assert facet.wealth_signals == ["company_exit"]
    assert facet.extra == {"art_collector_focus": "contemporary sculpture"}

    dumped = facet.to_dict()
    assert dumped["art_collector_focus"] == "contemporary sculpture"
    assert dumped["career_seniority"] == "c_suite"
    reloaded = AlumniDonorFacet.from_dict(dumped)
    assert reloaded == facet


def test_validation_rejects_bad_vocab_and_negative_amounts() -> None:
    with pytest.raises(ValueError):
        AlumniDonorFacet.from_dict({"career_seniority": "emperor"})
    with pytest.raises(ValueError):
        AlumniDonorFacet.from_dict({"lifetime_giving_usd": -50})
    with pytest.raises(ValueError):
        ProspectUGFacet.from_dict({"funnel_stage": "teleported"})
    with pytest.raises(ValueError):
        ProspectUGFacet.from_dict({"portfolio_status": "golden"})


def test_merge_preserves_lists_and_respects_precedence() -> None:
    crm = AlumniDonorFacet(
        graduation_years=[2005],
        degrees=["B.Arch"],
        career_seniority="partner_principal",
        giving_history_band="annual",
        wealth_signals=["design_firm_partner"],
        extra={"crm_tier": "A"},
    )
    text_derived = AlumniDonorFacet(
        graduation_years=[2005, 2009],
        degrees=["B.Arch", "M.Arch"],
        career_seniority="c_suite",
        wealth_signals=["donated_to:MoMA"],
        extra={"crm_tier": "B", "press_hit": "NYT"},
    )
    # prefer_incoming=False keeps authoritative CRM scalars while unioning lists/extras.
    enriched = crm.merge_with(text_derived, prefer_incoming=False)
    assert enriched.career_seniority == "partner_principal"
    assert enriched.giving_history_band == "annual"
    assert enriched.graduation_years == [2005, 2009]
    assert enriched.degrees == ["B.Arch", "M.Arch"]
    assert enriched.wealth_signals == ["design_firm_partner", "donated_to:MoMA"]
    assert enriched.extra == {"crm_tier": "A", "press_hit": "NYT"}

    # prefer_incoming=True lets fresher CRM imports update scalars.
    updated = crm.merge_with(text_derived, prefer_incoming=True)
    assert updated.career_seniority == "c_suite"
    assert updated.extra["crm_tier"] == "B"


def test_all_four_prospect_facets_parse_track_specific_fields() -> None:
    ug = ProspectUGFacet.from_dict({
        "funnel_stage": "applicant",
        "target_program_names": "B.Arch",
        "high_school_name": "LaGuardia High School",
        "expected_hs_grad_year": "2027",
        "portfolio_status": "reviewed_npd",
        "is_legacy": "yes",
        "attended_pre_college": "true",
        "touchpoint_count": "6",
    })
    assert ug.is_legacy is True
    assert ug.attended_pre_college is True
    assert ug.touchpoint_count == 6

    grad = ProspectGradFacet.from_dict({
        "funnel_stage": "event_attendee",
        "undergrad_institution": "Cooper Union",
        "years_work_experience": "4",
        "exhibitions_or_publications": "Printed Matter Book Fair",
        "fellowship_interest": "1",
    })
    assert grad.years_work_experience == 4
    assert grad.fellowship_interest is True

    ce = ProspectCEFacet.from_dict({
        "funnel_stage": "inquiry",
        "employer_sponsor_signal": "yes",
        "metro_commuter": "true",
        "prior_ce_courses": "Intro to Figma|UX Research",
    })
    assert ce.prior_ce_courses == ["Intro to Figma", "UX Research"]
    assert ce.employer_sponsor_signal is True

    hs = ProspectHSSummerFacet.from_dict({
        "funnel_stage": "applicant",
        "current_grade_level": "11",
        "guardian_names": "Elena Vance",
        "scholarship_interest": "no",
    })
    assert hs.current_grade_level == 11
    assert hs.guardian_names == ["Elena Vance"]
    assert hs.scholarship_interest is False
