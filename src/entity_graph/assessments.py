"""Evidence-backed scoring and likelihood assessments over entities, facets, and graph topology (D52).

Every assessment spec is a pure, versioned Python function returning an
``AssessmentResult`` in ``[0.0, 1.0]`` with:
  - ``band``: actionable plain-English tier (e.g. priority_major, cultivate_warm, high/medium/low)
  - ``coverage``: fraction of scoring signal groups observed (separates low score from thin data)
  - ``components``: transparent breakdown of every sub-score
  - ``fact_ids`` and ``facet_ids``: mandatory provenance (no ungrounded score is stored)
  - ``rationale``: plain-English summary, including NetworkX warm-intro paths and feeder counts
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .config import Config, load_config
from .db import connect
from .facets import (
    AlumniDonorFacet,
    ProspectCEFacet,
    ProspectFacetBase,
    ProspectGradFacet,
    ProspectHSSummerFacet,
    ProspectUGFacet,
    StoredFacet,
    get_entity_facets,
)
from .graph_store import load_graph

log = logging.getLogger(__name__)

_FUNNEL_SCORE: dict[str, float] = {
    "lost": 0.0,
    "cold_lead": 0.15,
    "inquiry": 0.35,
    "event_attendee": 0.55,
    "applicant": 0.78,
    "admitted": 0.90,
    "deposited": 0.96,
    "enrolled": 1.00,
}

_SENIORITY_SCORE: dict[str, float] = {
    "founder": 0.30,
    "c_suite": 0.28,
    "partner_principal": 0.24,
    "director": 0.16,
    "senior": 0.11,
    "mid": 0.06,
    "early": 0.03,
}

_GIVING_BAND_CAPACITY: dict[str, float] = {
    "major": 0.30,
    "leadership": 0.22,
    "annual": 0.12,
    "lapsed": 0.08,
    "non_donor": 0.0,
    "unknown": 0.0,
}

_GIVING_BAND_AFFINITY: dict[str, float] = {
    "major": 0.24,
    "leadership": 0.20,
    "annual": 0.16,
    "lapsed": 0.08,
    "non_donor": 0.02,
    "unknown": 0.0,
}

_PORTFOLIO_SCORE: dict[str, float] = {
    "submitted": 0.20,
    "reviewed_npd": 0.16,
    "in_progress": 0.08,
    "none": 0.0,
}


@dataclass(frozen=True)
class FactRecord:
    """One current graph fact incident on an entity."""

    fact_id: int
    direction: str  # "out" (entity -> other) or "in" (other -> entity)
    relation: str
    other_id: int
    other_name: str
    other_type: str | None
    statement: str = ""
    evidence_text: str = ""


@dataclass(frozen=True)
class GraphSignals:
    """NetworkX-derived relational signals for one entity."""

    feeder_school_alumni_count: int = 0
    feeder_school_names: tuple[str, ...] = ()
    employer_pratt_alumni_count: int = 0
    employer_names: tuple[str, ...] = ()
    warm_intro_hops: int | None = None
    warm_intro_path: tuple[str, ...] = ()
    has_pratt_legacy_parent: bool = False
    legacy_parent_names: tuple[str, ...] = ()
    has_pratt_child: bool = False
    attended_pre_college: bool = False


@dataclass(frozen=True)
class EntityContext:
    """Everything a pure AssessmentSpec needs to score an entity."""

    entity_id: int
    entity_name: str
    entity_type: str | None
    facts: tuple[FactRecord, ...] = ()
    facets: tuple[StoredFacet, ...] = ()
    graph_signals: GraphSignals = field(default_factory=GraphSignals)
    as_of_year: int = field(default_factory=lambda: date.today().year)
    institution_aliases: tuple[str, ...] = ("Pratt Institute", "Pratt")

    def facets_of(self, facet_type: str) -> list[StoredFacet]:
        return [sf for sf in self.facets if sf.facet_type == facet_type]

    def out_facts(self, *relations: str) -> list[FactRecord]:
        rels = {r.upper() for r in relations}
        return [f for f in self.facts if f.direction == "out" and f.relation in rels]

    def in_facts(self, *relations: str) -> list[FactRecord]:
        rels = {r.upper() for r in relations}
        return [f for f in self.facts if f.direction == "in" and f.relation in rels]

    def is_institution(self, name: str) -> bool:
        low = name.strip().lower()
        return any(alias.lower() in low for alias in self.institution_aliases)


@dataclass(frozen=True)
class AssessmentResult:
    """Structured, auditable output of one AssessmentSpec."""

    spec_name: str
    spec_version: str
    score: float
    band: str
    coverage: float
    components: dict[str, float]
    fact_ids: tuple[int, ...]
    facet_ids: tuple[int, ...]
    rationale: str


@dataclass(frozen=True)
class AssessmentSpec:
    """Named, versioned scoring rubric."""

    name: str
    version: str
    description: str
    evaluate: Callable[[EntityContext], AssessmentResult | None]


def _clamp01(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _evidence_ids(
    facts: Iterable[FactRecord], facets: Iterable[StoredFacet]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    fids = sorted({f.fact_id for f in facts} | {
        fid for sf in facets for fid in sf.evidence_fact_ids
    })
    sids = sorted({sf.facet_id for sf in facets})
    return tuple(fids), tuple(sids)


def _band_three_tier(score: float, coverage: float, *, high: float = 0.70, med: float = 0.42) -> str:
    if coverage < 0.25:
        return "insufficient_evidence"
    if score >= high:
        return "high"
    if score >= med:
        return "medium"
    return "low"


def _is_pratt_alumni_context(ctx: EntityContext) -> bool:
    if ctx.facets_of("alumni_donor"):
        return True
    return any(
        ctx.is_institution(f.other_name)
        for f in ctx.out_facts("EDUCATED_AT")
    )


# ---------------------------------------------------------------------------
# Family A — Alumni Donor Assessments (v1.0)
# ---------------------------------------------------------------------------

def _score_donor_capacity(ctx: EntityContext) -> AssessmentResult | None:
    if not _is_pratt_alumni_context(ctx):
        return None
    alumni_facets = ctx.facets_of("alumni_donor")
    facet = alumni_facets[0].facet if alumni_facets else None
    assert facet is None or isinstance(facet, AlumniDonorFacet)

    used_facts: list[FactRecord] = []
    reasons: list[str] = []
    observed_groups = 0

    # 1. Seniority & executive leadership (max 0.30)
    seniority_pts = 0.0
    if facet and facet.career_seniority:
        seniority_pts = max(seniority_pts, _SENIORITY_SCORE.get(facet.career_seniority, 0.0))
        reasons.append(f"seniority={facet.career_seniority}")
    founded = ctx.out_facts("FOUNDED")
    leads = ctx.out_facts("LEADS")
    if founded:
        seniority_pts = max(seniority_pts, 0.30)
        used_facts.extend(founded)
        reasons.append(f"founded {', '.join(f.other_name for f in founded[:2])}")
    if leads:
        seniority_pts = max(seniority_pts, 0.28)
        used_facts.extend(leads)
        reasons.append(f"leads {', '.join(f.other_name for f in leads[:2])}")
    works_for = ctx.out_facts("WORKS_FOR")
    if works_for and seniority_pts == 0.0:
        seniority_pts = 0.06
        used_facts.extend(works_for)
    if seniority_pts > 0 or (facet and facet.career_seniority):
        observed_groups += 1

    # 2. Giving history / capacity band (max 0.30)
    giving_pts = 0.0
    has_giving_signal = False
    if facet and facet.lifetime_giving_usd is not None:
        has_giving_signal = True
        amt = facet.lifetime_giving_usd
        if amt >= 100_000:
            giving_pts = 0.30
        elif amt >= 25_000:
            giving_pts = 0.24
        elif amt >= 5_000:
            giving_pts = 0.16
        elif amt > 0:
            giving_pts = 0.08
        reasons.append(f"lifetime giving ${amt:,.0f}")
    if facet and facet.giving_history_band and facet.giving_history_band != "unknown":
        has_giving_signal = True
        giving_pts = max(giving_pts, _GIVING_BAND_CAPACITY.get(facet.giving_history_band, 0.0))
        if facet.lifetime_giving_usd is None:
            reasons.append(f"giving band={facet.giving_history_band}")
    if has_giving_signal:
        observed_groups += 1

    # 3. External philanthropy & board leadership (max 0.20)
    board_pts = 0.0
    donated = ctx.out_facts("DONATED_TO")
    external_donated = [f for f in donated if not ctx.is_institution(f.other_name)]
    members = ctx.out_facts("MEMBER_OF")
    board_count = len(members) + (len(facet.board_or_volunteer_roles) if facet else 0)
    if external_donated:
        board_pts += min(0.12, 0.08 * len(external_donated))
        used_facts.extend(external_donated)
        reasons.append(
            f"external philanthropy ({', '.join(f.other_name for f in external_donated[:2])})"
        )
    if board_count:
        board_pts += min(0.12, 0.06 * board_count)
        used_facts.extend(members)
        reasons.append(f"{board_count} board/governance role(s)")
    board_pts = min(0.20, board_pts)
    if board_pts > 0:
        observed_groups += 1

    # 4. Wealth & investment signals (max 0.20)
    wealth_pts = 0.0
    invested = ctx.out_facts("INVESTED_IN")
    wealth_signals = list(facet.wealth_signals) if facet else []
    if invested:
        wealth_pts += min(0.14, 0.10 * len(invested))
        used_facts.extend(invested)
        reasons.append(f"invested in {len(invested)} org(s)")
    if wealth_signals:
        wealth_pts += min(0.14, 0.07 * len(wealth_signals))
        reasons.append(f"{len(wealth_signals)} wealth signal(s)")
    wealth_pts = min(0.20, wealth_pts)
    if wealth_pts > 0:
        observed_groups += 1

    # Always include Pratt education facts so alumni with thin profiles still cite evidence.
    edu_facts = ctx.out_facts("EDUCATED_AT", "ENROLLED_IN")
    used_facts.extend(edu_facts)

    fact_ids, facet_ids = _evidence_ids(used_facts, alumni_facets)
    if not fact_ids and not facet_ids:
        return None

    score = _clamp01(seniority_pts + giving_pts + board_pts + wealth_pts)
    coverage = _clamp01(observed_groups / 4.0)
    band = _band_three_tier(score, coverage, high=0.60, med=0.35)
    components = {
        "seniority_leadership": round(seniority_pts, 4),
        "giving_history": round(giving_pts, 4),
        "philanthropy_and_boards": round(board_pts, 4),
        "wealth_and_investment": round(wealth_pts, 4),
    }
    rationale = "; ".join(reasons) if reasons else "Pratt alumnus with limited capacity signals"
    return AssessmentResult(
        spec_name="donor_capacity",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components=components,
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale=rationale,
    )


def _score_donor_affinity(ctx: EntityContext) -> AssessmentResult | None:
    if not _is_pratt_alumni_context(ctx):
        return None
    alumni_facets = ctx.facets_of("alumni_donor")
    facet = alumni_facets[0].facet if alumni_facets else None
    assert facet is None or isinstance(facet, AlumniDonorFacet)

    used_facts: list[FactRecord] = []
    reasons: list[str] = []
    observed_groups = 0

    # 1. Pratt academic credential (max 0.20)
    cred_pts = 0.0
    edu_facts = [f for f in ctx.out_facts("EDUCATED_AT") if ctx.is_institution(f.other_name)]
    prog_facts = ctx.out_facts("ENROLLED_IN")
    if edu_facts or prog_facts or (facet and (facet.degrees or facet.graduation_years)):
        observed_groups += 1
        cred_pts = 0.14
        used_facts.extend(edu_facts)
        used_facts.extend(prog_facts)
        if facet and (len(facet.degrees) >= 2 or len(facet.graduation_years) >= 2):
            cred_pts = 0.20
            reasons.append("multi-degree Pratt alumnus")
        else:
            reasons.append("Pratt alumnus")

    # 2. Pratt giving & recency (max 0.30)
    giving_pts = 0.0
    pratt_gifts = [f for f in ctx.out_facts("DONATED_TO") if ctx.is_institution(f.other_name)]
    has_giving = bool(pratt_gifts) or (
        facet is not None
        and (
            (facet.giving_history_band and facet.giving_history_band != "unknown")
            or facet.last_gift_year is not None
        )
    )
    if has_giving:
        observed_groups += 1
        if pratt_gifts:
            giving_pts = max(giving_pts, 0.18)
            used_facts.extend(pratt_gifts)
        if facet and facet.giving_history_band:
            giving_pts = max(giving_pts, _GIVING_BAND_AFFINITY.get(facet.giving_history_band, 0.0))
        if facet and facet.last_gift_year is not None:
            age = max(0, ctx.as_of_year - facet.last_gift_year)
            if age <= 2:
                giving_pts = min(0.30, giving_pts + 0.08)
                reasons.append(f"recent Pratt gift ({facet.last_gift_year})")
            elif age <= 5:
                giving_pts = min(0.30, giving_pts + 0.04)
                reasons.append(f"Pratt gift in {facet.last_gift_year}")
            else:
                reasons.append(f"lapsed Pratt gift ({facet.last_gift_year})")
        elif pratt_gifts:
            reasons.append("attested gift to Pratt")

    # 3. Pratt service & event engagement (max 0.25)
    engage_pts = 0.0
    pratt_boards = [
        f for f in ctx.out_facts("MEMBER_OF") if ctx.is_institution(f.other_name)
    ]
    pratt_role_strings = [
        r for r in (facet.board_or_volunteer_roles if facet else [])
        if ctx.is_institution(r) or "alumni" in r.lower()
    ]
    events = ctx.out_facts("PARTICIPATED_IN")
    if pratt_boards or pratt_role_strings:
        engage_pts += 0.18
        used_facts.extend(pratt_boards)
        reasons.append("Pratt board/volunteer service")
    if events:
        engage_pts += min(0.12, 0.06 * len(events))
        used_facts.extend(events)
        reasons.append(f"attended {len(events)} event(s)")
    engage_pts = min(0.25, engage_pts)
    if engage_pts > 0:
        observed_groups += 1

    # 4. Family legacy & warm-intro network proximity (max 0.25)
    net_pts = 0.0
    parent_out = ctx.out_facts("PARENT_OF")
    if ctx.graph_signals.has_pratt_child:
        net_pts += 0.15
        used_facts.extend(parent_out)
        reasons.append("parent of Pratt student/prospect")
    hops = ctx.graph_signals.warm_intro_hops
    if hops is not None:
        if hops == 1:
            net_pts += 0.15
        elif hops == 2:
            net_pts += 0.12
        elif hops == 3:
            net_pts += 0.07
        if ctx.graph_signals.warm_intro_path:
            reasons.append(f"warm-intro path ({hops} hops): {' -> '.join(ctx.graph_signals.warm_intro_path)}")
    net_pts = min(0.25, net_pts)
    if net_pts > 0:
        observed_groups += 1

    fact_ids, facet_ids = _evidence_ids(used_facts, alumni_facets)
    if not fact_ids and not facet_ids:
        return None

    score = _clamp01(cred_pts + giving_pts + engage_pts + net_pts)
    coverage = _clamp01(observed_groups / 4.0)
    band = _band_three_tier(score, coverage, high=0.60, med=0.35)
    components = {
        "pratt_credential": round(cred_pts, 4),
        "giving_and_recency": round(giving_pts, 4),
        "service_and_events": round(engage_pts, 4),
        "network_and_legacy": round(net_pts, 4),
    }
    return AssessmentResult(
        spec_name="donor_affinity",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components=components,
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale="; ".join(reasons) if reasons else "Pratt alumnus with limited affinity signals",
    )


def _score_donor_propensity(ctx: EntityContext) -> AssessmentResult | None:
    cap = _score_donor_capacity(ctx)
    aff = _score_donor_affinity(ctx)
    if cap is None or aff is None:
        return None
    score = _clamp01(0.50 * cap.score + 0.50 * aff.score)
    coverage = _clamp01(0.50 * cap.coverage + 0.50 * aff.coverage)
    if cap.coverage < 0.25 and aff.coverage < 0.25:
        band = "insufficient_evidence"
    elif cap.score >= 0.55 and aff.score >= 0.50:
        band = "priority_major"
    elif cap.score >= 0.55 and aff.score < 0.50:
        band = "cultivate_warm"
    elif cap.score < 0.55 and aff.score >= 0.50:
        band = "annual_advocate"
    else:
        band = "monitor"

    fact_ids = tuple(sorted({*cap.fact_ids, *aff.fact_ids}))
    facet_ids = tuple(sorted({*cap.facet_ids, *aff.facet_ids}))
    parts = [f"capacity={cap.score:.2f} ({cap.band})", f"affinity={aff.score:.2f} ({aff.band})"]
    if band == "cultivate_warm" and ctx.graph_signals.warm_intro_path:
        parts.append(f"suggested intro: {' -> '.join(ctx.graph_signals.warm_intro_path)}")
    return AssessmentResult(
        spec_name="donor_propensity",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components={"donor_capacity": cap.score, "donor_affinity": aff.score},
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale="; ".join(parts),
    )


# ---------------------------------------------------------------------------
# Family B — Prospective Student Likelihood Assessments (v1.0, 4 tracks)
# ---------------------------------------------------------------------------

def _shared_prospect_engagement(
    ctx: EntityContext, facet: ProspectFacetBase
) -> tuple[float, list[FactRecord], list[str], bool]:
    """Common engagement component (max 0.35) shared by all 4 prospect tracks."""
    used: list[FactRecord] = []
    reasons: list[str] = []
    stage_norm = _FUNNEL_SCORE.get(facet.funnel_stage, 0.20)
    pts = 0.22 * stage_norm
    reasons.append(f"stage={facet.funnel_stage}")

    if facet.touchpoint_count > 0:
        pts += min(0.06, 0.012 * facet.touchpoint_count)
        reasons.append(f"{facet.touchpoint_count} touchpoint(s)")

    events = ctx.out_facts("PARTICIPATED_IN")
    if events:
        pts += min(0.05, 0.025 * len(events))
        used.extend(events)
        reasons.append(f"{len(events)} event(s) attended")

    interested = ctx.out_facts("INTERESTED_IN")
    if interested or facet.target_program_names:
        pts += 0.03
        used.extend(interested)
        prog_list = facet.target_program_names or [f.other_name for f in interested]
        reasons.append(f"target={', '.join(prog_list[:2])}")

    observed = bool(
        facet.funnel_stage != "cold_lead" or facet.touchpoint_count or events or interested
    )
    return min(0.35, pts), used, reasons, observed


def _score_prospect_ug(ctx: EntityContext) -> AssessmentResult | None:
    sfs = ctx.facets_of("prospect_ug")
    if not sfs:
        return None
    facet = sfs[0].facet
    assert isinstance(facet, ProspectUGFacet)

    eng_pts, used_facts, reasons, eng_obs = _shared_prospect_engagement(ctx, facet)
    observed = 1 if eng_obs else 0

    # 2. Portfolio & art awards (max 0.25)
    port_pts = 0.0
    if facet.portfolio_status:
        port_pts += _PORTFOLIO_SCORE.get(facet.portfolio_status, 0.0)
        reasons.append(f"portfolio={facet.portfolio_status}")
    if facet.art_awards:
        port_pts += min(0.07, 0.04 * len(facet.art_awards))
        reasons.append(f"{len(facet.art_awards)} art award(s)")
    port_pts = min(0.25, port_pts)
    if facet.portfolio_status or facet.art_awards:
        observed += 1

    # 3. Pre-college pipeline (max 0.20)
    pre_pts = 0.0
    has_pre = bool(facet.attended_pre_college or ctx.graph_signals.attended_pre_college)
    if has_pre:
        pre_pts = 0.20
        reasons.append("Pratt Pre-College alum")
        observed += 1
    elif facet.attended_pre_college is False:
        observed += 1

    # 4. Feeder high school & legacy network (max 0.20)
    net_pts = 0.0
    has_net = False
    hs_facts = ctx.out_facts("EDUCATED_AT")
    if hs_facts:
        used_facts.extend(hs_facts)
    if facet.feeder_school_tier == "tier_1_art_magnet" or ctx.graph_signals.feeder_school_alumni_count >= 2:
        net_pts += 0.12
        has_net = True
        reasons.append(
            f"feeder HS ({ctx.graph_signals.feeder_school_alumni_count} Pratt alumni/peers)"
            if ctx.graph_signals.feeder_school_alumni_count
            else "tier-1 art feeder HS"
        )
    elif facet.feeder_school_tier == "tier_2_regular_feeder" or ctx.graph_signals.feeder_school_alumni_count == 1:
        net_pts += 0.07
        has_net = True
        reasons.append("feeder HS connection")
    elif facet.high_school_name or hs_facts:
        has_net = True

    is_legacy = bool(facet.is_legacy or ctx.graph_signals.has_pratt_legacy_parent)
    if is_legacy:
        net_pts += 0.08
        has_net = True
        used_facts.extend(ctx.in_facts("PARENT_OF"))
        if ctx.graph_signals.legacy_parent_names:
            reasons.append(f"Pratt legacy ({', '.join(ctx.graph_signals.legacy_parent_names)})")
        else:
            reasons.append("Pratt legacy")
    net_pts = min(0.20, net_pts)
    if has_net:
        observed += 1

    fact_ids, facet_ids = _evidence_ids(used_facts, [*sfs, *ctx.facets_of("prospect_hs_summer")])
    if not fact_ids and not facet_ids:
        return None

    score = 0.0 if facet.funnel_stage == "lost" else _clamp01(eng_pts + port_pts + pre_pts + net_pts)
    coverage = _clamp01(observed / 4.0)
    band = "lost" if facet.funnel_stage == "lost" else _band_three_tier(score, coverage)
    return AssessmentResult(
        spec_name="prospect_ug_likelihood",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components={
            "funnel_and_engagement": round(eng_pts, 4),
            "portfolio_and_awards": round(port_pts, 4),
            "pre_college_pipeline": round(pre_pts, 4),
            "feeder_and_legacy": round(net_pts, 4),
        },
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale="; ".join(reasons),
    )


def _score_prospect_grad(ctx: EntityContext) -> AssessmentResult | None:
    sfs = ctx.facets_of("prospect_grad")
    if not sfs:
        return None
    facet = sfs[0].facet
    assert isinstance(facet, ProspectGradFacet)

    eng_pts, used_facts, reasons, eng_obs = _shared_prospect_engagement(ctx, facet)
    observed = 1 if eng_obs else 0

    # 2. Academic & creative credentials (max 0.25)
    acad_pts = 0.0
    edu_facts = ctx.out_facts("EDUCATED_AT")
    if edu_facts:
        used_facts.extend(edu_facts)
    if facet.undergrad_institution or facet.undergrad_degree or edu_facts:
        acad_pts += 0.13
        if facet.undergrad_institution:
            reasons.append(f"undergrad={facet.undergrad_institution}")
    if facet.exhibitions_or_publications:
        acad_pts += min(0.12, 0.06 * len(facet.exhibitions_or_publications))
        reasons.append(f"{len(facet.exhibitions_or_publications)} exhibition/publication(s)")
    acad_pts = min(0.25, acad_pts)
    if acad_pts > 0:
        observed += 1

    # 3. Professional readiness & motivation (max 0.20)
    prof_pts = 0.0
    if facet.years_work_experience is not None:
        yrs = facet.years_work_experience
        if 2 <= yrs <= 10:
            prof_pts += 0.12
        elif yrs > 0:
            prof_pts += 0.07
        reasons.append(f"{yrs} yrs work exp")
    if facet.motivation_type:
        prof_pts += 0.05
        reasons.append(f"motivation={facet.motivation_type}")
    if facet.fellowship_interest:
        prof_pts += 0.03
    prof_pts = min(0.20, prof_pts)
    if prof_pts > 0:
        observed += 1

    # 4. Pratt network proximity (employer/school alumni cluster) (max 0.20)
    net_pts = 0.0
    work_facts = ctx.out_facts("WORKS_FOR")
    if work_facts:
        used_facts.extend(work_facts)
    emp_alums = ctx.graph_signals.employer_pratt_alumni_count
    school_alums = ctx.graph_signals.feeder_school_alumni_count
    if emp_alums > 0:
        net_pts += min(0.12, 0.06 * emp_alums)
        reasons.append(f"{emp_alums} Pratt alumni at employer")
    if school_alums > 0:
        net_pts += min(0.08, 0.04 * school_alums)
        reasons.append(f"{school_alums} Pratt peer(s) from undergrad")
    if ctx.graph_signals.warm_intro_hops is not None and ctx.graph_signals.warm_intro_hops <= 3:
        net_pts += 0.05
    net_pts = min(0.20, net_pts)
    if net_pts > 0 or work_facts:
        observed += 1

    fact_ids, facet_ids = _evidence_ids(used_facts, sfs)
    if not fact_ids and not facet_ids:
        return None

    score = 0.0 if facet.funnel_stage == "lost" else _clamp01(eng_pts + acad_pts + prof_pts + net_pts)
    coverage = _clamp01(observed / 4.0)
    band = "lost" if facet.funnel_stage == "lost" else _band_three_tier(score, coverage)
    return AssessmentResult(
        spec_name="prospect_grad_likelihood",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components={
            "funnel_and_engagement": round(eng_pts, 4),
            "academic_and_creative": round(acad_pts, 4),
            "professional_readiness": round(prof_pts, 4),
            "pratt_network": round(net_pts, 4),
        },
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale="; ".join(reasons),
    )


def _score_prospect_ce(ctx: EntityContext) -> AssessmentResult | None:
    sfs = ctx.facets_of("prospect_ce")
    if not sfs:
        return None
    facet = sfs[0].facet
    assert isinstance(facet, ProspectCEFacet)

    eng_pts, used_facts, reasons, eng_obs = _shared_prospect_engagement(ctx, facet)
    observed = 1 if eng_obs else 0

    # 2. Repeat CE courses & goal clarity (max 0.25)
    hist_pts = 0.0
    prior_facts = ctx.out_facts("ENROLLED_IN")
    if prior_facts:
        used_facts.extend(prior_facts)
    prior_count = max(len(facet.prior_ce_courses), len(prior_facts))
    if prior_count > 0:
        hist_pts += min(0.17, 0.11 + 0.06 * (prior_count - 1))
        reasons.append(f"{prior_count} prior CE course(s)")
    if facet.goal_type:
        goal_low = facet.goal_type.lower()
        hist_pts += 0.08 if goal_low in {"certificate", "career_switch", "skill_upgrade"} else 0.04
        reasons.append(f"goal={facet.goal_type}")
    hist_pts = min(0.25, hist_pts)
    if prior_count > 0 or facet.goal_type:
        observed += 1

    # 3. Format & commuter accessibility (max 0.20)
    fit_pts = 0.0
    if facet.metro_commuter:
        fit_pts += 0.10
        reasons.append("NYC metro commuter")
    if facet.format_preference:
        fit_pts += 0.10
        reasons.append(f"format={facet.format_preference}")
    fit_pts = min(0.20, fit_pts)
    if facet.metro_commuter is not None or facet.format_preference:
        observed += 1

    # 4. Employer sponsorship & Pratt alumni cluster (max 0.20)
    emp_pts = 0.0
    work_facts = ctx.out_facts("WORKS_FOR")
    if work_facts:
        used_facts.extend(work_facts)
    if facet.employer_sponsor_signal:
        emp_pts += 0.12
        reasons.append("employer sponsorship signal")
    emp_alums = ctx.graph_signals.employer_pratt_alumni_count
    if emp_alums > 0:
        emp_pts += min(0.10, 0.05 * emp_alums)
        reasons.append(f"{emp_alums} Pratt alumni at employer")
    emp_pts = min(0.20, emp_pts)
    if facet.employer_sponsor_signal is not None or emp_alums > 0 or work_facts:
        observed += 1

    fact_ids, facet_ids = _evidence_ids(used_facts, sfs)
    if not fact_ids and not facet_ids:
        return None

    score = 0.0 if facet.funnel_stage == "lost" else _clamp01(eng_pts + hist_pts + fit_pts + emp_pts)
    coverage = _clamp01(observed / 4.0)
    band = "lost" if facet.funnel_stage == "lost" else _band_three_tier(score, coverage)
    return AssessmentResult(
        spec_name="prospect_ce_likelihood",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components={
            "funnel_and_engagement": round(eng_pts, 4),
            "repeat_and_goal": round(hist_pts, 4),
            "format_and_commute": round(fit_pts, 4),
            "employer_and_cluster": round(emp_pts, 4),
        },
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale="; ".join(reasons),
    )


def _score_prospect_hs_summer(ctx: EntityContext) -> AssessmentResult | None:
    sfs = ctx.facets_of("prospect_hs_summer")
    if not sfs:
        return None
    facet = sfs[0].facet
    assert isinstance(facet, ProspectHSSummerFacet)

    eng_pts, used_facts, reasons, eng_obs = _shared_prospect_engagement(ctx, facet)
    observed = 1 if eng_obs else 0

    # 2. Grade sweet spot (10/11) & returner sessions (max 0.25)
    grade_pts = 0.0
    if facet.current_grade_level is not None:
        if facet.current_grade_level in {10, 11}:
            grade_pts += 0.14
        elif facet.current_grade_level == 9:
            grade_pts += 0.08
        else:
            grade_pts += 0.05
        reasons.append(f"grade {facet.current_grade_level}")
    if facet.prior_summer_sessions:
        grade_pts += 0.11
        reasons.append(f"returner ({len(facet.prior_summer_sessions)} prior session)")
    grade_pts = min(0.25, grade_pts)
    if facet.current_grade_level is not None or facet.prior_summer_sessions:
        observed += 1

    # 3. Guardian engagement & legacy tie (max 0.20)
    guard_pts = 0.0
    parent_in = ctx.in_facts("PARENT_OF")
    if parent_in:
        used_facts.extend(parent_in)
    if parent_in or facet.guardian_names:
        guard_pts += 0.12
        reasons.append("guardian engaged")
    if ctx.graph_signals.has_pratt_legacy_parent:
        guard_pts += 0.08
        reasons.append("Pratt alumnus guardian")
    guard_pts = min(0.20, guard_pts)
    if guard_pts > 0:
        observed += 1

    # 4. Feeder high school & format fit (max 0.20)
    fit_pts = 0.0
    hs_facts = ctx.out_facts("EDUCATED_AT")
    if hs_facts:
        used_facts.extend(hs_facts)
    if ctx.graph_signals.feeder_school_alumni_count > 0:
        fit_pts += 0.12
        reasons.append(f"feeder HS ({ctx.graph_signals.feeder_school_alumni_count} Pratt peers)")
    elif facet.high_school_name or hs_facts:
        fit_pts += 0.05
    if facet.format_preference:
        fit_pts += 0.08
        reasons.append(f"format={facet.format_preference}")
    fit_pts = min(0.20, fit_pts)
    if fit_pts > 0:
        observed += 1

    fact_ids, facet_ids = _evidence_ids(used_facts, sfs)
    if not fact_ids and not facet_ids:
        return None

    score = 0.0 if facet.funnel_stage == "lost" else _clamp01(eng_pts + grade_pts + guard_pts + fit_pts)
    coverage = _clamp01(observed / 4.0)
    band = "lost" if facet.funnel_stage == "lost" else _band_three_tier(score, coverage)
    return AssessmentResult(
        spec_name="prospect_hs_summer_likelihood",
        spec_version="1.0",
        score=score,
        band=band,
        coverage=coverage,
        components={
            "funnel_and_engagement": round(eng_pts, 4),
            "grade_and_returner": round(grade_pts, 4),
            "guardian_engagement": round(guard_pts, 4),
            "feeder_and_format": round(fit_pts, 4),
        },
        fact_ids=fact_ids,
        facet_ids=facet_ids,
        rationale="; ".join(reasons),
    )


ASSESSMENT_SPECS: dict[str, AssessmentSpec] = {
    spec.name: spec
    for spec in (
        AssessmentSpec(
            "donor_capacity", "1.0",
            "Financial capacity signals for alumni donors (seniority, giving, boards, wealth)",
            _score_donor_capacity,
        ),
        AssessmentSpec(
            "donor_affinity", "1.0",
            "Connection and engagement with Pratt (credentials, giving recency, service, network)",
            _score_donor_affinity,
        ),
        AssessmentSpec(
            "donor_propensity", "1.0",
            "Composite 2x2 donor action tier (priority_major / cultivate_warm / annual_advocate / monitor)",
            _score_donor_propensity,
        ),
        AssessmentSpec(
            "prospect_ug_likelihood", "1.0",
            "Undergraduate application/enrollment likelihood (funnel, portfolio, pre-college, feeder/legacy)",
            _score_prospect_ug,
        ),
        AssessmentSpec(
            "prospect_grad_likelihood", "1.0",
            "Graduate application/enrollment likelihood (funnel, creative/academic fit, work exp, network)",
            _score_prospect_grad,
        ),
        AssessmentSpec(
            "prospect_ce_likelihood", "1.0",
            "Continuing Education enrollment likelihood (funnel, repeat courses, format/commute, employer)",
            _score_prospect_ce,
        ),
        AssessmentSpec(
            "prospect_hs_summer_likelihood", "1.0",
            "High School Pre-College / Summer likelihood (funnel, grade/returner, guardian, feeder HS)",
            _score_prospect_hs_summer,
        ),
    )
}


# ---------------------------------------------------------------------------
# NetworkX graph signal computation (pure over an nx.MultiDiGraph + metadata)
# ---------------------------------------------------------------------------

def compute_graph_signals(
    graph,
    entity_id: int,
    *,
    facts_by_entity: dict[int, list[FactRecord]],
    facets_by_entity: dict[int, list[StoredFacet]],
    institution_aliases: tuple[str, ...] = ("Pratt Institute", "Pratt"),
) -> GraphSignals:
    """Derive feeder-school, employer-cluster, legacy, and warm-intro signals via NetworkX."""
    import networkx as nx

    def _is_inst(name: str) -> bool:
        low = name.strip().lower()
        return any(a.lower() in low for a in institution_aliases)

    pratt_alumni_ids: set[int] = set()
    trustee_or_major_ids: set[int] = set()
    for eid, sfs in facets_by_entity.items():
        for sf in sfs:
            if sf.facet_type == "alumni_donor":
                pratt_alumni_ids.add(eid)
                af = sf.facet
                if isinstance(af, AlumniDonorFacet):
                    if af.giving_history_band in {"major", "leadership"} or (
                        af.lifetime_giving_usd is not None and af.lifetime_giving_usd >= 25_000
                    ):
                        trustee_or_major_ids.add(eid)
                    if any("trustee" in r.lower() or "pratt" in r.lower() for r in af.board_or_volunteer_roles):
                        trustee_or_major_ids.add(eid)
    for eid, flist in facts_by_entity.items():
        for f in flist:
            if f.direction == "out" and f.relation == "EDUCATED_AT" and _is_inst(f.other_name):
                pratt_alumni_ids.add(eid)
            if f.direction == "out" and f.relation == "MEMBER_OF" and _is_inst(f.other_name):
                trustee_or_major_ids.add(eid)

    my_facts = facts_by_entity.get(entity_id, [])
    my_facets = facets_by_entity.get(entity_id, [])

    # Feeder school alumni count (excluding Pratt itself)
    my_schools = {
        f.other_id: f.other_name
        for f in my_facts
        if f.direction == "out" and f.relation == "EDUCATED_AT" and not _is_inst(f.other_name)
    }
    feeder_peers: set[int] = set()
    for other_id in pratt_alumni_ids:
        if other_id == entity_id:
            continue
        for f in facts_by_entity.get(other_id, []):
            if f.direction == "out" and f.relation == "EDUCATED_AT" and f.other_id in my_schools:
                feeder_peers.add(other_id)

    # Employer Pratt alumni cluster
    my_employers = {
        f.other_id: f.other_name
        for f in my_facts
        if f.direction == "out" and f.relation in {"WORKS_FOR", "LEADS", "FOUNDED"}
    }
    employer_peers: set[int] = set()
    for other_id in pratt_alumni_ids:
        if other_id == entity_id:
            continue
        for f in facts_by_entity.get(other_id, []):
            if (
                f.direction == "out"
                and f.relation in {"WORKS_FOR", "LEADS", "FOUNDED"}
                and f.other_id in my_employers
            ):
                employer_peers.add(other_id)

    # Legacy parent / child checks
    legacy_parents: list[str] = []
    for f in my_facts:
        if f.direction == "in" and f.relation == "PARENT_OF" and f.other_id in pratt_alumni_ids:
            legacy_parents.append(f.other_name)

    has_pratt_child = False
    for f in my_facts:
        if f.direction == "out" and f.relation == "PARENT_OF":
            child_facets = facets_by_entity.get(f.other_id, [])
            if f.other_id in pratt_alumni_ids or any(
                sf.facet_type.startswith("prospect_") for sf in child_facets
            ):
                has_pratt_child = True

    # Cross-facet pre-college check
    attended_pre = any(sf.facet_type == "prospect_hs_summer" for sf in my_facets) or any(
        f.direction == "out"
        and f.relation == "ENROLLED_IN"
        and any(tok in f.other_name.lower() for tok in ("pre-college", "precollege", "summer"))
        for f in my_facts
    )

    # Warm-intro shortest path in undirected view, excluding the root Pratt supernode,
    # PROGRAM/PLACE nodes, and LOCATED_IN/OFFERED_BY edges so paths reflect real
    # organizational, event, or personal connectors (never just sharing a city).
    warm_hops: int | None = None
    warm_path: tuple[str, ...] = ()
    anchors = trustee_or_major_ids - {entity_id}
    if anchors and entity_id in graph:
        keep_nodes = {
            n for n, data in graph.nodes(data=True)
            if not (data.get("type") == "ORG" and _is_inst(str(data.get("name", ""))))
            and data.get("type") not in {"PROGRAM", "PLACE"}
        }
        if entity_id in keep_nodes:
            undir = nx.Graph()
            for u, v, data in graph.edges(data=True):
                if u not in keep_nodes or v not in keep_nodes:
                    continue
                if data.get("relation") in {"LOCATED_IN", "OFFERED_BY"}:
                    continue
                undir.add_edge(u, v)
            best_len: int | None = None
            best_nodes: list[int] | None = None
            for anchor in anchors:
                if anchor not in undir or entity_id not in undir:
                    continue
                try:
                    path = nx.shortest_path(undir, source=entity_id, target=anchor)
                except nx.NetworkXNoPath:
                    continue
                hops = len(path) - 1
                if hops <= 4 and (best_len is None or hops < best_len):
                    best_len = hops
                    best_nodes = path
            if best_len is not None and best_nodes is not None:
                warm_hops = best_len
                warm_path = tuple(str(graph.nodes[n].get("name", n)) for n in best_nodes)

    return GraphSignals(
        feeder_school_alumni_count=len(feeder_peers),
        feeder_school_names=tuple(sorted(my_schools.values())),
        employer_pratt_alumni_count=len(employer_peers),
        employer_names=tuple(sorted(my_employers.values())),
        warm_intro_hops=warm_hops,
        warm_intro_path=warm_path,
        has_pratt_legacy_parent=bool(legacy_parents),
        legacy_parent_names=tuple(sorted(set(legacy_parents))),
        has_pratt_child=has_pratt_child,
        attended_pre_college=attended_pre,
    )


# ---------------------------------------------------------------------------
# Persistence, runner, and dossier formatting
# ---------------------------------------------------------------------------

def save_assessment(cur, entity_id: int, result: AssessmentResult) -> int:
    """Persist an AssessmentResult; supersedes prior row on change (never hard-deletes)."""
    if not result.fact_ids and not result.facet_ids:
        raise ValueError(
            f"Refusing to store ungrounded assessment {result.spec_name} for entity {entity_id}"
        )
    cur.execute(
        """
        SELECT id, score, band, coverage, components, fact_ids, facet_ids, rationale
        FROM assessments
        WHERE entity_id = %s AND spec_name = %s AND spec_version = %s AND is_current
        LIMIT 1
        """,
        (entity_id, result.spec_name, result.spec_version),
    )
    existing = cur.fetchone()
    if existing:
        old_id, old_score, old_band, old_cov, old_comp, old_fids, old_sids, old_rat = existing
        if (
            abs(float(old_score) - result.score) < 1e-4
            and old_band == result.band
            and abs(float(old_cov) - result.coverage) < 1e-4
            and (old_comp or {}) == result.components
            and list(old_fids or []) == list(result.fact_ids)
            and list(old_sids or []) == list(result.facet_ids)
            and (old_rat or "") == result.rationale
        ):
            return int(old_id)
        cur.execute("UPDATE assessments SET is_current = FALSE WHERE id = %s", (old_id,))

    cur.execute(
        """
        INSERT INTO assessments
            (entity_id, spec_name, spec_version, score, band, coverage,
             components, fact_ids, facet_ids, rationale, is_current)
        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, TRUE)
        RETURNING id
        """,
        (
            entity_id,
            result.spec_name,
            result.spec_version,
            result.score,
            result.band,
            result.coverage,
            json.dumps(result.components),
            list(result.fact_ids),
            list(result.facet_ids),
            result.rationale,
        ),
    )
    return int(cur.fetchone()[0])


def run_assessments(
    config: Config | None = None,
    *,
    spec_names: Iterable[str] | None = None,
    entity_ids: Iterable[int] | None = None,
    institution_aliases: tuple[str, ...] = ("Pratt Institute", "Pratt"),
) -> list[dict[str, Any]]:
    """Run selected (or all) AssessmentSpecs over live PERSON entities and persist results."""
    config = config or load_config()
    if spec_names:
        specs = []
        for name in spec_names:
            key = name.strip().lower()
            if key not in ASSESSMENT_SPECS:
                known = ", ".join(sorted(ASSESSMENT_SPECS))
                raise ValueError(f"Unknown assessment spec {name!r} (expected one of: {known})")
            specs.append(ASSESSMENT_SPECS[key])
    else:
        specs = list(ASSESSMENT_SPECS.values())

    graph = load_graph(config)
    results_out: list[dict[str, Any]] = []

    with connect(config) as conn, conn.cursor() as cur:
        # Load all live PERSON entities.
        cur.execute(
            """
            SELECT id, canonical_name, entity_type
            FROM entities
            WHERE merged_into IS NULL AND NOT is_hidden AND entity_type = 'PERSON'
            ORDER BY id
            """
        )
        people = [(int(r[0]), str(r[1]), r[2]) for r in cur.fetchall()]
        target_ids = set(int(x) for x in entity_ids) if entity_ids is not None else {p[0] for p in people}

        # Load current facets and facts for every person so cross-person signals work.
        facets_by_entity: dict[int, list[StoredFacet]] = {}
        for pid, _, _ in people:
            facets_by_entity[pid] = get_entity_facets(cur, pid)

        cur.execute(
            """
            SELECT f.id, r.source_id, se.canonical_name, se.entity_type,
                   r.relation, r.target_id, te.canonical_name, te.entity_type,
                   f.statement, f.evidence_text
            FROM facts f
            JOIN relationships r ON r.id = f.relationship_id
            JOIN entities se ON se.id = r.source_id AND se.merged_into IS NULL AND NOT se.is_hidden
            JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL AND NOT te.is_hidden
            WHERE f.is_current
            ORDER BY f.id
            """
        )
        facts_by_entity: dict[int, list[FactRecord]] = {}
        for fid, sid, sname, stype, rel, tid, tname, ttype, stmt, ev in cur.fetchall():
            sid, tid, fid = int(sid), int(tid), int(fid)
            facts_by_entity.setdefault(sid, []).append(
                FactRecord(fid, "out", rel, tid, tname, ttype, stmt or "", ev or "")
            )
            facts_by_entity.setdefault(tid, []).append(
                FactRecord(fid, "in", rel, sid, sname, stype, stmt or "", ev or "")
            )

        for pid, pname, ptype in people:
            if pid not in target_ids:
                continue
            signals = compute_graph_signals(
                graph,
                pid,
                facts_by_entity=facts_by_entity,
                facets_by_entity=facets_by_entity,
                institution_aliases=institution_aliases,
            )
            ctx = EntityContext(
                entity_id=pid,
                entity_name=pname,
                entity_type=ptype,
                facts=tuple(facts_by_entity.get(pid, ())),
                facets=tuple(facets_by_entity.get(pid, ())),
                graph_signals=signals,
                institution_aliases=institution_aliases,
            )
            for spec in specs:
                res = spec.evaluate(ctx)
                if res is None:
                    continue
                aid = save_assessment(cur, pid, res)
                results_out.append({
                    "assessment_id": aid,
                    "entity_id": pid,
                    "entity_name": pname,
                    "spec_name": res.spec_name,
                    "spec_version": res.spec_version,
                    "score": res.score,
                    "band": res.band,
                    "coverage": res.coverage,
                    "fact_count": len(res.fact_ids),
                    "facet_count": len(res.facet_ids),
                    "rationale": res.rationale,
                })

    results_out.sort(key=lambda r: (r["spec_name"], -r["score"], r["entity_name"]))
    log.info("Computed %d assessment(s)", len(results_out))
    return results_out


def format_assessment_table(rows: list[dict[str, Any]], *, limit: int = 25) -> str:
    """Plain-text ranked leaderboard grouped by assessment spec."""
    if not rows:
        return "No assessments computed."
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["spec_name"], []).append(row)

    lines: list[str] = []
    for spec_name, items in grouped.items():
        items = sorted(items, key=lambda r: (-r["score"], r["entity_name"]))[:limit]
        lines.append(f"=== {spec_name} ({len(items)} shown) ===")
        lines.append(
            f"  {'Person':26} {'Score':>5}  {'Band':20} {'Cov':>4}  {'Evid':>5}  Rationale"
        )
        for r in items:
            ev = f"{r['fact_count']}f/{r['facet_count']}s"
            lines.append(
                f"  {r['entity_name'][:26]:26} {r['score']:5.2f}  {r['band'][:20]:20} "
                f"{r['coverage']:4.2f}  {ev:>5}  {r['rationale']}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def get_person_dossier(config: Config | None, name: str) -> dict[str, Any] | None:
    """Fetch a unified person view: entity, aliases, facets, facts, and assessments."""
    config = config or load_config()
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT e.id, e.canonical_name, e.entity_type, e.attributes
            FROM entities e
            WHERE e.merged_into IS NULL AND NOT e.is_hidden
              AND (lower(e.canonical_name) = lower(%s)
                   OR EXISTS (SELECT 1 FROM entity_aliases a
                              WHERE a.entity_id = e.id AND lower(a.alias) = lower(%s)))
            ORDER BY (e.canonical_name = %s) DESC, e.id
            LIMIT 1
            """,
            (name, name, name),
        )
        row = cur.fetchone()
        if not row:
            return None
        eid, ename, etype, attrs = int(row[0]), str(row[1]), row[2], row[3] or {}

        cur.execute(
            "SELECT alias, source FROM entity_aliases WHERE entity_id = %s ORDER BY alias",
            (eid,),
        )
        aliases = [(r[0], r[1]) for r in cur.fetchall()]
        facets = get_entity_facets(cur, eid)

        cur.execute(
            """
            SELECT f.id, r.source_id, se.canonical_name, r.relation,
                   r.target_id, te.canonical_name, f.extractor, f.evidence_text
            FROM facts f
            JOIN relationships r ON r.id = f.relationship_id
            JOIN entities se ON se.id = r.source_id
            JOIN entities te ON te.id = r.target_id
            WHERE f.is_current AND (r.source_id = %s OR r.target_id = %s)
            ORDER BY f.id
            """,
            (eid, eid),
        )
        facts = [
            {
                "fact_id": int(r[0]),
                "direction": "out" if int(r[1]) == eid else "in",
                "source": r[2],
                "relation": r[3],
                "target": r[5],
                "extractor": r[6],
                "evidence": r[7] or "",
            }
            for r in cur.fetchall()
        ]

        cur.execute(
            """
            SELECT spec_name, spec_version, score, band, coverage,
                   components, fact_ids, facet_ids, rationale
            FROM assessments
            WHERE entity_id = %s AND is_current
            ORDER BY spec_name
            """,
            (eid,),
        )
        assessments = [
            {
                "spec_name": r[0],
                "spec_version": r[1],
                "score": float(r[2]),
                "band": r[3],
                "coverage": float(r[4]),
                "components": r[5] or {},
                "fact_ids": list(r[6] or []),
                "facet_ids": list(r[7] or []),
                "rationale": r[8] or "",
            }
            for r in cur.fetchall()
        ]

    return {
        "entity_id": eid,
        "name": ename,
        "type": etype,
        "attributes": attrs,
        "aliases": aliases,
        "facets": facets,
        "facts": facts,
        "assessments": assessments,
    }


def format_person_dossier(dossier: dict[str, Any]) -> str:
    """Render a unified plain-text dossier for one person."""
    lines = [
        f"PERSON DOSSIER: {dossier['name']} (id={dossier['entity_id']}, type={dossier['type']})",
    ]
    if dossier.get("aliases"):
        alias_names = ", ".join(a for a, _ in dossier["aliases"])
        lines.append(f"Aliases: {alias_names}")
    if dossier.get("attributes", {}).get("external_ids"):
        ext = ", ".join(f"{k}={v}" for k, v in dossier["attributes"]["external_ids"].items())
        lines.append(f"External IDs: {ext}")

    lines.append("")
    lines.append(f"ATTACHED FACETS ({len(dossier['facets'])}):")
    if not dossier["facets"]:
        lines.append("  (none)")
    for sf in dossier["facets"]:
        lines.append(
            f"  - [{sf.facet_type} v{sf.schema_version}] key={sf.facet_key} "
            f"(facet_id={sf.facet_id}, record={sf.source_record_key or '-'}, "
            f"evidence_facts={len(sf.evidence_fact_ids)})"
        )
        for k, v in sf.facet.to_dict().items():
            lines.append(f"      {k}: {v}")

    lines.append("")
    lines.append(f"ASSESSMENTS ({len(dossier['assessments'])}):")
    if not dossier["assessments"]:
        lines.append("  (none — run `entity-graph assess`)")
    for a in dossier["assessments"]:
        lines.append(
            f"  - {a['spec_name']} v{a['spec_version']}: "
            f"score={a['score']:.2f}  band={a['band']}  coverage={a['coverage']:.2f}"
        )
        lines.append(f"      rationale: {a['rationale']}")
        lines.append(
            f"      components: {a['components']}  "
            f"(facts={a['fact_ids']}, facets={a['facet_ids']})"
        )

    lines.append("")
    lines.append(f"CURRENT GRAPH FACTS ({len(dossier['facts'])}):")
    if not dossier["facts"]:
        lines.append("  (none)")
    for f in dossier["facts"]:
        lines.append(
            f"  - [#{f['fact_id']} {f['extractor']}] "
            f"{f['source']} --{f['relation']}--> {f['target']}"
        )
        if f["evidence"]:
            lines.append(f"      evidence: {f['evidence']}")
    return "\n".join(lines)
