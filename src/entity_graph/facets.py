"""Modular, typed domain facets attached to canonical entities (D52).

Composition over inheritance: one canonical row in ``entities`` can hold any
combination of facets (e.g. ``alumni_donor`` + ``prospect_grad``, or
``prospect_hs_summer`` + ``prospect_ug``). Unknown/future properties travel in
``extra`` and serialize flat into ``entity_facets.properties`` JSONB so adding
a new declared field later requires zero DB migrations.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, TypeVar

from .config import Config, load_config
from .db import connect

log = logging.getLogger(__name__)

T = TypeVar("T", bound="FacetBase")

FUNNEL_STAGES = frozenset({
    "cold_lead", "inquiry", "event_attendee", "applicant",
    "admitted", "deposited", "enrolled", "lost",
})
CAREER_SENIORITIES = frozenset({
    "founder", "c_suite", "partner_principal", "director",
    "senior", "mid", "early",
})
GIVING_BANDS = frozenset({
    "major", "leadership", "annual", "lapsed", "non_donor", "unknown",
})
PORTFOLIO_STATUSES = frozenset({
    "none", "in_progress", "reviewed_npd", "submitted",
})


def _coerce_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"true", "yes", "y", "1"}:
        return True
    if s in {"false", "no", "n", "0"}:
        return False
    raise ValueError(f"cannot coerce {value!r} to bool")


def _coerce_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"cannot coerce bool {value!r} to int")
    return int(float(str(value).strip()))


def _coerce_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"cannot coerce bool {value!r} to float")
    cleaned = str(value).strip().replace("$", "").replace(",", "")
    return float(cleaned)


def _coerce_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _coerce_str_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", "|").split("|")]
        return _dedupe_strs(p for p in parts if p)
    if isinstance(value, Iterable):
        return _dedupe_strs(str(x).strip() for x in value if str(x).strip())
    return [str(value).strip()]


def _coerce_int_list(value: Any) -> list[int]:
    if value is None or value == "":
        return []
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").replace("|", ",").split(",")]
        items = [int(float(p)) for p in parts if p]
    elif isinstance(value, Iterable):
        items = [int(float(str(x).strip())) for x in value if str(x).strip()]
    else:
        items = [int(value)]
    seen: list[int] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def _dedupe_strs(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = item.strip()
        if not s:
            continue
        key = s.casefold()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _normalize_choice(value: Any, allowed: frozenset[str], field_name: str) -> str | None:
    s = _coerce_str(value)
    if s is None:
        return None
    norm = s.lower().replace(" ", "_").replace("-", "_")
    if norm not in allowed:
        raise ValueError(
            f"invalid {field_name}={value!r}; expected one of: {', '.join(sorted(allowed))}"
        )
    return norm


@dataclass
class FacetBase:
    """Base class for typed entity facets backed by ``entity_facets.properties``."""

    FACET_TYPE: ClassVar[str] = ""
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def declared_fields(cls) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cls) if f.name != "extra")

    def validate(self) -> None:
        """Override in subclasses to enforce controlled vocabularies / ranges."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize declared fields and flat ``extra`` properties for JSONB storage."""
        payload: dict[str, Any] = {}
        for name in self.declared_fields():
            val = getattr(self, name)
            if val is not None and val != []:
                payload[name] = val
        for k, v in self.extra.items():
            if k not in payload and v is not None and v != "":
                payload[k] = v
        return payload

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        return value

    @classmethod
    def from_dict(cls: type[T], data: Mapping[str, Any] | None) -> T:
        raw = dict(data or {})
        declared = set(cls.declared_fields())
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        if isinstance(raw.get("extra"), Mapping):
            extra.update(raw.pop("extra"))
        for key, value in raw.items():
            if key in declared:
                coerced = cls._coerce_field(key, value)
                if coerced is not None:
                    kwargs[key] = coerced
            elif value is not None and value != "":
                extra[key] = value
        kwargs["extra"] = extra
        instance = cls(**kwargs)
        instance.validate()
        return instance

    def merge_with(self: T, incoming: T, *, prefer_incoming: bool = True) -> T:
        """Merge two facet snapshots of the same class without losing information."""
        if type(self) is not type(incoming):
            raise TypeError(f"cannot merge {type(self).__name__} with {type(incoming).__name__}")
        merged_kwargs: dict[str, Any] = {}
        for name in self.declared_fields():
            old_val = getattr(self, name)
            new_val = getattr(incoming, name)
            if isinstance(old_val, list) or isinstance(new_val, list):
                left = list(old_val or [])
                right = list(new_val or [])
                if left and isinstance(left[0], int) or (right and isinstance(right[0], int)):
                    combined: list[Any] = list(left)
                    for item in right:
                        if item not in combined:
                            combined.append(item)
                    merged_kwargs[name] = combined
                else:
                    merged_kwargs[name] = _dedupe_strs([*left, *right])
            elif prefer_incoming:
                merged_kwargs[name] = new_val if new_val is not None else old_val
            else:
                merged_kwargs[name] = old_val if old_val is not None else new_val
        merged_extra = dict(self.extra) if prefer_incoming else dict(incoming.extra)
        overlay = incoming.extra if prefer_incoming else self.extra
        for k, v in overlay.items():
            if v is not None and v != "":
                merged_extra[k] = v
        merged_kwargs["extra"] = merged_extra
        result = type(self)(**merged_kwargs)
        result.validate()
        return result


@dataclass
class AlumniDonorFacet(FacetBase):
    """Alumni background, career seniority, philanthropy, and wealth signals."""

    FACET_TYPE: ClassVar[str] = "alumni_donor"
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    graduation_years: list[int] = field(default_factory=list)
    degrees: list[str] = field(default_factory=list)
    school_department: str | None = None
    career_seniority: str | None = None
    industry: str | None = None
    giving_history_band: str | None = None
    lifetime_giving_usd: float | None = None
    last_gift_year: int | None = None
    board_or_volunteer_roles: list[str] = field(default_factory=list)
    wealth_signals: list[str] = field(default_factory=list)

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        if name == "graduation_years":
            return _coerce_int_list(value)
        if name in {"degrees", "board_or_volunteer_roles", "wealth_signals"}:
            return _coerce_str_list(value)
        if name == "lifetime_giving_usd":
            return _coerce_float(value)
        if name == "last_gift_year":
            return _coerce_int(value)
        if name == "career_seniority":
            return _normalize_choice(value, CAREER_SENIORITIES, name)
        if name == "giving_history_band":
            return _normalize_choice(value, GIVING_BANDS, name)
        return _coerce_str(value)

    def validate(self) -> None:
        if self.career_seniority is not None and self.career_seniority not in CAREER_SENIORITIES:
            raise ValueError(f"invalid career_seniority={self.career_seniority!r}")
        if self.giving_history_band is not None and self.giving_history_band not in GIVING_BANDS:
            raise ValueError(f"invalid giving_history_band={self.giving_history_band!r}")
        if self.lifetime_giving_usd is not None and self.lifetime_giving_usd < 0:
            raise ValueError("lifetime_giving_usd must be >= 0")


@dataclass
class ProspectFacetBase(FacetBase):
    """Shared recruitment funnel properties inherited by all 4 prospect tracks."""

    funnel_stage: str = "inquiry"
    target_entry_term: str | None = None
    primary_discipline: str | None = None
    target_program_names: list[str] = field(default_factory=list)
    touchpoint_count: int = 0
    last_touchpoint_date: str | None = None
    inquiry_source: str | None = None
    financial_aid_interest: bool | None = None

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        if name == "funnel_stage":
            return _normalize_choice(value, FUNNEL_STAGES, name) or "inquiry"
        if name == "target_program_names":
            return _coerce_str_list(value)
        if name == "touchpoint_count":
            val = _coerce_int(value)
            return 0 if val is None else val
        if name == "financial_aid_interest":
            return _coerce_bool(value)
        return _coerce_str(value)

    def validate(self) -> None:
        if self.funnel_stage not in FUNNEL_STAGES:
            raise ValueError(f"invalid funnel_stage={self.funnel_stage!r}")
        if self.touchpoint_count < 0:
            raise ValueError("touchpoint_count must be >= 0")


@dataclass
class ProspectUGFacet(ProspectFacetBase):
    """Prospective undergraduate student."""

    FACET_TYPE: ClassVar[str] = "prospect_ug"
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    high_school_name: str | None = None
    expected_hs_grad_year: int | None = None
    feeder_school_tier: str | None = None
    portfolio_status: str | None = None
    art_awards: list[str] = field(default_factory=list)
    is_legacy: bool | None = None
    attended_pre_college: bool | None = None

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        if name == "expected_hs_grad_year":
            return _coerce_int(value)
        if name == "portfolio_status":
            return _normalize_choice(value, PORTFOLIO_STATUSES, name)
        if name == "art_awards":
            return _coerce_str_list(value)
        if name in {"is_legacy", "attended_pre_college"}:
            return _coerce_bool(value)
        return super()._coerce_field(name, value)

    def validate(self) -> None:
        super().validate()
        if self.portfolio_status is not None and self.portfolio_status not in PORTFOLIO_STATUSES:
            raise ValueError(f"invalid portfolio_status={self.portfolio_status!r}")


@dataclass
class ProspectGradFacet(ProspectFacetBase):
    """Prospective graduate student (MFA, M.Arch, MS, etc.)."""

    FACET_TYPE: ClassVar[str] = "prospect_grad"
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    undergrad_institution: str | None = None
    undergrad_degree: str | None = None
    undergrad_grad_year: int | None = None
    years_work_experience: int | None = None
    current_role: str | None = None
    current_employer: str | None = None
    motivation_type: str | None = None
    exhibitions_or_publications: list[str] = field(default_factory=list)
    fellowship_interest: bool | None = None

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        if name in {"undergrad_grad_year", "years_work_experience"}:
            return _coerce_int(value)
        if name == "exhibitions_or_publications":
            return _coerce_str_list(value)
        if name == "fellowship_interest":
            return _coerce_bool(value)
        return super()._coerce_field(name, value)


@dataclass
class ProspectCEFacet(ProspectFacetBase):
    """Prospective Continuing & Professional Studies (SCPS) student."""

    FACET_TYPE: ClassVar[str] = "prospect_ce"
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    current_role: str | None = None
    current_employer: str | None = None
    industry: str | None = None
    goal_type: str | None = None
    format_preference: str | None = None
    employer_sponsor_signal: bool | None = None
    prior_ce_courses: list[str] = field(default_factory=list)
    metro_commuter: bool | None = None

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        if name == "prior_ce_courses":
            return _coerce_str_list(value)
        if name in {"employer_sponsor_signal", "metro_commuter"}:
            return _coerce_bool(value)
        return super()._coerce_field(name, value)


@dataclass
class ProspectHSSummerFacet(ProspectFacetBase):
    """Prospective high school Pre-College / Summer program student."""

    FACET_TYPE: ClassVar[str] = "prospect_hs_summer"
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    current_grade_level: int | None = None
    high_school_name: str | None = None
    guardian_names: list[str] = field(default_factory=list)
    format_preference: str | None = None
    prior_summer_sessions: list[str] = field(default_factory=list)
    scholarship_interest: bool | None = None

    @classmethod
    def _coerce_field(cls, name: str, value: Any) -> Any:
        if name == "current_grade_level":
            return _coerce_int(value)
        if name in {"guardian_names", "prior_summer_sessions"}:
            return _coerce_str_list(value)
        if name == "scholarship_interest":
            return _coerce_bool(value)
        return super()._coerce_field(name, value)


FACET_REGISTRY: dict[str, type[FacetBase]] = {
    cls.FACET_TYPE: cls
    for cls in (
        AlumniDonorFacet,
        ProspectUGFacet,
        ProspectGradFacet,
        ProspectCEFacet,
        ProspectHSSummerFacet,
    )
}


def get_facet_class(facet_type: str) -> type[FacetBase]:
    key = facet_type.strip().lower()
    try:
        return FACET_REGISTRY[key]
    except KeyError:
        known = ", ".join(sorted(FACET_REGISTRY))
        raise ValueError(f"Unknown facet_type {facet_type!r} (expected one of: {known})") from None


def parse_facet(facet_type: str, data: Mapping[str, Any] | None) -> FacetBase:
    return get_facet_class(facet_type).from_dict(data)


@dataclass(frozen=True)
class StoredFacet:
    """One current ``entity_facets`` row hydrated into its typed dataclass."""

    facet_id: int
    entity_id: int
    facet_type: str
    facet_key: str
    schema_version: str
    facet: FacetBase
    source_document_id: int | None = None
    source_record_key: str | None = None
    evidence_fact_ids: tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# PostgreSQL read/write helpers
# ---------------------------------------------------------------------------

def upsert_facet(
    cur,
    entity_id: int,
    facet: FacetBase,
    *,
    facet_key: str = "default",
    source_document_id: int | None = None,
    source_record_key: str | None = None,
    evidence_fact_ids: Iterable[int] = (),
    prefer_incoming: bool = True,
) -> int:
    """Attach or update a typed facet on ``entity_id``. Supersedes prior row on change."""
    facet.validate()
    facet_type = facet.FACET_TYPE
    if not facet_type:
        raise ValueError("facet instance must define a non-empty FACET_TYPE")
    key = (facet_key or "default").strip() or "default"
    new_fact_ids = sorted({int(fid) for fid in evidence_fact_ids})

    cur.execute(
        """
        SELECT id, properties, source_document_id, source_record_key, evidence_fact_ids
        FROM entity_facets
        WHERE entity_id = %s AND facet_type = %s AND facet_key = %s AND is_current
        LIMIT 1
        """,
        (entity_id, facet_type, key),
    )
    existing = cur.fetchone()
    if existing:
        old_id, old_props, old_doc_id, old_rec_key, old_fact_ids = existing
        old_facet = parse_facet(facet_type, old_props or {})
        merged = old_facet.merge_with(facet, prefer_incoming=prefer_incoming)
        merged_dict = merged.to_dict()
        merged_fact_ids = sorted({*(old_fact_ids or ()), *new_fact_ids})
        doc_id = source_document_id if (prefer_incoming and source_document_id is not None) else (
            old_doc_id if old_doc_id is not None else source_document_id
        )
        rec_key = source_record_key if (prefer_incoming and source_record_key is not None) else (
            old_rec_key if old_rec_key is not None else source_record_key
        )
        if (
            merged_dict == (old_props or {})
            and merged_fact_ids == list(old_fact_ids or [])
            and doc_id == old_doc_id
            and rec_key == old_rec_key
        ):
            return int(old_id)
        cur.execute(
            "UPDATE entity_facets SET is_current = FALSE, updated_at = now() WHERE id = %s",
            (old_id,),
        )
        props_to_write = merged_dict
        facts_to_write = merged_fact_ids
    else:
        props_to_write = facet.to_dict()
        facts_to_write = new_fact_ids
        doc_id = source_document_id
        rec_key = source_record_key

    cur.execute(
        """
        INSERT INTO entity_facets
            (entity_id, facet_type, facet_key, schema_version, properties,
             source_document_id, source_record_key, evidence_fact_ids, is_current)
        VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, TRUE)
        RETURNING id
        """,
        (
            entity_id,
            facet_type,
            key,
            facet.SCHEMA_VERSION,
            json.dumps(props_to_write),
            doc_id,
            rec_key,
            facts_to_write,
        ),
    )
    return int(cur.fetchone()[0])


def get_entity_facets(cur, entity_id: int) -> list[StoredFacet]:
    """Return all active facets for one canonical entity."""
    cur.execute(
        """
        SELECT id, entity_id, facet_type, facet_key, schema_version, properties,
               source_document_id, source_record_key, evidence_fact_ids
        FROM entity_facets
        WHERE entity_id = %s AND is_current
        ORDER BY facet_type, facet_key
        """,
        (entity_id,),
    )
    out: list[StoredFacet] = []
    for row in cur.fetchall():
        fid, eid, ftype, fkey, sver, props, doc_id, rec_key, fact_ids = row
        out.append(
            StoredFacet(
                facet_id=int(fid),
                entity_id=int(eid),
                facet_type=ftype,
                facet_key=fkey,
                schema_version=sver,
                facet=parse_facet(ftype, props or {}),
                source_document_id=doc_id,
                source_record_key=rec_key,
                evidence_fact_ids=tuple(fact_ids or ()),
            )
        )
    return out


def _infer_prospect_track(program_name: str) -> str:
    low = program_name.lower()
    if any(tok in low for tok in ("pre-college", "precollege", "summer", "high school")):
        return "prospect_hs_summer"
    if any(tok in low for tok in ("certificate", "scps", "continuing", "boot camp", "bootcamp")):
        return "prospect_ce"
    if any(tok in low for tok in ("mfa", "m.f.a", "m.arch", "march", "m.s.", "master", "grad", "mps", "m.p.s")):
        return "prospect_grad"
    return "prospect_ug"


def _matches_institution(name: str, aliases: tuple[str, ...]) -> bool:
    low = name.strip().lower()
    return any(alias.lower() in low for alias in aliases)


def sync_facets_from_facts(
    config: Config | None = None,
    *,
    institution_aliases: tuple[str, ...] = ("Pratt Institute", "Pratt"),
) -> dict[str, int]:
    """Derive or enrich ``entity_facets`` from current graph facts (unstructured + structured).

    Uses ``prefer_incoming=False`` so inferred text signals enrich existing CRM
    facets without overwriting authoritative structured fields, while recording
    every backing ``evidence_fact_ids``.
    """
    config = config or load_config()
    updated = 0
    created_alumni = 0
    created_prospect = 0

    with connect(config) as conn, conn.cursor() as cur:
        # Identify programs offered by Pratt.
        cur.execute(
            """
            SELECT r.source_id, pe.canonical_name
            FROM relationships r
            JOIN entities pe ON pe.id = r.source_id AND pe.merged_into IS NULL
            JOIN entities oe ON oe.id = r.target_id AND oe.merged_into IS NULL
            WHERE r.relation = 'OFFERED_BY'
              AND EXISTS (SELECT 1 FROM facts f WHERE f.relationship_id = r.id AND f.is_current)
            """
        )
        pratt_program_ids: set[int] = set()
        for prog_id, _prog_name in cur.fetchall():
            pratt_program_ids.add(int(prog_id))

        # Fetch all current facts where source is a live PERSON.
        cur.execute(
            """
            SELECT f.id, r.source_id, r.relation, r.target_id, te.canonical_name, te.entity_type
            FROM facts f
            JOIN relationships r ON r.id = f.relationship_id
            JOIN entities se ON se.id = r.source_id AND se.merged_into IS NULL AND NOT se.is_hidden
            JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL AND NOT te.is_hidden
            WHERE f.is_current
              AND se.entity_type = 'PERSON'
            ORDER BY r.source_id, f.id
            """
        )
        by_person: dict[int, list[tuple[int, str, int, str, str | None]]] = {}
        for fact_id, src_id, rel, tgt_id, tgt_name, tgt_type in cur.fetchall():
            by_person.setdefault(int(src_id), []).append(
                (int(fact_id), rel, int(tgt_id), tgt_name, tgt_type)
            )

        for person_id, rows in by_person.items():
            existing = {sf.facet_type: sf for sf in get_entity_facets(cur, person_id)}
            is_pratt_alum_evidence: list[int] = []
            degrees: list[str] = []
            board_roles: list[str] = []
            wealth_signals: list[str] = []
            seniority: str | None = None
            interested_programs: list[tuple[str, int]] = []

            for fid, rel, tgt_id, tgt_name, _tgt_type in rows:
                if rel == "EDUCATED_AT" and _matches_institution(tgt_name, institution_aliases):
                    is_pratt_alum_evidence.append(fid)
                elif rel == "ENROLLED_IN" and (
                    tgt_id in pratt_program_ids or _matches_institution(tgt_name, institution_aliases)
                ):
                    is_pratt_alum_evidence.append(fid)
                    degrees.append(tgt_name)
                elif rel == "INTERESTED_IN":
                    interested_programs.append((tgt_name, fid))
                elif rel == "FOUNDED":
                    seniority = "founder"
                    wealth_signals.append(f"founded:{tgt_name}")
                    is_pratt_alum_evidence.append(fid) if "alumni_donor" in existing else None
                elif rel == "LEADS":
                    if seniority != "founder":
                        seniority = "c_suite"
                    wealth_signals.append(f"leads:{tgt_name}")
                elif rel == "MEMBER_OF":
                    board_roles.append(tgt_name)
                elif rel == "INVESTED_IN":
                    wealth_signals.append(f"invested_in:{tgt_name}")
                elif rel == "DONATED_TO":
                    wealth_signals.append(f"donated_to:{tgt_name}")

            # Enrich or create alumni_donor facet when Pratt degree/institution education is attested.
            # Short courses / pre-college summer sessions alone do not turn a current prospect
            # into a degree alumnus.
            has_pratt_edu = any(
                (rel == "EDUCATED_AT" and _matches_institution(tgt_name, institution_aliases))
                or (
                    rel == "ENROLLED_IN"
                    and tgt_id in pratt_program_ids
                    and _infer_prospect_track(tgt_name) not in {"prospect_hs_summer", "prospect_ce"}
                    and not any(ft.startswith("prospect_") for ft in existing)
                )
                for _fid, rel, tgt_id, tgt_name, _t in rows
            )
            if has_pratt_edu or "alumni_donor" in existing:
                fact_ids = [
                    fid for fid, rel, _tid, _tname, _tt in rows
                    if rel in {
                        "EDUCATED_AT", "ENROLLED_IN", "FOUNDED", "LEADS",
                        "MEMBER_OF", "INVESTED_IN", "DONATED_TO", "WORKS_FOR",
                    }
                ]
                if fact_ids:
                    derived = AlumniDonorFacet(
                        degrees=_dedupe_strs(degrees),
                        career_seniority=seniority,
                        board_or_volunteer_roles=_dedupe_strs(board_roles),
                        wealth_signals=_dedupe_strs(wealth_signals),
                    )
                    was_new = "alumni_donor" not in existing
                    target_key = existing["alumni_donor"].facet_key if not was_new else "default"
                    upsert_facet(
                        cur,
                        person_id,
                        derived,
                        facet_key=target_key,
                        evidence_fact_ids=fact_ids,
                        prefer_incoming=False,
                    )
                    updated += 1
                    if was_new:
                        created_alumni += 1

            # Enrich or create prospect facet when INTERESTED_IN is attested.
            if interested_programs:
                by_track: dict[str, tuple[list[str], list[int]]] = {}
                for prog_name, fid in interested_programs:
                    track = _infer_prospect_track(prog_name)
                    progs, fids = by_track.setdefault(track, ([], []))
                    progs.append(prog_name)
                    fids.append(fid)
                for track, (progs, fids) in by_track.items():
                    cls = get_facet_class(track)
                    derived_p = cls.from_dict({"target_program_names": _dedupe_strs(progs)})
                    was_new = track not in existing
                    target_key = existing[track].facet_key if not was_new else "default"
                    upsert_facet(
                        cur,
                        person_id,
                        derived_p,
                        facet_key=target_key,
                        evidence_fact_ids=fids,
                        prefer_incoming=False,
                    )
                    updated += 1
                    if was_new:
                        created_prospect += 1

    summary = {
        "facets_synced": updated,
        "new_alumni_facets": created_alumni,
        "new_prospect_facets": created_prospect,
    }
    log.info("Facet sync summary: %s", summary)
    return summary
