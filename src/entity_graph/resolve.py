"""Entity resolution: map mention surface forms to canonical entities.

v1 strategy (cheap, deterministic): exact canonical name -> alias -> pg_trgm
similarity. When a Jev (SystemOne) client is enabled, a *fuzzy* (trigram-only)
candidate is no longer accepted blindly: the pair is submitted to Jev's
entity-alignment Score question and routed per the official cookbook
(PROGRESS P5.3):

    merge    -> link the mention to the candidate and record an alias
    curator  -> create a new entity and queue the pair for human review
    separate -> create a new entity

Exact and alias hits short-circuit (no call). When Jev is disabled or a call
fails, the previous deterministic behaviour is preserved.
"""

from __future__ import annotations

import json
import logging
import re

from .chunking import split_sentences
from .config import Config, load_config
from .db import connect
from .defined_terms import DefinedTerm, defined_term_map
from .entity_types import revote_entity
from .self_reference import find_self_reference, term_map
from .extract.jev import SystemOneClient, align_pair

log = logging.getLogger(__name__)

TRIGRAM_MIN_SIMILARITY = 0.45

# Commit resolved mentions in batches so a crash or a dropped Jev connection
# cannot discard hours of alignment work (the whole resolve ran in one
# transaction before; one RemoteDisconnected rolled all of it back).
RESOLVE_COMMIT_EVERY = 100

_WHITESPACE = re.compile(r"\s+")
_YEAR = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
_EDGE_PUNCT = " \t\"'`.,;:()[]{}|"
_HONORIFICS = frozenset({"dr", "mr", "mrs", "ms", "prof", "sir", "the"})
_LEGAL_SUFFIX = re.compile(
    r",?\s*\b(?:inc\.?|incorporated|corp\.?|corporation|llc|l\.l\.c\.|lp|l\.p\.|"
    r"llp|l\.l\.p\.|ltd\.?|limited|plc|pbc|co\.?|company)\b\.?$",
    re.IGNORECASE,
)


def normalize_surface(surface: str) -> str:
    """Canonical surface: collapse whitespace (including newlines/NBSP) and trim
    edge punctuation.

    GLiNER2 and LLM extractors can span a hard line break (``T. V.\\nSoong``,
    ``board of\\n\\ndirectors``) or copy NBSP (``Mr.\\xa0Hastings``); OCR leaves
    stray trailing punctuation. Both would otherwise defeat exact/alias hits.
    """
    return _WHITESPACE.sub(" ", surface).strip().strip(_EDGE_PUNCT)


def canonical_org_key(name: str) -> str:
    """Legal-suffix and leading-article normalized key for organization matching (D51).

    ``Anthropic, PBC`` and ``Anthropic`` share a key; ``The Invus Group`` and
    ``Invus Group`` share a key. Distinct content words stay separate, so
    ``Amazon`` never collides with ``Amazon Web Services``.
    """
    s = normalize_surface(name).casefold()
    if s.startswith("the "):
        s = s[4:]
    prev = None
    while prev != s:
        prev = s
        s = _LEGAL_SUFFIX.sub("", s).strip(" ,.")
    return s


def _person_tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", name.casefold()) if t not in _HONORIFICS]


def collapse_surface_aliases(
    surfaces: list[tuple[str, str | None]],
    *,
    self_short: str | None = None,
    self_name: str | None = None,
) -> dict[str, str]:
    """Build an ambiguity-safe document-scoped alias map (D51).

    - ``PERSON``: map a shorter surface (``Mr. Schulman``, ``Schulman``) to a
      longer full name (``Brett Schulman``) ONLY when all longer same-surname
      supersets refer to a single person (so ``Amodei`` stays untouched when
      both ``Dario Amodei`` and ``Daniela Amodei`` appear).
    - ``ORG``: map legal-suffix and leading-``the`` variants to the shortest
      non-all-caps form (``Anthropic, PBC`` -> ``Anthropic``), never merging
      distinct names (``Amazon`` stays distinct from ``Amazon Web Services``).
    """
    mapping: dict[str, str] = {}
    persons = sorted(
        {normalize_surface(s) for s, t in surfaces if s and str(t or "").upper() == "PERSON"},
        key=len,
        reverse=True,
    )
    for small in persons:
        st = _person_tokens(small)
        if not st:
            continue
        st_set = set(st)
        last_tok = st[-1]
        supersets = [
            big for big in persons
            if big != small
            and st_set < set(_person_tokens(big))
            and _person_tokens(big)[-1] == last_tok
        ]
        distinct_cores = {tuple(_person_tokens(b)) for b in supersets}
        if len(distinct_cores) == 1:
            mapping[small] = supersets[0]

    orgs = sorted(
        {normalize_surface(s) for s, t in surfaces if s and str(t or "").upper() == "ORG"},
        key=len,
    )
    by_core: dict[str, list[str]] = {}
    for org in orgs:
        core = canonical_org_key(org)
        if core:
            by_core.setdefault(core, []).append(org)
    for names in by_core.values():
        if len(names) > 1:
            non_caps = [n for n in names if not n.isupper()] or names
            canon = min(non_caps, key=lambda n: (len(n), n))
            for n in names:
                if n != canon:
                    mapping[n] = canon

    if self_short and self_name and normalize_surface(self_name) != normalize_surface(self_short):
        mapping[normalize_surface(self_name)] = normalize_surface(self_short)
    return mapping


def canonical_date(surface: str) -> str | None:
    """The first four-digit year in a date-like surface, or None."""
    match = _YEAR.search(surface)
    return match.group(1) if match else None


def match_surface(surface: str, entity_type: str | None = None) -> str:
    """Key used for exact/alias/trigram matching and for the canonical name.

    A DATE surface collapses to its first year, so ranges ("1928-1932") and
    month variants ("March 1928") share one node instead of spawning one each;
    the original surface is kept as an alias. Other types just normalize.
    """
    normalized = normalize_surface(surface)
    if entity_type and str(entity_type).upper() == "DATE":
        year = canonical_date(normalized)
        if year:
            return year
    return normalized


def find_exact_or_alias(cur, surface: str) -> int | None:
    """Entity id for an exact canonical-name or alias hit, or None."""
    cur.execute(
        "SELECT id FROM entities WHERE merged_into IS NULL AND canonical_name ILIKE %s "
        "ORDER BY id LIMIT 1",
        (surface,),
    )
    row = cur.fetchone()
    if row:
        return row[0]
    cur.execute(
        "SELECT entity_id FROM entity_aliases WHERE alias ILIKE %s ORDER BY entity_id LIMIT 1",
        (surface,),
    )
    row = cur.fetchone()
    return row[0] if row else None


def find_trigram_candidate(cur, surface: str) -> tuple[int, str, str | None] | None:
    """Best fuzzy (pg_trgm) candidate as (id, canonical_name, entity_type), or None."""
    cur.execute(
        "SELECT id, canonical_name, entity_type FROM entities WHERE merged_into IS NULL "
        "AND similarity(canonical_name, %s) > %s "
        "ORDER BY similarity(canonical_name, %s) DESC LIMIT 1",
        (surface, TRIGRAM_MIN_SIMILARITY, surface),
    )
    return cur.fetchone()


def find_candidate(cur, surface: str) -> int | None:
    """Best existing entity for a surface form (exact/alias/trigram), or None."""
    exact = find_exact_or_alias(cur, surface)
    if exact is not None:
        return exact
    fuzzy = find_trigram_candidate(cur, surface)
    return fuzzy[0] if fuzzy else None


def add_alias(cur, entity_id: int, alias: str, source: str = "extractor") -> None:
    cur.execute(
        "INSERT INTO entity_aliases (entity_id, alias, source) VALUES (%s, %s, %s) "
        "ON CONFLICT (entity_id, alias) DO NOTHING",
        (entity_id, alias, source),
    )


def _set_type_if_missing(cur, entity_id: int, entity_type: str | None) -> None:
    if entity_type:
        cur.execute(
            "UPDATE entities SET entity_type = COALESCE(entity_type, %s) "
            "WHERE id = %s AND entity_type IS NULL",
            (entity_type, entity_id),
        )


def _normalize_name(surface: str) -> str:
    """Backwards-compatible alias for the whitespace/punctuation normalizer."""
    return normalize_surface(surface)


def _create_entity(cur, surface: str, entity_type: str | None) -> int:
    canonical = match_surface(surface, entity_type) or surface
    cur.execute(
        "INSERT INTO entities (canonical_name, entity_type) VALUES (%s, %s) RETURNING id",
        (canonical, entity_type),
    )
    entity_id = cur.fetchone()[0]
    add_alias(cur, entity_id, canonical, source="extractor")
    raw = normalize_surface(surface)
    if raw and raw != canonical:
        add_alias(cur, entity_id, raw, source="extractor")
    log.debug("Created entity %s for surface %r", entity_id, surface)
    return entity_id


def _sentence_at(text: str, position: int) -> str:
    for start, end in split_sentences(text):
        if start <= position < end:
            return text[start:end].strip()
    return ""


def _mention_context(cur, document_id: int, char_start: int) -> str:
    cur.execute("SELECT raw_text FROM documents WHERE id = %s", (document_id,))
    row = cur.fetchone()
    if not row or not row[0]:
        return ""
    return _sentence_at(row[0], char_start)


def _entity_context(cur, entity_id: int) -> str:
    """A representative sentence for an existing entity (its first mention)."""
    cur.execute(
        "SELECT m.document_id, m.char_start FROM mentions m "
        "WHERE m.entity_id = %s ORDER BY m.id LIMIT 1",
        (entity_id,),
    )
    row = cur.fetchone()
    if not row:
        return ""
    return _mention_context(cur, row[0], row[1])


def _queue_curator(cur, entity_id: int, candidate_id: int, verdict) -> None:
    cur.execute(
        "INSERT INTO curator_queue (entity_id, candidate_id, score, sidecars, reason) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (entity_id, candidate_id) DO NOTHING",
        (entity_id, candidate_id, verdict.score, json.dumps(verdict.sidecars),
         "Jev alignment score == 1 (uncertain)"),
    )


def ensure_entity(cur, surface: str, entity_type: str | None = None,
                  client: SystemOneClient | None = None,
                  document_id: int | None = None,
                  char_start: int | None = None,
                  embed_client=None,
                  embed_threshold: float = 0.72) -> int:
    """Return the canonical entity id for a surface form, creating one if needed.

    Exact/alias hits return immediately. A trigram candidate (or semantic
    embedding candidate when ``embed_client`` is enabled) is routed through
    Jev when enabled; semantic-only hits without Jev merge only at >=0.90 and
    otherwise queue for curator review rather than silently over-merging.
    """
    key = match_surface(surface, entity_type)
    exact = find_exact_or_alias(cur, key)
    if exact is not None:
        _set_type_if_missing(cur, exact, entity_type)
        return exact

    fuzzy = find_trigram_candidate(cur, key)
    semantic_score: float | None = None
    if fuzzy is None and embed_client is not None and getattr(embed_client, "enabled", False):
        from .embeddings import find_semantic_candidate

        sem = find_semantic_candidate(
            cur,
            key,
            entity_type=entity_type,
            embed_client=embed_client,
            threshold=embed_threshold,
        )
        if sem is not None:
            fuzzy = (sem[0], sem[1], sem[2])
            semantic_score = sem[3]

    if fuzzy is not None and client is not None and client.enabled:
        candidate_id, candidate_name, candidate_type = fuzzy
        mention_profile: dict = {"name": surface, "kind": entity_type}
        if document_id is not None and char_start is not None:
            context = _mention_context(cur, document_id, char_start)
            if context:
                mention_profile["context"] = context
        candidate_profile: dict = {"name": candidate_name, "kind": candidate_type}
        candidate_context = _entity_context(cur, candidate_id)
        if candidate_context:
            candidate_profile["context"] = candidate_context

        verdict = align_pair(client, mention_profile, candidate_profile)
        if verdict is not None:
            if verdict.outcome == "merge":
                add_alias(cur, candidate_id, surface, source="jev")
                _set_type_if_missing(cur, candidate_id, entity_type)
                log.info("Jev merge %r -> entity %s (score %.2f, %s)",
                         surface, candidate_id, verdict.score, verdict.sidecars)
                return candidate_id
            if verdict.outcome == "curator":
                new_id = _create_entity(cur, surface, entity_type)
                _queue_curator(cur, new_id, candidate_id, verdict)
                log.info("Jev curator: %r vs entity %s (score %.2f) queued",
                         surface, candidate_id, verdict.score)
                return new_id
            log.info("Jev separate %r from entity %s (score %.2f)",
                     surface, candidate_id, verdict.score)
            return _create_entity(cur, surface, entity_type)
        # verdict is None (call failed / disabled mid-run): fall back below.

    if fuzzy is not None:
        if semantic_score is not None:
            if semantic_score >= 0.90:
                add_alias(cur, fuzzy[0], surface, source="embedding")
                _set_type_if_missing(cur, fuzzy[0], entity_type)
                log.info("Embedding merge %r -> entity %s (cosine %.3f)",
                         surface, fuzzy[0], semantic_score)
                return fuzzy[0]
            new_id = _create_entity(cur, surface, entity_type)
            cur.execute(
                "INSERT INTO curator_queue (entity_id, candidate_id, score, sidecars, reason) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (entity_id, candidate_id) DO NOTHING",
                (new_id, fuzzy[0], semantic_score,
                 json.dumps({"cosine": round(semantic_score, 4)}),
                 "Semantic embedding candidate (borderline cosine)"),
            )
            log.info("Embedding curator: %r vs entity %s (cosine %.3f) queued",
                     surface, fuzzy[0], semantic_score)
            return new_id
        _set_type_if_missing(cur, fuzzy[0], entity_type)
        return fuzzy[0]

    return _create_entity(cur, surface, entity_type)


def _document_terms(cur, document_id: int) -> dict[str, DefinedTerm]:
    """Defined terms of one document, anchored to its extracted mentions (D24),
    plus the terms it defines for itself ("we", "the Company"; D28)."""
    cur.execute("SELECT raw_text FROM documents WHERE id = %s", (document_id,))
    row = cur.fetchone()
    if not row or not row[0]:
        return {}
    cur.execute(
        "SELECT char_start, char_end, surface_form, entity_type FROM mentions "
        "WHERE document_id = %s",
        (document_id,),
    )
    mentions = cur.fetchall()
    terms = defined_term_map(row[0], mentions)
    ref = find_self_reference(row[0])
    if ref is not None:
        for surface, name in term_map(ref).items():
            terms.setdefault(surface, DefinedTerm(surface, name, "ORG", ref.position))
    alias_map = collapse_surface_aliases(
        [(surface, etype) for _s, _e, surface, etype in mentions],
        self_short=ref.short if ref else None,
        self_name=ref.name if ref else None,
    )
    for short, canon in alias_map.items():
        terms.setdefault(short, DefinedTerm(short, canon, None, 0))
    return terms


def resolve_unresolved(config: Config | None = None) -> int:
    """Link every unresolved mention to a canonical entity. Returns count.

    A mention of a short form its document defines (``Long-Term Benefit Trust
    ("LTBT")``) resolves as the long form, so both surfaces share one entity.
    The definition stays scoped to its document; no alias is written (D24).
    Each link re-votes the entity's type from its mentions so far, so later
    alignment calls see the majority type, not the first mention's (D27).
    """
    config = config or load_config()
    client = SystemOneClient(config)
    embed_client = None
    if config.embeddings_enabled:
        from .embeddings import EmbeddingClient
        embed_client = EmbeddingClient(config)
        log.info("Semantic embedding retrieval enabled (%s, model %s)", embed_client.url, embed_client.model)
    if client.enabled:
        log.info("Jev entity alignment enabled (%s, model %s)", client.url, client.model)
    else:
        log.info("Jev disabled (no API key); using exact/alias/trigram%s",
                 "+embedding" if embed_client else " only")

    linked = 0
    retyped = 0
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT m.id, m.surface_form, m.entity_type, m.document_id, m.char_start "
            "FROM mentions m WHERE m.entity_id IS NULL ORDER BY m.id"
        )
        rows = cur.fetchall()
        total = len(rows)
        terms_by_doc: dict[int, dict[str, DefinedTerm]] = {}
        term_links = 0
        for index, (mention_id, surface, entity_type, document_id, char_start) in enumerate(
            rows, start=1
        ):
            if document_id not in terms_by_doc:
                terms_by_doc[document_id] = _document_terms(cur, document_id)
                if terms_by_doc[document_id]:
                    log.info("Document %s defines %d term(s)", document_id,
                             len(terms_by_doc[document_id]))
            term = terms_by_doc[document_id].get(normalize_surface(surface))
            if term is not None:
                surface = term.long
                entity_type = term.long_type or entity_type
                term_links += 1
            entity_id = ensure_entity(
                cur, surface, entity_type,
                client=client, document_id=document_id, char_start=char_start,
                embed_client=embed_client, embed_threshold=config.embed_candidate_threshold,
            )
            cur.execute(
                "UPDATE mentions SET entity_id = %s WHERE id = %s", (entity_id, mention_id)
            )
            if revote_entity(cur, entity_id) is not None:
                retyped += 1
            linked += 1
            if index % RESOLVE_COMMIT_EVERY == 0:
                conn.commit()
                log.info("Resolved %d/%d mentions", index, total)
        conn.commit()
    if term_links:
        log.info("Linked %d mention(s) through defined terms", term_links)
    if retyped:
        log.info("Majority vote changed an entity type %d time(s)", retyped)
    log.info("Resolved %d mentions", linked)
    return linked


def entity_for_surface_in_doc(cur, surface: str, document_id: int) -> int | None:
    """Entity already linked to this surface in this document, if any."""
    cur.execute(
        "SELECT entity_id FROM mentions "
        "WHERE document_id = %s AND surface_form ILIKE %s AND entity_id IS NOT NULL "
        "ORDER BY id LIMIT 1",
        (document_id, surface),
    )
    row = cur.fetchone()
    if row:
        return row[0]
    cleaned = normalize_surface(surface)
    if cleaned:
        cur.execute(
            "SELECT entity_id FROM mentions "
            "WHERE document_id = %s "
            "AND btrim(regexp_replace(surface_form, E'\\\\s+', ' ', 'g')) ILIKE %s "
            "AND entity_id IS NOT NULL ORDER BY id LIMIT 1",
            (document_id, cleaned),
        )
        row = cur.fetchone()
    return row[0] if row else None


def list_curator_queue(config: Config | None = None, limit: int = 100) -> list[tuple]:
    """Pending uncertain pairs routed by Jev alignment (score == 1)."""
    config = config or load_config()
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT q.id, e.canonical_name, e.entity_type,
                   c.canonical_name, c.entity_type, q.score, q.sidecars
            FROM curator_queue q
            JOIN entities e ON e.id = q.entity_id
            JOIN entities c ON c.id = q.candidate_id
            WHERE q.status = 'pending'
            ORDER BY q.id
            LIMIT %s
            """,
            (limit,),
        )
        return cur.fetchall()
