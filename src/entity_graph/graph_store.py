"""Write path (entities / relationships / facts) and NetworkX read path.

Reads must go through v_graph_nodes / v_graph_edges only (merged entities are
excluded there). See docs/ARCHITECTURE.md contracts.
"""

from __future__ import annotations

import logging
from datetime import date

from .config import Config, load_config
from .db import connect
from .doc_profiles import get_document_profile
from .entity_types import entity_types_allow
from .extract.decide import judge_relations as decide_judge_relations
from .extract.gate import awaits_verdict, should_promote
from .extract.base import is_excluded_type
from .extract.jev import (
    RELATION_VALIDATION_THRESHOLD,
    SystemOneClient,
    judge_relations,
)
from .extract.llm_gate import judge_relations as llm_judge_relations
from .extract.ontology import is_symmetric
from .extract.profiles import get_profile
from .resolve import add_alias, entity_for_surface_in_doc, ensure_entity
from .self_reference import find_self_reference
from .temporal import fact_validity

log = logging.getLogger(__name__)


def _judge_rows(
    config: Config,
    client: SystemOneClient | None,
    rows: list,
    *,
    validate: bool = True,
    doc_refs: dict[int, tuple[str, tuple[str, ...]]] | None = None,
) -> dict:
    """Run the configured relation gate (auto | jev | llm | decide).

    ``auto`` preserves historical precedence: Jev when enabled, else Decide.
    ``llm`` runs the independent LLM verification pass (D49).
    """
    if not validate or not rows:
        return {}
    claims = [
        {
            "id": pid,
            "doc_id": doc_id,
            "subject": src,
            "relation": relation,
            "object": dst,
            "evidence": evidence or "",
            "source_type": source_type or "",
            "target_type": target_type or "",
        }
        for pid, doc_id, src, dst, relation, evidence, _ex, _conf, source_type, target_type in rows
    ]
    backend = (config.gate_backend or "auto").strip().lower()
    specs = get_document_profile(config.doc_profile).ontology.relation_specs

    if backend == "llm":
        # Group by document so each document passes its own self-reference.
        by_doc: dict[int, list[dict]] = {}
        for claim in claims:
            by_doc.setdefault(int(claim["doc_id"]), []).append(claim)
        verdicts: dict = {}
        for doc_id, doc_claims in by_doc.items():
            self_name, self_terms = (doc_refs or {}).get(doc_id, (None, ()))
            verdicts.update(
                llm_judge_relations(
                    doc_claims,
                    config=config,
                    specs=specs,
                    self_name=self_name,
                    self_terms=self_terms,
                )
            )
        log.info("LLM gate judged %d/%d relation proposals", len(verdicts), len(rows))
        return verdicts

    if backend == "decide":
        verdicts = decide_judge_relations(
            claims, model=config.decide_model, device=config.decide_device, specs=specs,
        )
        if verdicts:
            log.info("Decide judged %d/%d relation proposals", len(verdicts), len(rows))
        return verdicts

    if client is not None and client.enabled:
        verdicts = judge_relations(
            client, claims, profile=get_profile(config.systemone_profile)
        )
        log.info("Jev judged %d/%d relation proposals", len(verdicts), len(rows))
        return verdicts

    if backend == "jev":
        log.warning("GATE_BACKEND=jev but no SystemOne key is configured.")
        return {}

    verdicts = decide_judge_relations(
        claims, model=config.decide_model, device=config.decide_device, specs=specs,
    )
    if verdicts:
        log.info("Decide judged %d/%d relation proposals", len(verdicts), len(rows))
    return verdicts


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------

def record_mention(cur, document_id: int, surface_form: str, char_start: int,
                   char_end: int, entity_type: str, extractor: str,
                   confidence: float) -> int:
    cur.execute(
        """
        INSERT INTO mentions
            (document_id, surface_form, char_start, char_end, entity_type, extractor, confidence)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (document_id, surface_form, char_start, char_end, entity_type, extractor, confidence),
    )
    return cur.fetchone()[0]


def record_proposal(cur, document_id: int, source_surface: str, target_surface: str,
                    relation: str, evidence: str, extractor: str, confidence: float,
                    source_type: str = "", target_type: str = "") -> int:
    """Stage a candidate relation; `build` promotes it to relationship + fact."""
    cur.execute(
        """
        INSERT INTO relation_proposals
            (document_id, source_surface, target_surface, relation, evidence_text,
             extractor, confidence, source_type, target_type)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (document_id, source_surface, target_surface, relation, evidence, extractor,
         confidence, source_type or None, target_type or None),
    )
    return cur.fetchone()[0]


def upsert_entity(cur, canonical_name: str, entity_type: str | None = None) -> int:
    return ensure_entity(cur, canonical_name, entity_type)


def upsert_relationship(cur, source_id: int, target_id: int, relation: str,
                        is_directed: bool = True) -> int:
    cur.execute(
        """
        INSERT INTO relationships (source_id, target_id, relation, is_directed)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (source_id, target_id, relation) DO UPDATE
            SET relation = EXCLUDED.relation
        RETURNING id
        """,
        (source_id, target_id, relation, is_directed),
    )
    return cur.fetchone()[0]


def record_fact(cur, relationship_id: int, document_id: int, statement: str,
                evidence_text: str, extractor: str, confidence: float,
                valid_from: date | None = None, valid_to: date | None = None) -> int:
    cur.execute(
        """
        INSERT INTO facts
            (relationship_id, document_id, statement, evidence_text, extractor,
             confidence, valid_from, valid_to)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (relationship_id, document_id, statement, evidence_text, extractor,
         confidence, valid_from, valid_to),
    )
    return cur.fetchone()[0]


def build_from_proposals(config: Config | None = None, validate: bool = True) -> int:
    """Promote pending relation_proposals into relationships + facts.

    Surfaces are resolved against mentions of the same document first, then
    through ensure_entity (exact/alias/trigram). When ``validate`` is set, Jev
    (if a key is configured) or GLiNER2.5-Decide (local, no key) judges each
    pending proposal. A refuted claim is marked ``rejected`` instead of being
    promoted. The Jev assertion cutoff is the frozen constant; modality is an
    argmax. A proposal Jev did not answer (a failed call) stays pending for the
    next build instead of promoting unscored (D22). A relation the endpoints'
    majority-vote entity types do not allow is rejected with gate ``entity_type``
    (D27). Returns the number of edges built.
    """
    config = config or load_config()
    backend = (config.gate_backend or "auto").strip().lower()
    client = SystemOneClient(config) if (validate and backend in ("auto", "jev")) else None
    remote_gate = validate and (
        (backend == "llm" and bool(config.llm_api_key))
        or (client is not None and client.enabled)
    )
    specs = get_document_profile(config.doc_profile).ontology.relation_specs
    built = 0
    awaiting = 0
    type_rejected = 0
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, source_surface, target_surface, relation,
                   evidence_text, extractor, confidence, source_type, target_type
            FROM relation_proposals WHERE status = 'pending' ORDER BY id
            """
        )
        rows = cur.fetchall()
        doc_refs: dict[int, tuple[str, tuple[str, ...]]] = {}
        if validate and backend == "llm" and rows:
            doc_ids = sorted({r[1] for r in rows})
            cur.execute("SELECT id, raw_text FROM documents WHERE id = ANY(%s)", (doc_ids,))
            for did, raw_text in cur.fetchall():
                ref = find_self_reference(raw_text or "")
                if ref is not None:
                    doc_refs[did] = (ref.short, ref.terms)
        verdicts = _judge_rows(config, client, rows, validate=validate, doc_refs=doc_refs)

        for (pid, doc_id, src, dst, relation, evidence, extractor, confidence,
             source_type, target_type) in rows:
            # A proposal whose endpoint is an excluded ontology type (default
            # DATE) is never promoted, so it cannot create a non-node entity.
            if is_excluded_type(source_type, config.exclude_entity_types) or \
                    is_excluded_type(target_type, config.exclude_entity_types):
                cur.execute(
                    "UPDATE relation_proposals SET status = 'rejected', gate = 'type' "
                    "WHERE id = %s",
                    (pid,),
                )
                continue
            judgment = verdicts.get(pid)
            if awaits_verdict(judgment, remote_gate=remote_gate):
                awaiting += 1
                continue
            assertion = judgment.assertion if judgment is not None else None
            modality = judgment.modality if judgment is not None else None
            gate = judgment.source if judgment is not None else None
            if judgment is not None and not should_promote(
                judgment, threshold=RELATION_VALIDATION_THRESHOLD
            ):
                cur.execute(
                    "UPDATE relation_proposals SET status = 'rejected', validation = %s, "
                    "modality = %s, gate = %s WHERE id = %s",
                    (assertion, modality, gate, pid),
                )
                log.info(
                    "%s rejected proposal %s (%s %s %s, assertion=%s, modality=%s)",
                    gate or "gate", pid, src, relation, dst, assertion, modality,
                )
                continue

            src_id = entity_for_surface_in_doc(cur, src, doc_id) or ensure_entity(
                cur, src, source_type
            )
            dst_id = entity_for_surface_in_doc(cur, dst, doc_id) or ensure_entity(
                cur, dst, target_type
            )
            if not entity_types_allow(
                relation, _entity_type(cur, src_id), _entity_type(cur, dst_id), specs
            ):
                # The proposing mention's type was legal, but the entity's
                # majority type is not ("Claude" WORKS_FOR: Claude is a PRODUCT).
                cur.execute(
                    "UPDATE relation_proposals SET status = 'rejected', validation = %s, "
                    "modality = %s, gate = 'entity_type' WHERE id = %s",
                    (assertion, modality, pid),
                )
                type_rejected += 1
                continue
            symmetric = is_symmetric(relation)
            if symmetric and src_id > dst_id:
                # One undirected edge per pair, whichever surface came first.
                src_id, dst_id = dst_id, src_id
            if src_id == dst_id:
                log.debug("Skipping self-relation proposal %s (%s)", pid, src)
            else:
                relationship_id = upsert_relationship(
                    cur, src_id, dst_id, relation, is_directed=not symmetric
                )
                statement = f"{src} {relation.lower().replace('_', ' ')} {dst}"
                valid_from, valid_to = fact_validity(evidence or "", [dst], [src])
                record_fact(cur, relationship_id, doc_id, statement, evidence or "",
                            extractor, confidence, valid_from, valid_to)
                built += 1
            cur.execute(
                "UPDATE relation_proposals SET status = 'promoted', validation = %s, "
                "modality = %s, gate = %s WHERE id = %s",
                (assertion, modality, gate, pid),
            )
    if type_rejected:
        log.info("Rejected %d proposal(s) the endpoint entity types do not allow",
                 type_rejected)
    if awaiting:
        log.warning(
            "%d proposal(s) got no gate verdict and stay pending; run build again "
            "to retry them", awaiting,
        )
    log.info("Built %d relationships from proposals", built)
    return built


def _entity_type(cur, entity_id: int) -> str | None:
    cur.execute("SELECT entity_type FROM entities WHERE id = %s", (entity_id,))
    row = cur.fetchone()
    return row[0] if row else None


def retype_entities(config: Config | None = None, *, retire_facts: bool = False,
                    dry_run: bool = False) -> tuple[list, list]:
    """Re-vote every entity's type and list the facts the new types forbid.

    For databases resolved before majority-vote typing (D27). With
    ``retire_facts`` those facts are set ``is_current = false`` (never
    deleted). Returns ``(type changes, type-illegal facts)``.
    """
    from .entity_types import retype_all, type_illegal_facts

    config = config or load_config()
    specs = get_document_profile(config.doc_profile).ontology.relation_specs
    with connect(config) as conn, conn.cursor() as cur:
        changes = retype_all(cur)
        illegal = type_illegal_facts(cur, specs)
        if retire_facts and illegal:
            cur.execute(
                "UPDATE facts SET is_current = false WHERE id = ANY(%s)",
                ([row[0] for row in illegal],),
            )
        if dry_run:
            conn.rollback()
    return changes, illegal


def _entity_names(cur, entity_id: int) -> list[str]:
    cur.execute(
        "SELECT canonical_name FROM entities WHERE id = %s "
        "UNION SELECT alias FROM entity_aliases WHERE entity_id = %s",
        (entity_id, entity_id),
    )
    return [row[0] for row in cur.fetchall()]


def backfill_fact_dates(config: Config | None = None) -> int:
    """Fill ``valid_from`` / ``valid_to`` on undated facts from their evidence.

    For databases built before facts carried dates (D25). Only facts with both
    dates NULL are touched; returns how many got at least one date.
    """
    config = config or load_config()
    dated = 0
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT f.id, f.evidence_text, r.source_id, r.target_id FROM facts f "
            "JOIN relationships r ON r.id = f.relationship_id "
            "WHERE f.valid_from IS NULL AND f.valid_to IS NULL ORDER BY f.id"
        )
        for fact_id, evidence, source_id, target_id in cur.fetchall():
            valid_from, valid_to = fact_validity(
                evidence or "", _entity_names(cur, target_id), _entity_names(cur, source_id)
            )
            if valid_from is None and valid_to is None:
                continue
            cur.execute(
                "UPDATE facts SET valid_from = %s, valid_to = %s WHERE id = %s",
                (valid_from, valid_to, fact_id),
            )
            dated += 1
    log.info("Dated %d fact(s) from their evidence", dated)
    return dated


# ---------------------------------------------------------------------------
# Read path: Postgres -> NetworkX
# ---------------------------------------------------------------------------

def load_graph(config: Config | None = None):
    """Load the current graph as nx.MultiDiGraph from the graph views."""
    import networkx as nx
    import pandas as pd

    config = config or load_config()
    with connect(config) as conn:
        nodes = pd.read_sql("SELECT * FROM v_graph_nodes", conn)
        edges = pd.read_sql("SELECT * FROM v_graph_edges", conn)

    graph = nx.MultiDiGraph()
    for row in nodes.itertuples(index=False):
        graph.add_node(
            row.id, name=row.name, type=row.type or "MISC",
            description=row.description or "", attributes=row.attributes,
        )
    for row in edges.itertuples(index=False):
        graph.add_edge(
            row.source_id, row.target_id, key=row.relation,
            relation=row.relation, fact_count=row.fact_count,
            attributes=row.attributes,
        )
    log.info("Loaded graph: %d nodes, %d edges", graph.number_of_nodes(),
             graph.number_of_edges())
    return graph
