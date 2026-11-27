"""OpenAI-compatible embeddings client, vector storage, and hybrid GraphRAG search (D53).

Embeddings act as a fast semantic retriever alongside PostgreSQL ``pg_trgm``:
  1. Candidate generation for entity resolution (catches acronyms and semantic
     equivalents that character trigrams miss before handing pairs to a decision
     model or curator queue).
  2. Hybrid GraphRAG search (`entity-graph search`): vector retrieval finds the
     best matching entities and facts, then expands 1-hop verified graph edges,
     attached facets, and assessments.

Vectors are stored in standard PostgreSQL ``REAL[]`` columns (migration 008) so
deployment works on any Postgres server (with or without ``pgvector``) and across
any model dimension with zero schema migrations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .config import Config, load_config
from .db import connect
from .facets import get_entity_facets

log = logging.getLogger(__name__)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; returns 0.0 on empty or zero-norm vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        xf = float(x)
        yf = float(y)
        dot += xf * yf
        na += xf * xf
        nb += yf * yf
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def top_k_similar(
    query_vec: Sequence[float],
    candidates: Sequence[tuple[Any, Sequence[float]]],
    *,
    threshold: float = 0.0,
    limit: int = 10,
) -> list[tuple[Any, float]]:
    """Return ``[(item, similarity), ...]`` sorted descending; uses numpy if installed."""
    if not query_vec or not candidates or limit <= 0:
        return []
    qdim = len(query_vec)
    valid = [(item, vec) for item, vec in candidates if len(vec) == qdim]
    if not valid:
        return []

    try:
        import numpy as np

        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0.0:
            return []
        mat = np.asarray([vec for _, vec in valid], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1)
        denom = norms * q_norm
        sims = np.where(denom > 0.0, (mat @ q) / np.where(denom > 0.0, denom, 1.0), 0.0)
        scored = [
            (valid[i][0], float(sims[i]))
            for i in range(len(valid))
            if float(sims[i]) >= threshold
        ]
    except ImportError:
        scored = []
        for item, vec in valid:
            sim = cosine_similarity(query_vec, vec)
            if sim >= threshold:
                scored.append((item, sim))

    scored.sort(key=lambda pair: -pair[1])
    return scored[:limit]


class EmbeddingClient:
    """Minimal OpenAI-compatible ``POST /v1/embeddings`` client (stdlib HTTP)."""

    def __init__(self, config: Config) -> None:
        self.url = config.embed_url.strip()
        self.model = config.embed_model.strip()
        self.api_key = config.embed_api_key
        self.timeout = config.embed_timeout
        self.batch_size = max(1, int(config.embed_batch_size))
        self.referer = config.openrouter_referer
        self.title = config.openrouter_title

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.model)

    def _post_batch(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.referer:
            headers["HTTP-Referer"] = self.referer
        if self.title:
            headers["X-Title"] = self.title
        payload = {"model": self.model, "input": texts}
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError(
                f"Embedding endpoint {self.url} returned unexpected payload shape "
                f"(expected {len(texts)} vectors)"
            )
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        return [[float(v) for v in item["embedding"]] for item in ordered]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.enabled:
            raise RuntimeError("Embeddings endpoint is not configured (set embed_url and embed_model)")
        items = [str(t) for t in texts]
        if not items:
            return []
        out: list[list[float]] = []
        for i in range(0, len(items), self.batch_size):
            out.extend(self._post_batch(items[i : i + self.batch_size]))
        return out


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _entity_text(name: str, etype: str | None, aliases: Sequence[str], relations: Sequence[str]) -> str:
    parts = [f"{name} ({etype or 'ENTITY'})"]
    other_aliases = [a for a in aliases if a.casefold() != name.casefold()]
    if other_aliases:
        parts.append(f"aliases: {', '.join(other_aliases[:6])}")
    if relations:
        parts.append(f"facts: {'; '.join(relations[:8])}")
    return " | ".join(parts)


def embed_graph(config: Config | None = None, *, force: bool = False) -> dict[str, int]:
    """Compute and upsert embeddings for live entities and current facts (idempotent)."""
    config = config or load_config()
    client = EmbeddingClient(config)
    if not client.enabled:
        raise RuntimeError(
            "No embedding endpoint configured. Set embeddings.url/model in entity_graph.yaml "
            "or EMBED_URL / EMBED_MODEL in environment."
        )

    entities_embedded = 0
    entities_skipped = 0
    facts_embedded = 0
    facts_skipped = 0

    with connect(config) as conn, conn.cursor() as cur:
        # 1. Live entities
        cur.execute(
            """
            SELECT e.id, e.canonical_name, e.entity_type,
                   COALESCE(array_agg(DISTINCT a.alias) FILTER (WHERE a.alias IS NOT NULL), '{}')
            FROM entities e
            LEFT JOIN entity_aliases a ON a.entity_id = e.id
            WHERE e.merged_into IS NULL AND NOT e.is_hidden
            GROUP BY e.id, e.canonical_name, e.entity_type
            ORDER BY e.id
            """
        )
        entity_rows = cur.fetchall()

        cur.execute(
            """
            SELECT r.source_id, r.relation, te.canonical_name
            FROM facts f
            JOIN relationships r ON r.id = f.relationship_id
            JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL
            WHERE f.is_current
            ORDER BY f.id
            """
        )
        rel_snippets: dict[int, list[str]] = {}
        for sid, rel, tname in cur.fetchall():
            rel_snippets.setdefault(int(sid), []).append(f"{rel.lower().replace('_', ' ')} {tname}")

        cur.execute("SELECT entity_id, model, content_hash FROM entity_embeddings")
        existing_ent = {int(r[0]): (r[1], r[2]) for r in cur.fetchall()}

        ent_todo: list[tuple[int, str, str]] = []
        for eid, name, etype, aliases in entity_rows:
            eid = int(eid)
            text = _entity_text(name, etype, aliases or (), rel_snippets.get(eid, ()))
            chash = _sha256(text)
            if not force and existing_ent.get(eid) == (client.model, chash):
                entities_skipped += 1
                continue
            ent_todo.append((eid, text, chash))

        if ent_todo:
            vecs = client.embed([t for _, t, _ in ent_todo])
            for (eid, text, chash), vec in zip(ent_todo, vecs):
                cur.execute(
                    """
                    INSERT INTO entity_embeddings
                        (entity_id, model, dim, content_hash, source_text, embedding, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (entity_id) DO UPDATE
                        SET model = EXCLUDED.model,
                            dim = EXCLUDED.dim,
                            content_hash = EXCLUDED.content_hash,
                            source_text = EXCLUDED.source_text,
                            embedding = EXCLUDED.embedding,
                            updated_at = now()
                    """,
                    (eid, client.model, len(vec), chash, text, vec),
                )
                entities_embedded += 1

        # 2. Current facts
        cur.execute(
            """
            SELECT f.id, se.canonical_name, r.relation, te.canonical_name, f.evidence_text
            FROM facts f
            JOIN relationships r ON r.id = f.relationship_id
            JOIN entities se ON se.id = r.source_id AND se.merged_into IS NULL AND NOT se.is_hidden
            JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL AND NOT te.is_hidden
            WHERE f.is_current
            ORDER BY f.id
            """
        )
        fact_rows = cur.fetchall()
        cur.execute("SELECT fact_id, model, content_hash FROM fact_embeddings")
        existing_fact = {int(r[0]): (r[1], r[2]) for r in cur.fetchall()}

        fact_todo: list[tuple[int, str, str]] = []
        for fid, sname, rel, tname, ev in fact_rows:
            fid = int(fid)
            text = f"{sname} {rel.lower().replace('_', ' ')} {tname}"
            if ev:
                text = f"{text} — {ev}"
            chash = _sha256(text)
            if not force and existing_fact.get(fid) == (client.model, chash):
                facts_skipped += 1
                continue
            fact_todo.append((fid, text, chash))

        if fact_todo:
            vecs = client.embed([t for _, t, _ in fact_todo])
            for (fid, text, chash), vec in zip(fact_todo, vecs):
                cur.execute(
                    """
                    INSERT INTO fact_embeddings
                        (fact_id, model, dim, content_hash, source_text, embedding, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (fact_id) DO UPDATE
                        SET model = EXCLUDED.model,
                            dim = EXCLUDED.dim,
                            content_hash = EXCLUDED.content_hash,
                            source_text = EXCLUDED.source_text,
                            embedding = EXCLUDED.embedding,
                            updated_at = now()
                    """,
                    (fid, client.model, len(vec), chash, text, vec),
                )
                facts_embedded += 1

    summary = {
        "model": client.model,
        "entities_embedded": entities_embedded,
        "entities_skipped": entities_skipped,
        "facts_embedded": facts_embedded,
        "facts_skipped": facts_skipped,
    }
    log.info("Embed summary: %s", summary)
    return summary


def find_semantic_candidate(
    cur,
    surface: str,
    *,
    entity_type: str | None = None,
    embed_client: EmbeddingClient | None = None,
    threshold: float = 0.72,
) -> tuple[int, str, str | None, float] | None:
    """Return ``(entity_id, canonical_name, entity_type, cosine)`` for the closest stored entity."""
    if embed_client is None or not embed_client.enabled:
        return None
    cur.execute(
        "SELECT 1 FROM information_schema.tables "
        "WHERE table_schema = current_schema() AND table_name = 'entity_embeddings'"
    )
    if not cur.fetchone():
        return None

    sql = (
        "SELECT e.id, e.canonical_name, e.entity_type, ee.embedding "
        "FROM entity_embeddings ee "
        "JOIN entities e ON e.id = ee.entity_id "
        "WHERE e.merged_into IS NULL AND NOT e.is_hidden AND ee.model = %s"
    )
    params: list[Any] = [embed_client.model]
    if entity_type:
        sql += " AND (e.entity_type IS NULL OR e.entity_type = %s)"
        params.append(entity_type)
    cur.execute(sql, params)
    rows = cur.fetchall()
    if not rows:
        return None

    query_text = f"{surface} ({entity_type})" if entity_type else surface
    try:
        qvec = embed_client.embed([query_text])[0]
    except Exception as exc:
        log.warning("Semantic candidate embed failed for %r: %s", surface, exc)
        return None

    candidates = [((int(r[0]), str(r[1]), r[2]), r[3]) for r in rows]
    hits = top_k_similar(qvec, candidates, threshold=threshold, limit=1)
    if not hits:
        return None
    (eid, cname, ctype), score = hits[0]
    return eid, cname, ctype, score


@dataclass(frozen=True)
class SearchResult:
    """Grounded hybrid search output combining vector hits + 1-hop graph neighborhood."""

    query: str
    mode: str  # "hybrid_vector" or "trigram_fallback"
    entities: list[dict[str, Any]]
    facts: list[dict[str, Any]]


def hybrid_search(
    config: Config | None,
    query: str,
    *,
    top_k: int = 8,
    hops: int = 1,
) -> SearchResult:
    """Search the graph semantically (when embeddings are enabled) or via pg_trgm fallback."""
    config = config or load_config()
    client = EmbeddingClient(config)
    use_vector = False
    qvec: list[float] | None = None

    with connect(config) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_name = 'entity_embeddings'"
        )
        has_table = bool(cur.fetchone())

        matched_entities: list[tuple[int, str, str | None, float]] = []
        matched_facts: list[dict[str, Any]] = []

        if client.enabled and has_table:
            cur.execute("SELECT count(*) FROM entity_embeddings WHERE model = %s", (client.model,))
            if int(cur.fetchone()[0]) > 0:
                use_vector = True
                qvec = client.embed([query])[0]

        if use_vector and qvec is not None:
            cur.execute(
                """
                SELECT e.id, e.canonical_name, e.entity_type, ee.embedding
                FROM entity_embeddings ee
                JOIN entities e ON e.id = ee.entity_id
                WHERE e.merged_into IS NULL AND NOT e.is_hidden AND ee.model = %s
                """,
                (client.model,),
            )
            ent_cands = [((int(r[0]), str(r[1]), r[2]), r[3]) for r in cur.fetchall()]
            for (eid, ename, etype), sim in top_k_similar(qvec, ent_cands, threshold=0.20, limit=top_k):
                matched_entities.append((eid, ename, etype, sim))

            cur.execute(
                """
                SELECT f.id, se.canonical_name, r.relation, te.canonical_name,
                       f.evidence_text, fe.embedding
                FROM fact_embeddings fe
                JOIN facts f ON f.id = fe.fact_id AND f.is_current
                JOIN relationships r ON r.id = f.relationship_id
                JOIN entities se ON se.id = r.source_id AND se.merged_into IS NULL AND NOT se.is_hidden
                JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL AND NOT te.is_hidden
                WHERE fe.model = %s
                """,
                (client.model,),
            )
            fact_cands = [
                (
                    {
                        "fact_id": int(r[0]),
                        "source": r[1],
                        "relation": r[2],
                        "target": r[3],
                        "evidence": r[4] or "",
                    },
                    r[5],
                )
                for r in cur.fetchall()
            ]
            for fdict, sim in top_k_similar(qvec, fact_cands, threshold=0.20, limit=top_k):
                matched_facts.append({**fdict, "similarity": round(sim, 4), "via": "vector"})
        else:
            # Graceful trigram / ILIKE fallback when embeddings are disabled or not yet computed.
            like = f"%{query}%"
            cur.execute(
                """
                SELECT e.id, e.canonical_name, e.entity_type,
                       GREATEST(similarity(e.canonical_name, %s),
                                CASE WHEN e.canonical_name ILIKE %s THEN 0.5 ELSE 0.0 END) AS sim
                FROM entities e
                WHERE e.merged_into IS NULL AND NOT e.is_hidden
                  AND (similarity(e.canonical_name, %s) > 0.15 OR e.canonical_name ILIKE %s)
                ORDER BY sim DESC, e.id
                LIMIT %s
                """,
                (query, like, query, like, top_k),
            )
            for eid, ename, etype, sim in cur.fetchall():
                matched_entities.append((int(eid), str(ename), etype, float(sim)))

            cur.execute(
                """
                SELECT f.id, se.canonical_name, r.relation, te.canonical_name,
                       f.evidence_text,
                       GREATEST(similarity(COALESCE(f.statement, ''), %s),
                                similarity(COALESCE(f.evidence_text, ''), %s)) AS sim
                FROM facts f
                JOIN relationships r ON r.id = f.relationship_id
                JOIN entities se ON se.id = r.source_id AND se.merged_into IS NULL AND NOT se.is_hidden
                JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL AND NOT te.is_hidden
                WHERE f.is_current
                  AND (f.statement ILIKE %s OR f.evidence_text ILIKE %s
                       OR similarity(COALESCE(f.statement, ''), %s) > 0.15)
                ORDER BY sim DESC, f.id
                LIMIT %s
                """,
                (query, query, like, like, query, top_k),
            )
            for fid, sname, rel, tname, ev, sim in cur.fetchall():
                matched_facts.append({
                    "fact_id": int(fid),
                    "source": sname,
                    "relation": rel,
                    "target": tname,
                    "evidence": ev or "",
                    "similarity": round(float(sim), 4),
                    "via": "trigram",
                })

        # Hydrate matched entities with facets, assessments, and 1-hop graph neighborhood.
        seen_fact_ids = {f["fact_id"] for f in matched_facts}
        hydrated_entities: list[dict[str, Any]] = []
        top_ids = [eid for eid, _, _, _ in matched_entities]

        for eid, ename, etype, sim in matched_entities:
            facets = get_entity_facets(cur, eid)
            cur.execute(
                """
                SELECT spec_name, score, band, coverage
                FROM assessments
                WHERE entity_id = %s AND is_current
                ORDER BY spec_name
                """,
                (eid,),
            )
            assessments = [
                {"spec": r[0], "score": round(float(r[1]), 2), "band": r[2], "coverage": round(float(r[3]), 2)}
                for r in cur.fetchall()
            ]
            hydrated_entities.append({
                "entity_id": eid,
                "name": ename,
                "type": etype,
                "similarity": round(sim, 4),
                "facets": [sf.facet_type for sf in facets],
                "assessments": assessments,
            })

        if hops > 0 and top_ids:
            cur.execute(
                """
                SELECT f.id, se.canonical_name, r.relation, te.canonical_name, f.evidence_text
                FROM facts f
                JOIN relationships r ON r.id = f.relationship_id
                JOIN entities se ON se.id = r.source_id AND se.merged_into IS NULL AND NOT se.is_hidden
                JOIN entities te ON te.id = r.target_id AND te.merged_into IS NULL AND NOT te.is_hidden
                WHERE f.is_current AND (r.source_id = ANY(%s) OR r.target_id = ANY(%s))
                ORDER BY f.id
                LIMIT %s
                """,
                (top_ids[:4], top_ids[:4], top_k * 2),
            )
            for fid, sname, rel, tname, ev in cur.fetchall():
                fid = int(fid)
                if fid in seen_fact_ids:
                    continue
                seen_fact_ids.add(fid)
                matched_facts.append({
                    "fact_id": fid,
                    "source": sname,
                    "relation": rel,
                    "target": tname,
                    "evidence": ev or "",
                    "similarity": None,
                    "via": "graph_1hop",
                })

    return SearchResult(
        query=query,
        mode="hybrid_vector" if use_vector else "trigram_fallback",
        entities=hydrated_entities,
        facts=matched_facts,
    )


def format_search_results(res: SearchResult) -> str:
    lines = [f"=== entity-graph search ({res.mode}) ===", f"Query: {res.query}", ""]
    lines.append(f"MATCHING ENTITIES ({len(res.entities)}):")
    if not res.entities:
        lines.append("  (none)")
    for e in res.entities:
        facets_s = f" facets=[{', '.join(e['facets'])}]" if e["facets"] else ""
        assess_s = ""
        if e["assessments"]:
            top_a = ", ".join(f"{a['spec']}={a['score']:.2f}({a['band']})" for a in e["assessments"][:3])
            assess_s = f" scores=[{top_a}]"
        lines.append(
            f"  - {e['name']} ({e['type']})  sim={e['similarity']:.2f}{facets_s}{assess_s}"
        )

    lines.append("")
    lines.append(f"GROUNDED FACTS & 1-HOP CONTEXT ({len(res.facts)}):")
    if not res.facts:
        lines.append("  (none)")
    for f in res.facts:
        sim_s = f"sim={f['similarity']:.2f}" if f["similarity"] is not None else f["via"]
        lines.append(
            f"  - [#{f['fact_id']} {sim_s}] {f['source']} --{f['relation']}--> {f['target']}"
        )
        if f["evidence"]:
            lines.append(f"      evidence: {f['evidence']}")
    return "\n".join(lines)
