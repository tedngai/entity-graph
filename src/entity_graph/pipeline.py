"""End-to-end orchestration: ingest -> extract -> resolve -> build."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .chunking import Chunk, chunk_document, chunk_text
from .config import Config, load_config
from .coordination import expand_coordination
from .db import connect
from .doc_profiles import get_document_profile
from .extract.base import (
    ExtractionResult,
    Extractor,
    Mention,
    RelationProposal,
    get_extractor,
    is_excluded_type,
)
from .graph_store import build_from_proposals, record_mention, record_proposal
from .ingest import ingest_directory
from .resolve import ensure_entity, resolve_unresolved
from .self_reference import SelfReference, find_self_reference, rewrite

log = logging.getLogger(__name__)

# Distinct evidence quotes kept per (source, target, relation) across windows.
# The extractor's most confident window is not always the one that states
# the claim, and the gate judges each quote on its own (D32).
EVIDENCE_PER_RELATION = 3
# Reader calls in flight while GLiNER reads the next windows (D33).
READER_WORKERS = 4


def _rebase_mention(mention: Mention, chunk: Chunk) -> Mention | None:
    """Translate a chunk-relative mention into document coordinates.

    Returns None when the mention cannot be anchored (bad offsets and surface
    not found in the chunk), so no unverifiable provenance is ever stored.
    """
    s, e = mention.start, mention.end
    if 0 <= s < e <= len(chunk.text) and chunk.text[s:e] == mention.surface:
        return replace(mention, start=chunk.start + s, end=chunk.start + e)
    if mention.surface:
        idx = chunk.text.find(mention.surface)
        if idx >= 0:
            return replace(
                mention,
                start=chunk.start + idx,
                end=chunk.start + idx + len(mention.surface),
            )
    return None


def _relation_reader(config: Config):
    """The LLM relation reader when ``RELATION_READER`` asks for it (D33)."""
    if config.relation_reader in ("", "off"):
        return None
    from .extract.relation_reader import RelationReader

    reader = RelationReader(get_document_profile(config.doc_profile).ontology)
    if not reader.enabled:
        log.warning("RELATION_READER=%s but no LLM key; reader off", config.relation_reader)
        return None
    return reader


def _extract_window(extractor: Extractor, text: str, doc_key: str,
                    ref: SelfReference | None, reader=None) -> ExtractionResult:
    """Extract one window, add the LLM reader's relations among its entities
    (D33), then copy relations across coordinated lists (D30)."""
    result = _read_window(extractor, text, doc_key, ref)
    if reader is not None:
        result = _add_read(result, _read_relations(reader, text, result, ref))
    return expand_coordination(result, text)


def _read_relations(reader, text: str, result: ExtractionResult,
                    ref: SelfReference | None) -> list[RelationProposal]:
    return reader.read(text, result.mentions, ref.short if ref else None,
                       ref.terms if ref else ())


def _add_read(result: ExtractionResult, read: list[RelationProposal]) -> ExtractionResult:
    """GLiNER's relations plus the reader's, one per (source, target, relation, quote)."""
    seen = {(r.source_surface, r.target_surface, r.relation, r.evidence)
            for r in result.relations}
    extra = [r for r in read
             if (r.source_surface, r.target_surface, r.relation, r.evidence) not in seen]
    return replace(result, relations=[*result.relations, *extra])


def _read_window(extractor: Extractor, text: str, doc_key: str,
                 ref: SelfReference | None) -> ExtractionResult:
    """Extract one window; with a self-reference, also extract the rewritten
    text, map its mentions and evidence back to the original, and keep both
    readings (D28). Neither wins everywhere: "our Chief Financial Officer"
    needs the name, but "our audit committee" read as "CoreWeave's audit
    committee" pulls the member edge onto the company.

    An extractor that ``reads_self_reference`` (the LLM-only backend, D34) is
    told who "we" is instead and reads the window once."""
    if getattr(extractor, "reads_self_reference", False):
        return extractor.extract(text, doc_key, ref.short if ref else None,
                                 ref.terms if ref else ())
    plain = extractor.extract(text, doc_key)
    if ref is None:
        return plain
    rw = rewrite(text, ref)
    if not rw.edits:
        return plain
    result = extractor.extract(rw.text, doc_key)
    mentions = list(plain.mentions)
    for mention in result.mentions:
        start, end = rw.span(mention.start, mention.end)
        if 0 <= start < end <= len(text):
            mentions.append(replace(mention, surface=text[start:end], start=start, end=end))

    def original(quote: str) -> str:
        idx = rw.text.find(quote) if quote else -1
        if idx < 0:
            return quote
        start, end = rw.span(idx, idx + len(quote))
        return text[start:end]

    relations = list(plain.relations)
    for proposal in result.relations:
        # The author keeps its name as the surface, so build resolves it to
        # the author; other surfaces and the evidence revert to the original.
        source = proposal.source_surface
        target = proposal.target_surface
        relations.append(replace(
            proposal,
            source_surface=source if source == ref.short else original(source),
            target_surface=target if target == ref.short else original(target),
            evidence=original(proposal.evidence),
        ))
    # Both readings find most spans and pairs; keep one of each.
    unique_mentions = {(m.surface, m.start, m.end, m.entity_type): m for m in mentions}
    unique_relations = {}
    for proposal in relations:
        key = (proposal.source_surface, proposal.target_surface, proposal.relation)
        prev = unique_relations.get(key)
        if prev is None or proposal.confidence > prev.confidence:
            unique_relations[key] = proposal
    return ExtractionResult(doc_key=result.doc_key, mentions=list(unique_mentions.values()),
                            relations=list(unique_relations.values()))


def extract_document(extractor: Extractor, text: str, doc_key: str,
                     config: Config, ref: SelfReference | None = None) -> ExtractionResult:
    """Run the extractor over a document, chunking long texts into windows.

    Short documents (a single window) go straight to the extractor. Longer
    documents are extracted window by window, skipping windows the document
    profile marks as boilerplate (D26), and the results merged: mention
    offsets are rebased to the full document and overlap-induced duplicates are
    collapsed (mentions by span; relations by (source, target, relation), keeping
    up to ``EVIDENCE_PER_RELATION`` distinct evidence quotes, D32).
    When the document defines who "we" is, each window is extracted with
    those terms replaced by the author's name (D28); pass ``ref`` to use a
    definition found elsewhere in the document.
    """
    ref = ref or find_self_reference(text)
    chunks = chunk_document(text, config)
    # The LLM-only backend already reads relations; the reader would repeat it.
    reader = None if getattr(extractor, "reads_self_reference", False) else _relation_reader(config)
    if len(chunks) <= 1:
        return _extract_window(extractor, text, doc_key, ref, reader)

    log.info("Chunked %s into %d sentence windows", doc_key or "document", len(chunks))
    profile = get_document_profile(config.doc_profile)
    mentions: dict[tuple, Mention] = {}
    relations: dict[tuple, dict[str, RelationProposal]] = {}
    skipped = 0
    windows = []
    # A network-bound extractor (the LLM-only backend) reads windows in the
    # pool too; GLiNER reads them here while the pool holds reader calls.
    concurrent = getattr(extractor, "concurrent", False)
    pool = ThreadPoolExecutor(READER_WORKERS) if reader is not None or concurrent else None
    for chunk in chunks:
        if profile.skips(chunk.text):
            skipped += 1
            continue
        if concurrent:
            result = pool.submit(_read_window, extractor, chunk.text, doc_key, ref)
        else:
            result = _read_window(extractor, chunk.text, doc_key, ref)
        future = pool.submit(_read_relations, reader, chunk.text, result, ref) if reader else None
        windows.append((chunk, result, future))
    if pool is not None:
        pool.shutdown(wait=True)
        from .extract.relation_reader import USAGE

        log.info("LLM totals so far: %s", USAGE)
    for chunk, result, future in windows:
        if concurrent:
            result = result.result()
        if future is not None:
            result = _add_read(result, future.result())
        result = expand_coordination(result, chunk.text)
        for mention in result.mentions:
            rebased = _rebase_mention(mention, chunk)
            if rebased is None:
                log.debug("Dropping unanchorable mention %r in %s", mention.surface, doc_key)
                continue
            key = (rebased.surface, rebased.start, rebased.end, rebased.entity_type)
            prev = mentions.get(key)
            if prev is None or rebased.confidence > prev.confidence:
                mentions[key] = rebased
        for proposal in result.relations:
            key = (proposal.source_surface, proposal.target_surface, proposal.relation)
            quotes = relations.setdefault(key, {})
            prev = quotes.get(proposal.evidence)
            if prev is None or proposal.confidence > prev.confidence:
                quotes[proposal.evidence] = proposal

    if skipped:
        log.info("Skipped %d boilerplate window(s) (profile %s)", skipped, profile.name)
    kept = [
        proposal
        for quotes in relations.values()
        for proposal in sorted(quotes.values(), key=lambda p: -p.confidence)[:EVIDENCE_PER_RELATION]
    ]
    return ExtractionResult(doc_key=doc_key, mentions=list(mentions.values()), relations=kept)


def filter_extraction(result: ExtractionResult, exclude: frozenset[str] | set[str]) -> ExtractionResult:
    """Drop mentions and relation proposals whose ontology type is excluded.

    Excluded types (default: DATE) are not graph nodes. Their surface still
    appears inside fact evidence quotes, so no provenance is lost. Proposals
    are dropped only when an endpoint type is *known* to be excluded; a
    proposal with an untyped endpoint is kept (a backend that does not type
    endpoints cannot be filtered here).
    """
    if not exclude:
        return result
    mentions = [
        m for m in result.mentions if not is_excluded_type(m.entity_type, exclude)
    ]
    relations = [
        r for r in result.relations
        if not is_excluded_type(r.source_type, exclude)
        and not is_excluded_type(r.target_type, exclude)
    ]
    return ExtractionResult(doc_key=result.doc_key, mentions=mentions, relations=relations)


def extract_documents(config: Config | None = None, force: bool = False) -> int:
    """Run the configured extractor over documents lacking mentions."""
    config = config or load_config()
    extractor = get_extractor(config.extraction_backend, config)
    processed = 0
    with connect(config) as conn, conn.cursor() as cur:
        # Structured table imports (CSV/JSON via ingest-table) already emit
        # entities, facets, and facts directly; do not mine raw CSV text as prose.
        unstructured_filter = (
            "COALESCE((d.metadata->>'structured')::boolean, FALSE) = FALSE "
            "AND COALESCE(d.content_type, '') NOT IN ('csv', 'tsv', 'json', 'jsonl')"
        )
        if force:
            cur.execute(
                f"SELECT d.id, d.doc_key, d.raw_text FROM documents d "
                f"WHERE {unstructured_filter} ORDER BY d.id"
            )
        else:
            cur.execute(
                f"SELECT d.id, d.doc_key, d.raw_text FROM documents d "
                f"WHERE {unstructured_filter} "
                f"AND NOT EXISTS (SELECT 1 FROM mentions m WHERE m.document_id = d.id) "
                f"ORDER BY d.id"
            )
        for doc_id, doc_key, text in cur.fetchall():
            if not text:
                continue
            log.info("Extracting %s with backend %r", doc_key, extractor.name)
            result = extract_document(extractor, text, doc_key, config)
            result = filter_extraction(result, config.exclude_entity_types)
            for mention in result.mentions:
                record_mention(cur, doc_id, mention.surface, mention.start, mention.end,
                               mention.entity_type, extractor.name, mention.confidence)
            for proposal in result.relations:
                record_proposal(cur, doc_id, proposal.source_surface, proposal.target_surface,
                                proposal.relation, proposal.evidence,
                                proposal.extractor or extractor.name,
                                proposal.confidence, proposal.source_type, proposal.target_type)
            processed += 1
    return processed


def build(config: Config | None = None, validate: bool = True) -> int:
    """Promote staged proposals into relationships + facts."""
    return build_from_proposals(config, validate=validate)


def run_pipeline(input_dir: str | Path, config: Config | None = None,
                 validate: bool = True) -> dict:
    """Full pipeline: ingest, extract, resolve mentions, build relationships."""
    config = config or load_config()
    docs = ingest_directory(input_dir, config)
    extracted = extract_documents(config)
    resolved = resolve_unresolved(config)
    edges = build(config, validate=validate)

    summary = {
        "documents_ingested": len(docs),
        "documents_extracted": extracted,
        "mentions_resolved": resolved,
        "relationships_built": edges,
    }
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM entities")
        summary["entities_total"] = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM facts WHERE is_current")
        summary["facts_total"] = cur.fetchone()[0]
    return summary
