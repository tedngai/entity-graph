"""Tests for the claim layer. No database, no network (AGENTS.md §5)."""

from __future__ import annotations

from entity_graph.claims import (
    Chunk,
    chunk_text,
    coerce_claim,
    locate_quote,
    parse_claims,
)

DOC = (
    "First paragraph about Norwich in 1144.\n\n"
    "Second paragraph, which says the Jews are blood-relations of our Lord, "
    "and then keeps going for a while so the chunker has something to chew on.\n\n"
    "Third paragraph mentions well-poisoning."
)


def test_chunk_offsets_round_trip():
    chunks = chunk_text(DOC, max_chars=120)
    assert chunks, "expected at least one chunk"
    for ch in chunks:
        assert DOC[ch.start : ch.end] == ch.text
        assert ch.start < ch.end


def test_chunk_indices_are_sequential():
    chunks = chunk_text(DOC, max_chars=60)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_long_paragraph_is_split_without_losing_text():
    long_para = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_text(long_para, max_chars=200)
    assert len(chunks) > 1
    for ch in chunks:
        assert long_para[ch.start : ch.end] == ch.text
    joined = "".join(c.text for c in chunks)
    assert "Sentence number 39" in joined


def test_locate_quote_exact():
    span = locate_quote(DOC, "blood-relations of our Lord")
    assert span is not None
    start, end = span
    assert DOC[start:end] == "blood-relations of our Lord"


def test_locate_quote_tolerates_rewrapped_whitespace():
    span = locate_quote(DOC, "the Jews are blood-relations of our Lord")
    assert span is not None
    start, end = span
    assert "blood-relations" in DOC[start:end]


def test_locate_quote_rejects_absent_text():
    assert locate_quote(DOC, "the Pope poisoned the wells of Mainz") is None


def test_locate_quote_rejects_tiny_fragment():
    assert locate_quote(DOC, "the") is None


def test_parse_claims_handles_fenced_json():
    raw = '```json\n{"claims":[{"quote":"x","proposition":"y"}]}\n```'
    assert len(parse_claims(raw)) == 1


def test_parse_claims_handles_leading_prose():
    raw = 'Let me analyse this. {"claims":[{"quote":"x","proposition":"y"}]} Done.'
    assert len(parse_claims(raw)) == 1


def test_parse_claims_empty_on_garbage():
    assert parse_claims("no json here") == []
    assert parse_claims("") == []


def _chunk():
    return Chunk(0, 0, len(DOC), DOC)


def test_coerce_claim_accepts_anchored_claim():
    item = {
        "quote": "the Jews are blood-relations of our Lord",
        "proposition": "Luther asserts Jews are blood-relations of Christ",
        "modality": "asserts",
        "claim_type": "theological",
        "verifiability": "doctrinal",
        "confidence": 0.9,
    }
    row = coerce_claim(item, _chunk(), DOC)
    assert row is not None
    assert DOC[row.char_start : row.char_end] == row.quote
    assert row.modality == "asserts"
    assert row.confidence == 0.9


def test_coerce_claim_drops_unlocatable_quote():
    item = {
        "quote": "a sentence that does not exist in the document at all",
        "proposition": "fabricated",
        "modality": "asserts",
        "claim_type": "rhetoric",
        "verifiability": "rhetorical",
    }
    assert coerce_claim(item, _chunk(), DOC) is None


def test_coerce_claim_rejects_quote_outside_chunk():
    # Quote exists in the document but in a later region than this chunk.
    chunk = Chunk(0, 0, 20, DOC[:20])
    item = {
        "quote": "Third paragraph mentions well-poisoning",
        "proposition": "well-poisoning is mentioned",
        "modality": "asserts",
        "claim_type": "fabricated_tradition",
        "verifiability": "checkable",
    }
    assert coerce_claim(item, chunk, DOC) is None


def test_coerce_claim_coerces_unknown_enums_to_defaults():
    item = {
        "quote": "Third paragraph mentions well-poisoning",
        "proposition": "well-poisoning is mentioned",
        "modality": "speculates wildly",
        "claim_type": "made up type",
        "verifiability": "???",
    }
    row = coerce_claim(item, Chunk(0, 0, len(DOC), DOC), DOC)
    assert row is not None
    assert row.modality == "asserts"
    assert row.claim_type == "rhetoric"
    assert row.verifiability == "checkable"


def test_coerce_claim_rejects_empty_proposition():
    item = {
        "quote": "Third paragraph mentions well-poisoning",
        "proposition": "   ",
        "modality": "asserts",
        "claim_type": "rhetoric",
        "verifiability": "checkable",
    }
    assert coerce_claim(item, Chunk(0, 0, len(DOC), DOC), DOC) is None
