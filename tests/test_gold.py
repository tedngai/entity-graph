"""Gold fact set and the scorer. No database, no models."""

from pathlib import Path

from entity_graph.eval_facts import (
    evidence_missing,
    load_gold,
    score_predictions,
    threshold_sweep,
)
from entity_graph.extract.jev import RELATION_VALIDATION_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold" / "greengrid_partnership.jsonl"
SAMPLE = ROOT / "data" / "samples" / "greengrid_partnership.txt"


def test_gold_evidence_is_in_the_sample() -> None:
    gold = load_gold(GOLD)
    text = SAMPLE.read_text(encoding="utf-8")
    assert evidence_missing(gold, text) == []
    roles = {fact.role for fact in gold}
    assert roles == {"fact", "nonfact", "trap"}
    assert any(fact.relation == "FOUNDED" and fact.role == "fact" for fact in gold)
    assert any(fact.relation == "ACQUIRED" and fact.role == "trap" for fact in gold)


def test_scorer_counts_aliases_direction_and_leaks() -> None:
    gold = load_gold(GOLD)
    predictions = [
        {"subject": "Maria Chen", "relation": "founded", "object": "GreenGrid Energy",
         "modality": "fact", "assertion": 0.9, "source": "jev"},
        {"subject": "GreenGrid Energy", "relation": "FOUNDED", "object": "Dr. Maria Chen",
         "modality": "not_stated", "assertion": 0.1, "source": "jev"},
        {"subject": "GreenGrid Energy", "relation": "ACQUIRED", "object": "Nordwind Capital",
         "modality": "fact", "assertion": 0.8, "source": "jev"},
        {"subject": "Nordwind Capital", "relation": "INVESTED_IN", "object": "GreenGrid Energy",
         "modality": "forecast", "assertion": 0.95, "source": "jev"},
    ]
    scored = score_predictions(gold, predictions, threshold=RELATION_VALIDATION_THRESHOLD)
    assert scored["threshold_frozen"] is True
    assert scored["extraction"]["matched"] >= 2
    assert scored["fact_gate"]["trap_leaks"] == 1
    assert scored["fact_gate"]["matched"] == 1


def test_sweep_does_not_write_the_cutoff() -> None:
    before = RELATION_VALIDATION_THRESHOLD
    gold = load_gold(GOLD)
    rows = threshold_sweep(gold, [{
        "subject": "Tobias Renner",
        "relation": "LEADS",
        "object": "Nordwind Capital",
        "modality": "fact",
        "assertion": 0.42,
        "source": "jev",
    }])
    assert RELATION_VALIDATION_THRESHOLD == before == 0.5
    by_cutoff = {row["threshold"]: row["matched"] for row in rows}
    assert by_cutoff[0.3] == 1
    assert by_cutoff[0.5] == 0


def test_symmetric_gold_facts_match_either_direction() -> None:
    from entity_graph.eval_facts import GoldFact, matches

    gold = GoldFact(doc="", subject="Anthropic", subject_aliases=(), relation="PARTNERED_WITH",
                    object="Google", object_aliases=(), modality="fact", role="fact")
    assert matches({"subject": "Google", "relation": "PARTNERED_WITH", "object": "Anthropic"}, gold)
    flipped = GoldFact(doc="", subject="Amazon", subject_aliases=(), relation="INVESTED_IN",
                       object="Anthropic", object_aliases=(), modality="fact", role="fact")
    assert not matches({"subject": "Anthropic", "relation": "INVESTED_IN", "object": "Amazon"}, flipped)


def test_trailing_period_does_not_block_a_match() -> None:
    from entity_graph.eval_facts import GoldFact, matches

    gold = GoldFact(doc="", subject="Reddit, Inc.", subject_aliases=(), relation="SUED",
                    object="Anthropic", object_aliases=("Anthropic, PBC",), modality="fact",
                    role="fact")
    assert matches({"subject": "Reddit, Inc", "relation": "SUED", "object": "Anthropic, PBC"}, gold)


def test_a_leading_the_does_not_block_a_match() -> None:
    from entity_graph.eval_facts import GoldFact, matches

    gold = GoldFact(doc="", subject="Sony Music", subject_aliases=(), relation="LOCATED_IN",
                    object="the United States", object_aliases=(), modality="fact", role="fact")
    assert matches({"subject": "Sony Music", "relation": "LOCATED_IN",
                    "object": "United States"}, gold)
    invus = GoldFact(doc="", subject="Invus Group", subject_aliases=(), relation="INVESTED_IN",
                     object="CAVA", object_aliases=(), modality="fact", role="trap")
    assert matches({"subject": "The Invus Group", "relation": "INVESTED_IN", "object": "CAVA"},
                   invus)
    # Only a whole leading word: "Theranos" is not "ranos".
    theranos = GoldFact(doc="", subject="Theranos", subject_aliases=(), relation="SUED",
                        object="ranos", object_aliases=(), modality="fact", role="fact")
    assert not matches({"subject": "ranos", "relation": "SUED", "object": "ranos"}, theranos)


# The three SEC S-1 gold sets. Each cites a filing under data/filings/; the
# filing is the evidence source, so a gold row whose quote is not in its filing
# is a broken row, not a hard one.
FILING_GOLD = [
    ("anthropic_s1", "anthropicpbc-sx1.md"),
    ("coreweave_s1", "coreweave-s1.md"),
    ("cava_s1", "cava-s1.md"),
]


def _squash(text: str) -> str:
    """Collapse whitespace. The filings wrap mid-sentence, the gold quotes do
    not, so exact substring matching fails on line breaks alone."""
    return " ".join(text.split())


def test_filing_gold_loads_and_cites_a_real_filing() -> None:
    for name, filing in FILING_GOLD:
        gold = load_gold(ROOT / "data" / "gold" / f"{name}.jsonl")
        assert gold, name
        assert {fact.role for fact in gold} <= {"fact", "nonfact", "trap"}
        assert all(fact.doc == filing for fact in gold), name
        text = _squash((ROOT / "data" / "filings" / filing).read_text(encoding="utf-8"))
        missing = [fact.evidence for fact in gold
                   if fact.evidence and _squash(fact.evidence) not in text]
        assert missing == [], f"{name}: {len(missing)} quotes not in {filing}"


def test_filing_gold_has_facts_and_traps() -> None:
    """A gold set with no traps cannot measure a leak, and one with no facts
    cannot measure recall."""
    for name, _ in FILING_GOLD:
        gold = load_gold(ROOT / "data" / "gold" / f"{name}.jsonl")
        roles = {fact.role for fact in gold}
        assert "fact" in roles and "trap" in roles, name
