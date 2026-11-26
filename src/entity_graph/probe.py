"""Fast extraction-recall probe: run the extractor on gold windows only.

A full run (extract -> resolve -> build) takes hours on a filing, and most
missed gold facts die at extraction (no proposal at all). The probe chunks a
document exactly as ``extract`` does, keeps the windows that contain a gold
evidence quote, runs the configured extractor on them, and scores the
proposals against the gold facts. No database, no gate calls.

A quote no window holds (wider than a window, or cut by a window boundary)
falls back to the windows that name both of the fact's ends (D44): a full run
reads every window, so those are the windows it could find the fact in.

It measures proposal recall only: precision over a handful of windows says
nothing about the whole document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .config import Config
from .doc_profiles import get_document_profile
from .eval_facts import GoldFact, load_gold, matches

_SPACE = re.compile(r"\s+")


def _flat(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def _names(window: str, names: tuple[str, ...]) -> bool:
    """Whether ``window`` names any of ``names`` as a whole word (any case)."""
    return any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", window, re.IGNORECASE)
               for name in names if name)


def _gold_windows(chunks: list, gold: list[GoldFact]) -> tuple[list, int]:
    """The windows holding a gold quote, plus, for a quote no window holds,
    the windows naming both ends; and how many came only from names."""
    flat = [_flat(c.text) for c in chunks]
    by_quote: set[int] = set()
    by_name: set[int] = set()
    for g in gold:
        if not g.evidence:
            continue
        quote = _flat(g.evidence)
        hits = {i for i, window in enumerate(flat) if quote in window}
        if hits:
            by_quote |= hits
            continue
        subject, obj = (g.subject, *g.subject_aliases), (g.object, *g.object_aliases)
        by_name |= {i for i, window in enumerate(flat)
                    if _names(window, subject) and _names(window, obj)}
    return [chunks[i] for i in sorted(by_quote | by_name)], len(by_name - by_quote)


@dataclass
class ProbeResult:
    facts: list[GoldFact]
    found: list[bool]
    traps: list[GoldFact]
    leaked: list[bool]
    windows: int
    # Proposals matching a gold fact or trap: (proposal, gold item), for --gate.
    matched: list = field(default_factory=list)
    # Windows read only because they name both ends of a fact whose quote no
    # window holds (D44).
    name_windows: int = 0
    self_name: str | None = None
    self_terms: tuple[str, ...] = ()

    @property
    def recall(self) -> float:
        return sum(self.found) / len(self.found) if self.found else 0.0


def probe(gold_path: str | Path, text: str, config: Config, extractor) -> ProbeResult:
    """Extract the windows holding gold evidence and score proposals."""
    from .pipeline import extract_document
    from .self_reference import find_self_reference

    gold = load_gold(gold_path)
    chunks = chunk_document(text, config)
    wanted, by_name = _gold_windows(chunks, gold)
    # Each window goes through extract_document, so any document-level step
    # it applies to a single window applies here too.
    ref = find_self_reference(text)
    proposals = []
    for chunk in wanted:
        proposals.extend(extract_document(extractor, chunk.text, "", config, ref=ref).relations)
    predictions = [
        {"subject": r.source_surface, "relation": r.relation, "object": r.target_surface}
        for r in proposals
    ]
    facts = [g for g in gold if g.role == "fact"]
    traps = [g for g in gold if g.role == "trap"]
    matched = [
        (proposal, g) for proposal, p in zip(proposals, predictions)
        for g in facts + traps if matches(p, g)
    ]
    return ProbeResult(
        matched=matched,
        facts=facts,
        found=[any(matches(p, g) for p in predictions) for g in facts],
        traps=traps,
        leaked=[any(matches(p, g) for p in predictions) for g in traps],
        windows=len(wanted),
        name_windows=by_name,
        self_name=ref.short if ref else None,
        self_terms=ref.terms if ref else (),
    )


def format_probe(result: ProbeResult, *, verbose: bool = False) -> str:
    lines = [
        f"Probe: {result.windows} gold window(s)"
        + (f" ({result.name_windows} by name)" if result.name_windows else "")
        + "; proposal recall "
        f"{sum(result.found)}/{len(result.facts)} ({result.recall:.0%}); "
        f"traps proposed {sum(result.leaked)}/{len(result.traps)}"
    ]
    if verbose:
        for fact, hit in zip(result.facts, result.found):
            lines.append(f"  {'Y' if hit else '.'} {fact.subject} {fact.relation} {fact.object}")
        for trap, hit in zip(result.traps, result.leaked):
            lines.append(f"  {'L' if hit else '.'} TRAP {trap.subject} {trap.relation} {trap.object}")
    return "\n".join(lines)


def gate_probe(result: ProbeResult, config: Config) -> str:
    """Send the gold-matching proposals to the relation gate; report survivors.

    Facts kept / facts proposed shows gate recall on true candidates; traps
    kept shows what still leaks. Respects ``GATE_BACKEND`` (auto | jev | llm |
    decide).
    """
    from .extract.decide import judge_relations as decide_judge_relations
    from .extract.gate import should_promote
    from .extract.jev import RELATION_VALIDATION_THRESHOLD, SystemOneClient, judge_relations
    from .extract.llm_gate import judge_relations as llm_judge_relations
    from .extract.profiles import get_profile

    claims = []
    for index, (proposal, _gold) in enumerate(result.matched):
        claim = {
            "id": index,
            "subject": proposal.source_surface,
            "relation": proposal.relation,
            "object": proposal.target_surface,
            "evidence": proposal.evidence or "",
            "source_type": proposal.source_type or "",
            "target_type": proposal.target_type or "",
        }
        claims.append(claim)

    backend = (config.gate_backend or "auto").strip().lower()
    specs = get_document_profile(config.doc_profile).ontology.relation_specs
    if backend == "llm":
        if not config.llm_api_key:
            return "Gate probe skipped: GATE_BACKEND=llm but no LLM API key configured."
        verdicts = llm_judge_relations(
            claims,
            config=config,
            specs=specs,
            self_name=result.self_name,
            self_terms=result.self_terms,
        )
    elif backend == "decide":
        verdicts = decide_judge_relations(
            claims, model=config.decide_model, device=config.decide_device, specs=specs,
        )
    else:
        client = SystemOneClient(config)
        if not client.enabled:
            return "Gate probe skipped: no SystemOne key configured."
        verdicts = judge_relations(client, claims, profile=get_profile(config.systemone_profile))

    kept_facts: set[int] = set()
    kept_traps: set[int] = set()
    unanswered = 0
    for index, (_proposal, gold) in enumerate(result.matched):
        judgment = verdicts.get(index)
        if judgment is None:
            unanswered += 1
            continue
        if should_promote(judgment, threshold=RELATION_VALIDATION_THRESHOLD):
            (kept_traps if gold.role == "trap" else kept_facts).add(id(gold))
    proposed_facts = {id(g) for _p, g in result.matched if g.role == "fact"}
    proposed_traps = {id(g) for _p, g in result.matched if g.role == "trap"}
    return (f"Gate ({backend}): facts kept {len(kept_facts)}/{len(proposed_facts)} proposed "
            f"(of {len(result.facts)}); traps kept {len(kept_traps)}/{len(proposed_traps)}; "
            f"{len(claims)} claims, {unanswered} unanswered")
