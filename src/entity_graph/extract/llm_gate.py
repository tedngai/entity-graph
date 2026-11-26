"""Independent LLM verification gate for relation proposals (D49).

Benchmarked against GLiNER2.5-Decide on the exact same ``llm_ie`` proposals
across 5 datasets (227 gold facts, 29 traps): swapping Decide for this gate
raised fact-gate recall from 65.2% to 80.6% (+35 facts) with 0 trap leaks and
halved gate wall time on a local LAN vLLM server.

Select via ``GATE_BACKEND=llm``. Uses the configured ``LLM_*`` endpoint, sends
batches of candidates with strict JSON Schema (falling back to ``json_object``
when an endpoint rejects ``json_schema``), and returns standard
``RelationJudgment`` objects compatible with ``gate.should_promote()``.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..config import Config, load_config
from .gate import RelationJudgment, normalize_modality
from .llm import LlmExtractor, parse_json_object
from .ontology import RELATION_REGISTRY, RelationSpec, stored_relation

log = logging.getLogger(__name__)

MODALITIES: tuple[str, ...] = (
    "fact",
    "forecast",
    "plan",
    "possibility",
    "denial",
    "not_stated",
)

VERDICT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "modality": {"type": "string", "enum": list(MODALITIES)},
                    "supports": {"type": "boolean"},
                },
                "required": ["id", "modality", "supports"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are an independent fact-verification gate. Judge each candidate "
    "relation strictly against its verbatim evidence quote. Return ONLY a "
    "JSON object matching the schema, with no prose and no code fences."
)

USER_PROMPT = """\
{self_reference}For each numbered candidate below, read ONLY its evidence quote literally and judge two fields:

1. modality:
   - fact: asserted as done, current, or historically true (past tense and passive voice ARE facts)
   - forecast: stated as future/expected ("will", "expects to", "will serve as")
   - plan: intended or proposed ("plans to", "intends to")
   - possibility: uncertain ("may", "might", "could")
   - denial: explicitly negated
   - not_stated: the quote does not actually assert this relation between these two parties

2. supports: true ONLY if the quote literally asserts THIS specific relation between THESE two parties in THIS direction.
   Rules:
   - Passive voice and past tense still support facts ("founded by X in 2019" supports X FOUNDED <org>; "previously worked at Y" supports X WORKS_FOR Y).
   - Symmetric relations (PARTNERED_WITH, SPOUSE_OF, SIBLING_OF, ALLIED_WITH, OPPOSED) are valid in either direction.
   - Mark supports=false if: the quote names different parties, states a different relation (partnership != acquisition; board seat != works_for; lender != supplies/advisor_to; state of incorporation != located_in; share-holding trust != subsidiary_of), reverses a directional relation, or does not name the non-author party.
   - Generic nouns ("employees", "the company", "customers", "underwriters", "certain investors") are NOT valid specific entities; mark supports=false (exception: the registrant's own board of directors and its committees).

Relation meanings:
{meanings}

Candidates:
{candidates}
"""

_MEANINGS: dict[str, str] = {
    stored_relation(spec.name): spec.meaning
    for spec in RELATION_REGISTRY
    if spec.meaning
}

USAGE: dict[str, int] = {
    "calls": 0,
    "failed": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
}
_USAGE_LOCK = threading.Lock()


def _record_usage(usage: dict, *, failed: bool = False) -> None:
    with _USAGE_LOCK:
        USAGE["calls"] += 1
        USAGE["failed"] += int(failed)
        for key in ("prompt_tokens", "completion_tokens"):
            USAGE[key] += int(usage.get(key) or 0)


def _meanings_block(relations: set[str], specs: tuple[RelationSpec, ...] | None) -> str:
    source_specs = specs if specs is not None else RELATION_REGISTRY
    lines = []
    seen = set()
    for spec in source_specs:
        name = stored_relation(spec.name)
        if name in relations and name not in seen:
            seen.add(name)
            meaning = spec.meaning or _MEANINGS.get(name, name.lower().replace("_", " "))
            lines.append(f"- {name}: {meaning}")
    for name in sorted(relations - seen):
        meaning = _MEANINGS.get(name, name.lower().replace("_", " "))
        lines.append(f"- {name}: {meaning}")
    return "\n".join(lines) or "- (use standard relation definitions)"


def _self_ref_block(self_name: str | None, self_terms: tuple[str, ...]) -> str:
    if not self_name:
        return ""
    terms = ", ".join(f'"{t}"' for t in self_terms) or '"we", "us", "our"'
    return f'Context: in this document, {terms} refer to "{self_name}".\n\n'


def _build_llm(config: Config) -> LlmExtractor:
    extra: dict = {}
    if config.llm_enable_thinking is False:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    elif config.llm_enable_thinking is True:
        extra["chat_template_kwargs"] = {"enable_thinking": True}
    elif config.llm_reasoning_effort:
        extra["reasoning_effort"] = config.llm_reasoning_effort
    return LlmExtractor(
        model=config.llm_model,
        api_key=config.llm_api_key,
        url=config.llm_url,
        timeout=config.llm_timeout,
        max_tokens=max(config.llm_max_tokens, 2048),
        extra=extra or None,
    )


def _call_batch(
    llm: LlmExtractor,
    messages: list[dict],
) -> tuple[dict, dict]:
    """Call ``llm`` with strict JSON schema when possible, else plain JSON mode."""
    if hasattr(llm, "_chat_json_schema"):
        content, usage = llm._chat_json_schema(messages, VERDICT_SCHEMA, name="verdicts")
    else:
        content, usage = llm._chat_full(messages)
    return parse_json_object(content), usage


def judge_relations(
    claims: list[dict],
    *,
    config: Config | None = None,
    llm: LlmExtractor | None = None,
    specs: tuple[RelationSpec, ...] | None = None,
    self_name: str | None = None,
    self_terms: tuple[str, ...] = (),
    batch_size: int = 20,
    max_workers: int = 4,
) -> dict[int, RelationJudgment]:
    """Verify candidate relation proposals with an independent LLM pass.

    A claim whose batch fails is omitted from the returned dict so
    ``awaits_verdict(..., remote_gate=True)`` keeps it ``pending`` (D22) rather
    than promoting it unscored.
    """
    if not claims:
        return {}
    cfg = config or load_config()
    client = llm or _build_llm(cfg)
    if not client.enabled:
        log.warning("LLM gate selected but no LLM API key is configured.")
        return {}

    valid_claims = [c for c in claims if str(c.get("evidence") or "").strip()]
    if not valid_claims:
        return {}

    relations = {stored_relation(str(c.get("relation") or "")) for c in valid_claims}
    meanings = _meanings_block(relations, specs)
    self_ref = _self_ref_block(self_name, self_terms)
    batches = [
        valid_claims[i : i + max(1, batch_size)]
        for i in range(0, len(valid_claims), max(1, batch_size))
    ]

    verdicts: dict[int, RelationJudgment] = {}
    lock = threading.Lock()

    def run_batch(batch: list[dict]) -> None:
        lines = "\n".join(
            f"{int(c['id'])}. {c['subject']} --{stored_relation(str(c['relation']))}--> "
            f"{c['object']}\n   evidence: {str(c.get('evidence') or '')!r}"
            for c in batch
        )
        prompt = USER_PROMPT.format(
            self_reference=self_ref,
            meanings=meanings,
            candidates=lines,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        usage: dict = {}
        try:
            data, usage = _call_batch(client, messages)
        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
            _record_usage(usage, failed=True)
            log.warning("LLM gate batch failed (%d claims): %s", len(batch), exc)
            return
        _record_usage(usage)
        batch_ids = {int(c["id"]) for c in batch}
        with lock:
            for item in data.get("verdicts") or []:
                if not isinstance(item, dict) or "id" not in item:
                    continue
                try:
                    cid = int(item["id"])
                except (TypeError, ValueError):
                    continue
                if cid not in batch_ids:
                    continue
                verdicts[cid] = RelationJudgment(
                    assertion=None,
                    modality=normalize_modality(item.get("modality")),
                    agrees=bool(item.get("supports", False)),
                    source="llm",
                )

    workers = max(1, min(max_workers, len(batches)))
    if workers == 1:
        for batch in batches:
            run_batch(batch)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_batch, b) for b in batches]
            for fut in as_completed(futs):
                fut.result()

    return verdicts
