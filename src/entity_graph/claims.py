"""Claim extraction for critical / skeptical reading.

A *claim* is an atomic proposition a document asserts, alleges, quotes or
denies — the unit a sceptical reader must verify. This module turns a stored
document into claims that are:

* **quotable** — every claim carries the verbatim span it came from;
* **anchored** — char_start/char_end index ``documents.raw_text``, so the claim
  can be re-checked in the source forever;
* **typed** — modality (asserts / alleges / quotes / denies / prescribes),
  claim_type, and verifiability, which together decide *how* it can be tested;
* **honest about failure** — a claim whose quote cannot be located in the text
  is dropped and counted, never stored with a guessed offset.

The extractor never judges truth. Verification is a separate step writing
``claim_verdicts`` rows (see the ``claims-ledger`` script).

Provenance invariant (AGENTS.md §4.1) is enforced in :func:`locate_quote`.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import Config, load_config

log = logging.getLogger(__name__)

MODALITIES = ("asserts", "alleges", "quotes", "denies", "questions", "prescribes")
CLAIM_TYPES = (
    "scriptural",
    "historical_event",
    "fabricated_tradition",
    "economic",
    "theological",
    "statistical",
    "internal_consistency",
    "rhetoric",
)
VERIFIABILITY = ("checkable", "unfalsifiable", "doctrinal", "rhetorical")

SYSTEM_PROMPT = """\
You are a source-critical research assistant preparing a claim ledger.

Your job is DECOMPOSITION, not evaluation. Do not judge whether a claim is true,
and do not summarise the passage. Extract the individual propositions the author
puts forward, so each can be verified separately later.

Rules:
1. One claim per discrete proposition. Split compound sentences: "they lie and
   they steal" is two claims. Do not merge a claim with its supporting argument.
2. "quote" MUST be copied character-for-character from the passage, including
   its original punctuation and capitalisation. Never paraphrase, never
   normalise, never join two separated sentences. If you cannot copy an exact
   substring, omit the claim.
3. Record what the AUTHOR does with the proposition via "modality":
   - asserts      : put forward in the author's own voice as fact
   - alleges      : attributed to the Jews/others as an accusation
   - quotes       : presented as someone else's words or a cited text
   - denies       : the author rejects it
   - questions    : raised as an open question
   - prescribes   : a recommendation of what should be done (policy, violence)
4. "claim_type" classifies the proposition's subject matter:
   scriptural (a reading of a verse), historical_event, fabricated_tradition
   (ritual murder, well-poisoning, host desecration), economic (usury, wealth,
   trade), theological (God's judgement, election, conversion), statistical
   (numbers, quantities), internal_consistency (the author contradicting himself
   elsewhere), rhetoric (a characterisation with no factual content).
5. "verifiability": checkable (evidence could settle it), unfalsifiable (no
   evidence could), doctrinal (a theological premise, neither true nor false in
   historical terms), rhetorical (pure invective).
6. "verification_route": one short sentence naming the evidence that would
   settle it, e.g. "compare with the 1144 Norwich court record", "check the
   Hebrew of Hosea 1:9", "compare with 1920 US census data".
7. Prefer the load-bearing claims; skip pure connective prose.
"""

# Structured output: vLLM enforces this, so the model cannot drift into prose.
CLAIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "quote": {"type": "string"},
                    "proposition": {"type": "string"},
                    "modality": {
                        "type": "string",
                        "enum": list(MODALITIES),
                    },
                    "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "verifiability": {
                        "type": "string",
                        "enum": list(VERIFIABILITY),
                    },
                    "verification_route": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": [
                    "quote",
                    "proposition",
                    "modality",
                    "claim_type",
                    "verifiability",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str


@dataclass
class ClaimRow:
    chunk_index: int
    char_start: int
    char_end: int
    quote: str
    proposition: str
    modality: str
    claim_type: str
    subject: str
    predicate: str
    obj: str
    verifiability: str
    verification_route: str
    confidence: float | None


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, max_chars: int = 1600) -> list[Chunk]:
    """Split on paragraph boundaries into chunks of at most ``max_chars``.

    Offsets are absolute into ``text``. A paragraph longer than ``max_chars`` is
    hard-split on sentence ends so no chunk exceeds the budget by much.
    """
    chunks: list[Chunk] = []
    para_re = re.compile(r"(?:[^\n]|\n(?!\n))+")
    buf_start: int | None = None
    buf_end = 0

    def flush() -> None:
        nonlocal buf_start, buf_end
        if buf_start is None:
            return
        chunks.append(Chunk(len(chunks), buf_start, buf_end, text[buf_start:buf_end]))
        buf_start = None

    for m in para_re.finditer(text):
        p_start, p_end = m.span()
        para = m.group()
        if not para.strip():
            continue
        if buf_start is not None and p_end - buf_start > max_chars:
            flush()
        if buf_start is None:
            buf_start = p_start
        buf_end = p_end
        if buf_end - buf_start >= max_chars:
            flush()

    flush()

    # Split any oversized chunk on sentence boundaries.
    out: list[Chunk] = []
    for ch in chunks:
        if len(ch.text) <= max_chars * 1.5:
            out.append(Chunk(len(out), ch.start, ch.end, ch.text))
            continue
        sent_re = re.compile(r"[.!?;]\s+")
        cut = ch.start
        piece_start = ch.start
        for m in sent_re.finditer(ch.text):
            if m.end() + ch.start - piece_start >= max_chars:
                out.append(
                    Chunk(len(out), piece_start, cut, text[piece_start:cut])
                )
                piece_start = cut
            cut = ch.start + m.end()
        if piece_start < ch.end:
            out.append(Chunk(len(out), piece_start, ch.end, text[piece_start:ch.end]))
    return out


# --------------------------------------------------------------------------- #
# LLM call (OpenAI-compatible, stdlib only)
# --------------------------------------------------------------------------- #
def call_chat(
    messages: list[dict[str, str]],
    config: Config,
    temperature: float | None = None,
) -> str:
    payload = {
        "model": config.claims_llm_model,
        "messages": messages,
        "temperature": (
            config.claims_temperature if temperature is None else temperature
        ),
        "max_tokens": config.claims_max_tokens,
        "stream": False,
        # vLLM: force valid JSON so the model cannot narrate instead of emitting
        # the ledger, and suppress the thinking trace that otherwise eats the
        # whole token budget (finish_reason=length, content=None).
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "claims",
                "strict": True,
                "schema": CLAIM_SCHEMA,
            },
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if config.claims_llm_api_key:
        headers["Authorization"] = f"Bearer {config.claims_llm_api_key}"
    req = urllib.request.Request(config.claims_llm_url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=config.claims_timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:  # network / endpoint down
        raise RuntimeError(f"claim LLM unreachable at {config.claims_llm_url}: {exc}") from exc
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"claim LLM returned no choices: {body}")
    return choices[0]["message"]["content"] or ""


# --------------------------------------------------------------------------- #
# parsing + anchor validation
# --------------------------------------------------------------------------- #
def parse_claims(raw: str) -> list[dict[str, Any]]:
    """Parse a JSON object from model output, tolerating code fences/prose."""
    if not raw or not raw.strip():
        return []
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return []
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
    if isinstance(obj, dict):
        claims = obj.get("claims", [])
    elif isinstance(obj, list):
        claims = obj
    else:
        return []
    return [c for c in claims if isinstance(c, dict)]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u2019", "'").replace("\u201c", '"')
                  .replace("\u201d", '"').replace("\u2014", "-")).strip().lower()


def locate_quote(haystack: str, quote: str, base: int = 0) -> tuple[int, int] | None:
    """Find ``quote`` in ``haystack``; return absolute offsets or None.

    Exact match first (the prompt demands it). Falls back to a whitespace- and
    quote-normalised search so a model that re-wraps a line is not discarded.
    """
    if not quote or len(quote.strip()) < 8:
        return None
    pos = haystack.find(quote)
    if pos >= 0:
        return base + pos, base + pos + len(quote)

    # Normalised search: map normalised haystack positions back to originals.
    norm_chars: list[str] = []
    index_map: list[int] = []
    prev_space = False
    for i, ch in enumerate(haystack):
        c = ch
        if c in "\u2019":
            c = "'"
        elif c in "\u201c\u201d":
            c = '"'
        elif c == "\u2014":
            c = "-"
        if c.isspace():
            if prev_space:
                continue
            c = " "
            prev_space = True
        else:
            prev_space = False
        norm_chars.append(c.lower())
        index_map.append(i)
    norm = "".join(norm_chars)
    target = _norm(quote)
    if not target:
        return None
    npos = norm.find(target)
    if npos < 0:
        return None
    start = index_map[npos]
    end = index_map[npos + len(target) - 1] + 1
    return base + start, base + end


def coerce_claim(raw: dict[str, Any], chunk: Chunk, doc_text: str) -> ClaimRow | None:
    quote = str(raw.get("quote") or "").strip()
    span = locate_quote(doc_text, quote, base=0)
    if span is None:
        return None
    # The quote must belong to this chunk's region (guards against the model
    # copying text from elsewhere in a prompt-context echo).
    if not (chunk.start - 1 <= span[0] and span[1] <= chunk.end + 1):
        return None
    proposition = " ".join(str(raw.get("proposition") or "").split())
    if len(proposition) < 8:
        return None

    def enum(value: Any, allowed: tuple[str, ...], default: str) -> str:
        v = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
        return v if v in allowed else default

    conf_raw = raw.get("confidence")
    conf: float | None
    if conf_raw is None or conf_raw == "":
        conf = None
    else:
        try:
            conf = min(1.0, max(0.0, float(conf_raw)))
        except (TypeError, ValueError):
            conf = None

    return ClaimRow(
        chunk_index=chunk.index,
        char_start=span[0],
        char_end=span[1],
        quote=doc_text[span[0] : span[1]],
        proposition=proposition,
        modality=enum(raw.get("modality"), MODALITIES, "asserts"),
        claim_type=enum(raw.get("claim_type"), CLAIM_TYPES, "rhetoric"),
        subject=str(raw.get("subject") or "").strip()[:200],
        predicate=str(raw.get("predicate") or "").strip()[:200],
        obj=str(raw.get("object") or "").strip()[:200],
        verifiability=enum(raw.get("verifiability"), VERIFIABILITY, "checkable"),
        verification_route=str(raw.get("verification_route") or "").strip()[:400],
        confidence=conf,
    )


# --------------------------------------------------------------------------- #
# extraction over a stored document
# --------------------------------------------------------------------------- #
@dataclass
class ExtractStats:
    document_id: int
    chunks: int
    processed: int
    stored: int
    rejected_unlocated: int
    rejected_other: int
    errors: int


def _stored_chunks(cur: Any, document_id: int) -> set[int]:
    cur.execute("SELECT DISTINCT chunk_index FROM claims WHERE document_id = %s", (document_id,))
    return {r[0] for r in cur.fetchall()}


def extract_document_claims(
    document_id: int,
    config: Config | None = None,
    limit_chunks: int | None = None,
    restart: bool = False,
) -> ExtractStats:
    """Extract claims for one stored document. Resumable: skips done chunks."""
    from .db import connect

    config = config or load_config()
    stats = ExtractStats(document_id, 0, 0, 0, 0, 0, 0)

    with connect(config) as conn, conn.cursor() as cur:
        cur.execute("SELECT raw_text, title FROM documents WHERE id = %s", (document_id,))
        row = cur.fetchone()
        if not row or not row[0]:
            raise ValueError(f"document {document_id} not found or has no raw_text")
        text, title = row[0], row[1]

        chunks = chunk_text(text, config.claims_max_chars)
        stats.chunks = len(chunks)
        done = set() if restart else _stored_chunks(cur, document_id)
        if restart:
            log.warning("restart: existing claims for document %s are kept", document_id)

        pending = [c for c in chunks if c.index not in done]
        if limit_chunks is not None:
            pending = pending[:limit_chunks]

        def run_chunk(chunk: Chunk) -> tuple[Chunk, str | None, str | None]:
            user = (
                f"Document: {title or 'untitled'}\n"
                f"Passage (characters {chunk.start}-{chunk.end}):\n\n"
                f"<passage>\n{chunk.text}\n</passage>\n\n"
                f"Return at most {config.claims_max_per_chunk} claims as JSON."
            )
            try:
                raw = call_chat(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user},
                    ],
                    config,
                )
                return chunk, raw, None
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad chunk must not kill the run
                return chunk, None, str(exc)

        with cf.ThreadPoolExecutor(max_workers=max(1, config.claims_concurrency)) as pool:
            futures = [pool.submit(run_chunk, c) for c in pending]
            for fut in cf.as_completed(futures):
                chunk, raw, err = fut.result()
                if err is not None or raw is None:
                    log.warning("chunk %d failed: %s", chunk.index, err)
                    stats.errors += 1
                    continue

                parsed = parse_claims(raw)
                rows: list[ClaimRow] = []
                for item in parsed:
                    row_c = coerce_claim(item, chunk, text)
                    if row_c is None:
                        if item.get("quote"):
                            stats.rejected_unlocated += 1
                        else:
                            stats.rejected_other += 1
                        continue
                    rows.append(row_c)

                inserted = 0
                for r in rows:
                    cur.execute(
                        """
                        INSERT INTO claims (document_id, chunk_index, char_start, char_end,
                                            quote, proposition, modality, claim_type,
                                            subject, predicate, object, verifiability,
                                            verification_route, extractor, model, confidence)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (document_id, char_start, char_end, proposition)
                        DO NOTHING
                        """,
                        (
                            document_id, r.chunk_index, r.char_start, r.char_end, r.quote,
                            r.proposition, r.modality, r.claim_type, r.subject, r.predicate,
                            r.obj, r.verifiability, r.verification_route,
                            "claim-extractor", config.claims_llm_model, r.confidence,
                        ),
                    )
                    inserted += cur.rowcount
                conn.commit()
                stats.processed += 1
                stats.stored += inserted
                log.info(
                    "chunk %d/%d: %d parsed, %d stored",
                    chunk.index + 1, len(chunks), len(parsed), inserted,
                )
    return stats


def document_ids(config: Config | None = None) -> list[tuple[int, str]]:
    from .db import connect

    config = config or load_config()
    with connect(config) as conn, conn.cursor() as cur:
        cur.execute("SELECT id, coalesce(title, doc_key) FROM documents ORDER BY id")
        return [(r[0], r[1]) for r in cur.fetchall()]
