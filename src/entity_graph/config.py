"""Configuration loaded from environment variables / .env file."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()  # no-op when .env is absent

_PACKAGE_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "db" / "schema.sql"


def _default_schema_path(env_value: str | None) -> Path:
    if env_value:
        return Path(env_value)
    cwd_schema = Path("db/schema.sql")
    if cwd_schema.exists():
        return cwd_schema
    if _PACKAGE_SCHEMA_PATH.exists():
        return _PACKAGE_SCHEMA_PATH
    return cwd_schema


@dataclass(frozen=True)
class Config:
    # PostgreSQL (matches docker-compose.yml)
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_db: str = "entity_graph"
    pg_user: str = "postgres"
    pg_password: str = "postgres"

    # Extraction backend: baseline | spacy | gliner2
    extraction_backend: str = "baseline"

    # Document profile (doc_profiles.py, D26): ontology, skipped windows, and
    # defaults for the settings below. general | sec_filing | history_book.
    doc_profile: str = "general"

    # GLiNER2 (primary extractor). device: auto | cpu | cuda
    gliner_model: str = "fastino/gliner2.5-base-v1"
    gliner_device: str = "auto"
    gliner_threshold: float = 0.4

    # Ontology types that are NOT graph nodes. Dates (and any other listed
    # type) are dropped at extraction so they never become entities; their
    # surface still appears in fact evidence quotes, so provenance is intact.
    # Default DATE; set EXCLUDE_ENTITY_TYPES= to keep everything.
    exclude_entity_types: frozenset[str] = frozenset({"DATE"})

    # Local gate when Jev is not configured (GLiNER2.5-Decide). Device falls
    # back to GLINER_DEVICE. The model is loaded only at build time, and only
    # when no System One key is set.
    decide_model: str = "fastino/GLiNER2.5-Decide"
    decide_device: str = "auto"

    # Relation gate backend (D49): auto | jev | llm | decide.
    # auto keeps historical precedence (Jev when enabled, else local Decide).
    # llm runs the independent LLM verification pass (extract/llm_gate.py).
    gate_backend: str = "auto"

    # LLM escalation (PROGRESS P4.5; opt-in). OpenAI-compatible chat completions.
    # Endpoint/model/key are inferred in load_config(): a bare PRATT_LLM_API_KEY
    # selects the Pratt router (POST /v1/chat/completions, model pratt-medium);
    # otherwise OpenRouter (model openai/gpt-4o-mini) is used.
    llm_url: str = "https://openrouter.ai/api/v1/chat/completions"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-4o-mini"
    # Reply-token cap and per-call timeout for LLM calls. Reasoning models
    # count hidden reasoning here: uncapped, pratt-medium spent 32,768 tokens
    # and answered nothing; pratt-high and pratt-agent need ~8k (at 2,048 they
    # reasoned to the cap and returned nothing).
    llm_max_tokens: int = 2048
    llm_timeout: float = 120.0
    # reasoning_effort sent with reader/llm_ie calls (D33/D34); empty sends none.
    # "none" turns reasoning off on pratt-high and pratt-agent (~3 s, ~1.7k
    # tokens a window, like pratt-medium at "low").
    llm_reasoning_effort: str = "low"
    # Explicit chat_template_kwargs.enable_thinking toggle for local vLLM
    # reasoning models (e.g. ERNIE-5.5, GLM-5.3). None sends nothing.
    llm_enable_thinking: bool | None = None
    escalate: bool = False
    # LLM relation reader per window (D33): off | all.
    relation_reader: str = "off"
    # List a relation with cue words only in windows holding one (D47).
    # RELATION_CUES=off lists every profile relation in every window.
    relation_cues: bool = True
    escalation_confidence: float = 0.5

    # Long-document chunking: sentence windows or structure-aware sections (D50).
    # CHUNK_MODE=sentence (default) uses overlapping sentence windows;
    # CHUNK_MODE=structure groups headings and paragraph blocks up to
    # chunk_structure_max_chars (keeping tables and multi-sentence bios intact).
    chunk_mode: str = "sentence"
    chunk_max_sentences: int = 8
    chunk_overlap_sentences: int = 2
    chunk_max_chars: int = 1200
    chunk_structure_max_chars: int = 3200

    # Claim extraction for the critical reading layer (see claims.py). Any
    # OpenAI-compatible chat endpoint; defaults to the local vLLM server.
    claims_llm_url: str = "http://192.0.2.10:8000/v1/chat/completions"
    claims_llm_model: str = "nvidia/GLM-5.3-Flash-FP4-Local"
    claims_llm_api_key: str = ""
    claims_max_chars: int = 1600
    claims_max_per_chunk: int = 8
    claims_max_tokens: int = 900
    claims_concurrency: int = 4
    claims_temperature: float = 0.0
    claims_timeout: int = 180

    # OCR preprocessing (see preprocess.py): strip page scaffolding and inline
    # footnote markers, rejoin pages, de-hyphenate, and normalise quotes before
    # the text is stored. Auto-detected, so ordinary Markdown is untouched.
    preprocess_ocr: bool = True

    # Jev / System One (TypeSafe) typed decisions.
    # Endpoint/model/key are inferred in load_config() in this order:
    #   SYSTEMONE_API_KEY  -> native TypeSafe (POST /v1/systemone, jev-latest)
    #   PRATT_LLM_API_KEY  -> Pratt router   (POST /v1/systemone, pratt-d3)
    #   OPENROUTER_API_KEY -> OpenRouter mirror (/api/alpha/decisions,
    #                         model typesafe/jev-1.13)
    systemone_url: str = "https://api.typesafe.ai/v1/systemone"
    systemone_api_key: str = ""
    systemone_model: str = "jev-latest"
    # Optional relation-prompt profile (see extract/profiles.py). Empty selects
    # the Jev-verified default wording; "clef" selects the calibrated local-model
    # wording (doer/receiver assertion, tense cues, one claim per request).
    systemone_profile: str = ""
    # Seconds to wait for one gate call. The Pratt router queues requests under
    # load; at 20s queued judgments were dropped as unavailable (261 batches).
    systemone_timeout: float = 120.0
    # Optional OpenRouter attribution headers (sent only when non-empty).
    openrouter_referer: str = ""
    openrouter_title: str = "entity-graph"

    # Optional OpenAI-compatible embedding endpoint (/v1/embeddings) for
    # semantic candidate retrieval and hybrid vector+graph search (D53).
    embed_url: str = ""
    embed_model: str = ""
    embed_api_key: str = ""
    embed_dim: int | None = None
    embed_timeout: float = 60.0
    embed_batch_size: int = 32
    embed_candidate_threshold: float = 0.72

    # Portable project config & domain plugin hooks (D53).
    config_path: Path | None = None
    project_dir: Path | None = None
    domain_plugins: tuple[str, ...] = ()

    # Paths (resolves cwd db/schema.sql first, then package db/schema.sql)
    schema_path: Path = _PACKAGE_SCHEMA_PATH
    out_dir: Path = Path("out")

    @property
    def embeddings_enabled(self) -> bool:
        return bool(self.embed_url and self.embed_model)

    @property
    def dsn(self) -> str:
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={self.pg_user} password={self.pg_password}"
        )


def _read_config_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load YAML project configs: pip install pyyaml"
            ) from exc
        data = yaml.safe_load(text) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Project config {path} must be a mapping/object")
    return dict(data)


def _resolve_secret(section: Mapping[str, Any], value_key: str, env_key: str, default: str = "") -> str:
    if section.get(env_key):
        return os.environ.get(str(section[env_key]), "")
    if value_key in section and section[value_key] is not None:
        return str(section[value_key])
    return default


def _apply_project_file(cfg: Config, config_path: Path) -> Config:
    """Apply a portable project config (entity_graph.yaml / .json) onto ``cfg``."""
    resolved = config_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Project config not found: {resolved}")
    # Load an optional project-local .env without clobbering already-exported env vars.
    project_env = resolved.parent / ".env"
    if project_env.exists():
        load_dotenv(project_env, override=False)

    raw = _read_config_file(resolved)
    updates: dict[str, Any] = {
        "config_path": resolved,
        "project_dir": resolved.parent,
    }

    pg = raw.get("postgres")
    if isinstance(pg, Mapping):
        if pg.get("host") is not None:
            updates["pg_host"] = str(pg["host"])
        if pg.get("port") is not None:
            updates["pg_port"] = int(pg["port"])
        if pg.get("db") is not None:
            updates["pg_db"] = str(pg["db"])
        if pg.get("user") is not None:
            updates["pg_user"] = str(pg["user"])
        if "password" in pg or "password_env" in pg:
            updates["pg_password"] = _resolve_secret(pg, "password", "password_env", cfg.pg_password)

    llm = raw.get("llm")
    if isinstance(llm, Mapping):
        if llm.get("enabled") is False:
            updates["llm_url"] = ""
            updates["llm_model"] = ""
            updates["llm_api_key"] = ""
        else:
            if "url" in llm:
                updates["llm_url"] = str(llm["url"] or "")
            if "model" in llm:
                updates["llm_model"] = str(llm["model"] or "")
            if "api_key" in llm or "api_key_env" in llm:
                updates["llm_api_key"] = _resolve_secret(llm, "api_key", "api_key_env", "")
            if llm.get("max_tokens") is not None:
                updates["llm_max_tokens"] = int(llm["max_tokens"])
            if llm.get("timeout") is not None:
                updates["llm_timeout"] = float(llm["timeout"])
            if llm.get("reasoning_effort") is not None:
                updates["llm_reasoning_effort"] = str(llm["reasoning_effort"]).strip().lower()
            if "enable_thinking" in llm and llm["enable_thinking"] is not None:
                updates["llm_enable_thinking"] = bool(llm["enable_thinking"])
            if llm.get("extraction_backend"):
                updates["extraction_backend"] = str(llm["extraction_backend"]).strip().lower()
            if llm.get("gate_backend"):
                updates["gate_backend"] = str(llm["gate_backend"]).strip().lower()
            if llm.get("chunk_mode"):
                updates["chunk_mode"] = str(llm["chunk_mode"]).strip().lower()

    dm = raw.get("decision_model")
    if isinstance(dm, Mapping):
        if dm.get("enabled") is False:
            updates["systemone_api_key"] = ""
        else:
            if dm.get("url"):
                updates["systemone_url"] = str(dm["url"])
            if dm.get("model"):
                updates["systemone_model"] = str(dm["model"])
            if "api_key" in dm or "api_key_env" in dm:
                updates["systemone_api_key"] = _resolve_secret(dm, "api_key", "api_key_env", "")
            if dm.get("profile") is not None:
                updates["systemone_profile"] = str(dm["profile"])
            if dm.get("timeout") is not None:
                updates["systemone_timeout"] = float(dm["timeout"])

    emb = raw.get("embeddings")
    if isinstance(emb, Mapping):
        if emb.get("enabled") is False:
            updates["embed_url"] = ""
            updates["embed_model"] = ""
        else:
            if emb.get("url"):
                updates["embed_url"] = str(emb["url"])
            if emb.get("model"):
                updates["embed_model"] = str(emb["model"])
            if "api_key" in emb or "api_key_env" in emb:
                updates["embed_api_key"] = _resolve_secret(emb, "api_key", "api_key_env", "")
            if emb.get("dim") is not None:
                updates["embed_dim"] = int(emb["dim"])
            if emb.get("timeout") is not None:
                updates["embed_timeout"] = float(emb["timeout"])
            if emb.get("batch_size") is not None:
                updates["embed_batch_size"] = int(emb["batch_size"])
            if emb.get("candidate_threshold") is not None:
                updates["embed_candidate_threshold"] = float(emb["candidate_threshold"])

    dom = raw.get("domain")
    if isinstance(dom, Mapping):
        if dom.get("plugins"):
            updates["domain_plugins"] = tuple(str(p) for p in dom["plugins"])
        if dom.get("out_dir"):
            out_p = Path(str(dom["out_dir"]))
            updates["out_dir"] = out_p if out_p.is_absolute() else (resolved.parent / out_p)
        if dom.get("schema_path"):
            sp = Path(str(dom["schema_path"]))
            updates["schema_path"] = sp if sp.is_absolute() else (resolved.parent / sp)
        if dom.get("profile"):
            # Load domain plugins BEFORE resolving a possibly custom profile name.
            if updates.get("domain_plugins"):
                from .plugins import load_domain_plugins
                load_domain_plugins(updates["domain_plugins"], base_dir=resolved.parent)
            from .doc_profiles import get_document_profile
            prof = get_document_profile(str(dom["profile"]))
            updates["doc_profile"] = prof.name
            if "exclude_entity_types" not in dom:
                updates["exclude_entity_types"] = prof.exclude_entity_types
        if dom.get("exclude_entity_types") is not None:
            updates["exclude_entity_types"] = frozenset(
                str(t).strip().upper() for t in dom["exclude_entity_types"] if str(t).strip()
            )

    return replace(cfg, **updates)


def load_config(config_path: str | Path | None = None) -> Config:
    env = os.environ.get
    pratt_key = env("PRATT_LLM_API_KEY", "")
    openrouter_key = env("OPENROUTER_API_KEY", "")
    systemone_key = env("SYSTEMONE_API_KEY", "")

    # LLM escalation (P4.5). Precedence: explicit LLM_* overrides > Pratt
    # router (when PRATT_LLM_API_KEY is set) > OpenRouter (historical default).
    if pratt_key:
        llm_url_default = "https://llm.pratt.edu/v1/chat/completions"
        llm_model_default = "pratt-medium"
        llm_key_default = pratt_key
    else:
        llm_url_default = "https://openrouter.ai/api/v1/chat/completions"
        llm_model_default = "openai/gpt-4o-mini"
        llm_key_default = openrouter_key

    # Jev credentials/endpoint. Precedence: explicit SYSTEMONE_* overrides >
    # native TypeSafe key > Pratt router > OpenRouter mirror.
    if systemone_key:
        jev_url_default = "https://api.typesafe.ai/v1/systemone"
        jev_model_default = "jev-latest"
        jev_key_default = systemone_key
    elif pratt_key:
        jev_url_default = "https://llm.pratt.edu/v1/systemone"
        jev_model_default = "pratt-d3"
        jev_key_default = pratt_key
    else:
        jev_url_default = "https://openrouter.ai/api/alpha/decisions"
        jev_model_default = "typesafe/jev-1.13"
        jev_key_default = openrouter_key

    # A document profile supplies defaults; explicit env vars still win.
    from .doc_profiles import get_document_profile

    profile = get_document_profile(env("DOC_PROFILE", "general"))

    cfg = Config(
        pg_host=env("PG_HOST", "localhost"),
        pg_port=int(env("PG_PORT", "5432")),
        pg_db=env("PG_DB", "entity_graph"),
        pg_user=env("PG_USER", "postgres"),
        pg_password=env("PG_PASSWORD", "postgres"),
        extraction_backend=env("EXTRACTION_BACKEND", "baseline"),
        doc_profile=profile.name,
        gliner_model=env("GLINER_MODEL", "fastino/gliner2.5-base-v1"),
        gliner_device=env("GLINER_DEVICE", "auto"),
        gliner_threshold=float(env("GLINER_THRESHOLD", "0.4")),
        exclude_entity_types=frozenset(
            t.strip().upper()
            for t in env(
                "EXCLUDE_ENTITY_TYPES", ",".join(sorted(profile.exclude_entity_types))
            ).split(",")
            if t.strip()
        ),
        decide_model=env("DECIDE_MODEL", "fastino/GLiNER2.5-Decide"),
        decide_device=env("DECIDE_DEVICE", env("GLINER_DEVICE", "auto")),
        gate_backend=env("GATE_BACKEND", "auto").strip().lower(),
        llm_url=env("LLM_URL", llm_url_default),
        llm_api_key=env("LLM_API_KEY", "") or llm_key_default,
        llm_model=env("LLM_MODEL", llm_model_default),
        llm_max_tokens=int(env("LLM_MAX_TOKENS", "2048")),
        llm_timeout=float(env("LLM_TIMEOUT", "120")),
        llm_reasoning_effort=env("LLM_REASONING_EFFORT", "low").strip().lower(),
        llm_enable_thinking=(
            False
            if env("LLM_ENABLE_THINKING", "").strip().lower() in ("0", "false", "no", "off")
            else (
                True
                if env("LLM_ENABLE_THINKING", "").strip().lower() in ("1", "true", "yes", "on")
                else None
            )
        ),
        escalate=env("EXTRACTION_ESCALATE", "").strip().lower() in ("1", "true", "yes"),
        relation_reader=env("RELATION_READER", "off").strip().lower(),
        relation_cues=env("RELATION_CUES", "on").strip().lower()
        not in ("0", "false", "no", "off"),
        escalation_confidence=float(env("ESCALATION_CONFIDENCE", "0.5")),
        chunk_mode=env("CHUNK_MODE", "sentence").strip().lower(),
        chunk_max_sentences=int(env("CHUNK_MAX_SENTENCES", "8")),
        chunk_overlap_sentences=int(env("CHUNK_OVERLAP_SENTENCES", "2")),
        chunk_max_chars=int(env("CHUNK_MAX_CHARS", "1200")),
        chunk_structure_max_chars=int(env("CHUNK_STRUCTURE_MAX_CHARS", "3200")),
        claims_llm_url=env(
            "CLAIMS_LLM_URL", "http://192.0.2.10:8000/v1/chat/completions"
        ),
        claims_llm_model=env("CLAIMS_LLM_MODEL", "nvidia/GLM-5.3-Flash-FP4-Local"),
        claims_llm_api_key=env("CLAIMS_LLM_API_KEY", ""),
        claims_max_chars=int(env("CLAIMS_MAX_CHARS", "1600")),
        claims_max_per_chunk=int(env("CLAIMS_MAX_PER_CHUNK", "8")),
        claims_max_tokens=int(env("CLAIMS_MAX_TOKENS", "900")),
        claims_concurrency=int(env("CLAIMS_CONCURRENCY", "4")),
        claims_temperature=float(env("CLAIMS_TEMPERATURE", "0.0")),
        claims_timeout=int(env("CLAIMS_TIMEOUT", "180")),
        preprocess_ocr=env("PREPROCESS_OCR", "true").strip().lower()
        not in ("0", "false", "no"),
        systemone_url=env("SYSTEMONE_URL", jev_url_default),
        systemone_api_key=env("SYSTEMONE_API_KEY", "") or jev_key_default,
        systemone_model=env("SYSTEMONE_MODEL", jev_model_default),
        systemone_profile=env("SYSTEMONE_PROFILE", profile.systemone_profile),
        systemone_timeout=float(env("SYSTEMONE_TIMEOUT", "120")),
        openrouter_referer=env("OPENROUTER_REFERER", ""),
        openrouter_title=env("OPENROUTER_TITLE", "entity-graph"),
        embed_url=env("EMBED_URL", ""),
        embed_model=env("EMBED_MODEL", ""),
        embed_api_key=env("EMBED_API_KEY", ""),
        embed_dim=int(env("EMBED_DIM")) if env("EMBED_DIM") else None,
        embed_timeout=float(env("EMBED_TIMEOUT", "60")),
        embed_batch_size=int(env("EMBED_BATCH_SIZE", "32")),
        embed_candidate_threshold=float(env("EMBED_CANDIDATE_THRESHOLD", "0.72")),
        schema_path=_default_schema_path(env("SCHEMA_PATH")),
        out_dir=Path(env("OUT_DIR", "out")),
    )
    cfg_file = config_path or env("ENTITY_GRAPH_CONFIG")
    if cfg_file:
        cfg = _apply_project_file(cfg, Path(cfg_file))
    return cfg
