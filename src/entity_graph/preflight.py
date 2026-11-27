"""Project config scaffolding and endpoint preflight checks (`entity-graph doctor`)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import Config
from .db import connect

PROJECT_CONFIG_TEMPLATE = """\
# Portable entity-graph project configuration.
# Keep secrets in environment variables (or a gitignored .env next to this file)
# and reference them via *_env keys below.

postgres:
  host: {pg_host}
  port: {pg_port}
  db: {pg_db}
  user: {pg_user}
  password_env: PG_PASSWORD

# Optional: small OpenAI-compatible LLM for prose extraction & verification gate.
# Omit or leave url empty for structured-table-only projects.
llm:
  url: {llm_url}
  model: {llm_model}
  api_key_env: LLM_API_KEY
  enable_thinking: false
  extraction_backend: llm_ie      # baseline | spacy | gliner2 | llm_ie
  gate_backend: llm               # auto | llm | jev | decide
  chunk_mode: structure           # structure | sentence

# Optional: decision model (Jev / SystemOne / Pratt-D3) for precision alignment & gating.
decision_model:
  enabled: {dm_enabled}
  url: https://llm.pratt.edu/v1/systemone
  model: pratt-d3
  api_key_env: PRATT_LLM_API_KEY

# Optional: OpenAI-compatible /v1/embeddings endpoint for semantic alias retrieval
# and hybrid vector + graph search (`entity-graph embed`, `entity-graph search`).
embeddings:
  enabled: {embed_enabled}
  url: {embed_url}
  model: {embed_model}
  api_key_env: EMBED_API_KEY
  candidate_threshold: 0.72

domain:
  profile: {doc_profile}          # general | sec_filing | history_book | pratt_people
  plugins: []                     # optional relative paths to .py or .json plugins
  out_dir: ./out
"""


def scaffold_project_config(
    out_path: str | Path = "entity_graph.yaml",
    *,
    pg_host: str = "localhost",
    pg_port: int = 55432,
    pg_db: str = "my_project_graph",
    pg_user: str = "tedngai",
    llm_url: str = "http://127.0.0.1:8000/v1/chat/completions",
    llm_model: str = "openai/gpt-4o-mini",
    embed_url: str = "http://127.0.0.1:8000/v1/embeddings",
    embed_model: str = "BAAI/bge-m3",
    doc_profile: str = "general",
    dm_enabled: bool = False,
    embed_enabled: bool = False,
) -> Path:
    """Write a starter ``entity_graph.yaml`` project configuration."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = PROJECT_CONFIG_TEMPLATE.format(
        pg_host=pg_host,
        pg_port=pg_port,
        pg_db=pg_db,
        pg_user=pg_user,
        llm_url=llm_url,
        llm_model=llm_model,
        embed_url=embed_url,
        embed_model=embed_model,
        doc_profile=doc_profile,
        dm_enabled="true" if dm_enabled else "false",
        embed_enabled="true" if embed_enabled else "false",
    )
    target.write_text(content, encoding="utf-8")
    return target


def _ping_llm(config: Config) -> dict[str, Any]:
    if not config.llm_url or not config.llm_model:
        return {"status": "disabled", "detail": "no llm url/model configured"}
    payload: dict[str, Any] = {
        "model": config.llm_model,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    if config.llm_enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": config.llm_enable_thinking}
    headers = {"Content-Type": "application/json"}
    if config.llm_api_key:
        headers["Authorization"] = f"Bearer {config.llm_api_key}"
    req = urllib.request.Request(
        config.llm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=min(config.llm_timeout, 20.0)) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = body.get("choices") or []
        reply = (choices[0].get("message", {}).get("content") or "").strip() if choices else ""
        return {
            "status": "ok",
            "detail": f"model={config.llm_model} replied {reply[:40]!r}",
        }
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


def run_preflight(config: Config, *, ping_remote: bool = True) -> dict[str, dict[str, Any]]:
    """Verify Postgres, schema path, LLM, decision model, and embedding endpoints."""
    report: dict[str, dict[str, Any]] = {}

    # 1. Schema path
    schema_ok = config.schema_path.exists()
    report["schema"] = {
        "status": "ok" if schema_ok else "error",
        "detail": str(config.schema_path),
    }

    # 2. Postgres + extensions
    try:
        with connect(config) as conn, conn.cursor() as cur:
            cur.execute("SELECT version()")
            version = str(cur.fetchone()[0]).split(",")[0]
            cur.execute(
                "SELECT name, default_version FROM pg_available_extensions "
                "WHERE name IN ('pg_trgm', 'vector') ORDER BY name"
            )
            exts = {r[0]: r[1] for r in cur.fetchall()}
            cur.execute(
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_schema = current_schema() "
                "AND table_name IN ('entities', 'facts', 'entity_facets', 'assessments', 'entity_embeddings')"
            )
            table_count = int(cur.fetchone()[0])
        report["postgres"] = {
            "status": "ok",
            "detail": (
                f"{config.pg_db}@{config.pg_host}:{config.pg_port} ({version}; "
                f"pg_trgm={exts.get('pg_trgm', 'missing')}, "
                f"pgvector={exts.get('vector', 'missing')}, "
                f"core_tables={table_count}/5)"
            ),
        }
    except Exception as exc:
        report["postgres"] = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}

    # 3. Small LLM endpoint
    if config.llm_url and config.llm_model:
        if ping_remote:
            report["llm"] = _ping_llm(config)
        else:
            report["llm"] = {
                "status": "configured",
                "detail": f"{config.llm_model} @ {config.llm_url} (key={'set' if config.llm_api_key else 'none'})",
            }
    else:
        report["llm"] = {"status": "disabled", "detail": "not configured"}

    # 4. Decision model (Jev / SystemOne)
    if config.systemone_api_key:
        report["decision_model"] = {
            "status": "configured",
            "detail": f"{config.systemone_model} @ {config.systemone_url}",
        }
    else:
        report["decision_model"] = {
            "status": "disabled",
            "detail": "no API key set (fallback: llm/decide gate + trigram/embedding resolution)",
        }

    # 5. Embeddings endpoint
    if config.embeddings_enabled:
        if ping_remote:
            from .embeddings import EmbeddingClient
            try:
                client = EmbeddingClient(config)
                vecs = client.embed(["entity-graph preflight check"])
                dim = len(vecs[0]) if vecs else 0
                dim_note = ""
                if config.embed_dim and dim != config.embed_dim:
                    dim_note = f" WARNING: expected dim={config.embed_dim}"
                report["embeddings"] = {
                    "status": "ok" if dim > 0 else "error",
                    "detail": f"{config.embed_model} @ {config.embed_url} (dim={dim}){dim_note}",
                }
            except Exception as exc:
                report["embeddings"] = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
        else:
            report["embeddings"] = {
                "status": "configured",
                "detail": f"{config.embed_model} @ {config.embed_url}",
            }
    else:
        report["embeddings"] = {
            "status": "disabled",
            "detail": "not configured (fallback: pg_trgm + SQL/NetworkX)",
        }

    return report


def format_preflight_report(report: dict[str, dict[str, Any]]) -> str:
    lines = ["=== entity-graph doctor ==="]
    for section, info in report.items():
        status = str(info.get("status", "unknown")).upper()
        detail = str(info.get("detail", ""))
        lines.append(f"  [{status:10}] {section:15} {detail}")
    return "\n".join(lines)
