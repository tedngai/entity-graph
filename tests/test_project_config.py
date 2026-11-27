"""Pure tests for portable project config (YAML/JSON), package schema resolution, and plugins."""

from __future__ import annotations

from pathlib import Path

from entity_graph.config import load_config
from entity_graph.facets import FACET_REGISTRY
from entity_graph.plugins import load_domain_plugins
from entity_graph.preflight import scaffold_project_config


def test_load_yaml_project_config_and_secret_env_resolution(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TEST_PG_PASS", "s3cr3t")
    monkeypatch.setenv("TEST_LLM_KEY", "llm-key-123")
    monkeypatch.setenv("TEST_EMB_KEY", "emb-key-456")

    cfg_file = tmp_path / "entity_graph.yaml"
    cfg_file.write_text(
        """
postgres:
  host: db.internal
  port: 55432
  db: custom_project
  user: analyst
  password_env: TEST_PG_PASS
llm:
  url: http://127.0.0.1:8000/v1/chat/completions
  model: small-local-llm
  api_key_env: TEST_LLM_KEY
  enable_thinking: false
  extraction_backend: llm_ie
  gate_backend: llm
  chunk_mode: structure
decision_model:
  enabled: false
embeddings:
  url: http://127.0.0.1:8001/v1/embeddings
  model: BAAI/bge-m3
  api_key_env: TEST_EMB_KEY
  dim: 1024
  candidate_threshold: 0.78
domain:
  profile: pratt_people
  out_dir: ./artifacts
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.pg_host == "db.internal"
    assert cfg.pg_port == 55432
    assert cfg.pg_db == "custom_project"
    assert cfg.pg_user == "analyst"
    assert cfg.pg_password == "s3cr3t"
    assert cfg.llm_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert cfg.llm_model == "small-local-llm"
    assert cfg.llm_api_key == "llm-key-123"
    assert cfg.llm_enable_thinking is False
    assert cfg.extraction_backend == "llm_ie"
    assert cfg.gate_backend == "llm"
    assert cfg.chunk_mode == "structure"
    assert cfg.systemone_api_key == ""  # disabled cleanly
    assert cfg.embeddings_enabled is True
    assert cfg.embed_url == "http://127.0.0.1:8001/v1/embeddings"
    assert cfg.embed_model == "BAAI/bge-m3"
    assert cfg.embed_api_key == "emb-key-456"
    assert cfg.embed_dim == 1024
    assert cfg.embed_candidate_threshold == 0.78
    assert cfg.doc_profile == "pratt_people"
    assert cfg.out_dir == (tmp_path / "artifacts").resolve()
    assert cfg.schema_path.exists()


def test_schema_path_resolves_from_outside_repo(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCHEMA_PATH", raising=False)
    cfg = load_config()
    assert cfg.schema_path.exists()
    assert cfg.schema_path.name == "schema.sql"


def test_scaffold_and_python_domain_plugin(tmp_path: Path) -> None:
    out = scaffold_project_config(tmp_path / "entity_graph.yaml", pg_db="demo_db")
    assert out.exists()
    cfg = load_config(out)
    assert cfg.pg_db == "demo_db"

    plugin_py = tmp_path / "custom_plugin.py"
    plugin_py.write_text(
        """
from dataclasses import dataclass
from typing import ClassVar
from entity_graph.facets import FACET_REGISTRY, FacetBase

@dataclass
class ResearchProjectFacet(FacetBase):
    FACET_TYPE: ClassVar[str] = "test_research_project_plugin"
    topic: str | None = None

def register() -> None:
    FACET_REGISTRY[ResearchProjectFacet.FACET_TYPE] = ResearchProjectFacet
""",
        encoding="utf-8",
    )
    loaded = load_domain_plugins([plugin_py])
    assert len(loaded) == 1
    assert "test_research_project_plugin" in FACET_REGISTRY
    # Cleanup global registry so tests stay isolated
    FACET_REGISTRY.pop("test_research_project_plugin", None)
