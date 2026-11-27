"""Pure unit tests for embeddings client, vector similarity, and migration 008 (no DB/network)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from entity_graph.config import Config
from entity_graph.embeddings import (
    EmbeddingClient,
    SearchResult,
    cosine_similarity,
    format_search_results,
    top_k_similar,
)

ROOT = Path(__file__).resolve().parents[1]


def test_migration_008_defines_portable_embedding_tables() -> None:
    mig = (ROOT / "db" / "migrations" / "008_embeddings.sql").read_text(encoding="utf-8")
    schema = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    for sql in (mig, schema):
        assert "CREATE TABLE IF NOT EXISTS entity_embeddings" in sql
        assert "CREATE TABLE IF NOT EXISTS fact_embeddings" in sql
        assert "embedding    REAL[] NOT NULL" in sql


def test_cosine_similarity_and_top_k_ranking() -> None:
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-6
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0

    cands = [
        ("RISD", [0.95, 0.05, 0.0]),
        ("MoMA", [0.10, 0.90, 0.0]),
        ("Pratt", [0.60, 0.40, 0.0]),
        ("WrongDim", [1.0, 0.0]),
    ]
    hits = top_k_similar([1.0, 0.0, 0.0], cands, threshold=0.5, limit=2)
    assert [name for name, _ in hits] == ["RISD", "Pratt"]
    assert hits[0][1] > hits[1][1]


def test_embedding_client_batches_and_orders_responses(monkeypatch) -> None:
    calls: list[list[str]] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        batch = body["input"]
        calls.append(batch)
        # Return out-of-order indices to confirm client sorts by index.
        data = [
            {"index": i, "embedding": [float(len(t)), float(i + 1)]}
            for i, t in reversed(list(enumerate(batch)))
        ]
        return _FakeResp(json.dumps({"data": data}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    cfg = Config(
        embed_url="http://127.0.0.1:8000/v1/embeddings",
        embed_model="BAAI/bge-m3",
        embed_batch_size=2,
    )
    client = EmbeddingClient(cfg)
    assert client.enabled
    vecs = client.embed(["alpha", "beta", "gamma"])
    assert len(calls) == 2
    assert vecs == [[5.0, 1.0], [4.0, 2.0], [5.0, 1.0]]


def test_format_search_results_renders_entities_and_context() -> None:
    res = SearchResult(
        query="architecture board ties",
        mode="hybrid_vector",
        entities=[{
            "entity_id": 1,
            "name": "Elena Vance",
            "type": "PERSON",
            "similarity": 0.88,
            "facets": ["alumni_donor"],
            "assessments": [{"spec": "donor_propensity", "score": 0.94, "band": "priority_major", "coverage": 1.0}],
        }],
        facts=[{
            "fact_id": 10,
            "source": "Elena Vance",
            "relation": "MEMBER_OF",
            "target": "Architectural League of New York",
            "evidence": "board role",
            "similarity": 0.85,
            "via": "vector",
        }],
    )
    rendered = format_search_results(res)
    assert "hybrid_vector" in rendered
    assert "Elena Vance (PERSON)" in rendered
    assert "donor_propensity=0.94(priority_major)" in rendered
    assert "Architectural League of New York" in rendered
