"""Independent LLM verification gate (D49) — fake LLM, no network."""

from __future__ import annotations

import json

from entity_graph.config import Config
from entity_graph.doc_profiles import get_document_profile
from entity_graph.extract.gate import awaits_verdict, should_promote
from entity_graph.extract.llm_gate import judge_relations
from entity_graph.probe import ProbeResult, gate_probe


class FakeGateLlm:
    enabled = True

    def __init__(self, responses: list[dict] | None = None, *, fail_schema: bool = False) -> None:
        self.responses = list(responses or [])
        self.fail_schema = fail_schema
        self.calls: list[tuple[str, str]] = []

    def _chat_json_schema(self, messages, schema, name="response", temperature=0.0):
        self.calls.append(("json_schema", messages[-1]["content"]))
        if self.fail_schema:
            raise RuntimeError("response_format json_schema unsupported")
        return json.dumps(self.responses.pop(0)), {"prompt_tokens": 50, "completion_tokens": 20}

    def _chat_full(self, messages, temperature=0.0):
        self.calls.append(("json_object", messages[-1]["content"]))
        return json.dumps(self.responses.pop(0)), {"prompt_tokens": 50, "completion_tokens": 20}


def test_llm_gate_judges_and_integrates_with_should_promote() -> None:
    claims = [
        {"id": 10, "subject": "Dr. Maria Chen", "relation": "FOUNDED",
         "object": "GreenGrid Energy", "evidence": "founded by Dr. Maria Chen in 2019"},
        {"id": 11, "subject": "GreenGrid Energy", "relation": "LOCATED_IN",
         "object": "Poland", "evidence": "plans to expand into Poland next year"},
        {"id": 12, "subject": "GreenGrid Energy", "relation": "ACQUIRED",
         "object": "Nordwind Capital", "evidence": "announced a strategic partnership with Nordwind Capital"},
    ]
    llm = FakeGateLlm([
        {
            "verdicts": [
                {"id": 10, "modality": "fact", "supports": True},
                {"id": 11, "modality": "forecast", "supports": True},
                {"id": 12, "modality": "not_stated", "supports": False},
            ]
        }
    ])
    specs = get_document_profile("general").ontology.relation_specs
    verdicts = judge_relations(claims, llm=llm, specs=specs, self_name="GreenGrid Energy")

    assert set(verdicts) == {10, 11, 12}
    assert verdicts[10].source == "llm"
    assert should_promote(verdicts[10], threshold=0.5) is True
    assert should_promote(verdicts[11], threshold=0.5) is False
    assert should_promote(verdicts[12], threshold=0.5) is False
    assert "GreenGrid Energy" in llm.calls[0][1]
    assert "- FOUNDED:" in llm.calls[0][1]


def test_llm_gate_batches_and_omits_failed_batch_for_retry() -> None:
    class FlakyLlm(FakeGateLlm):
        def _chat_json_schema(self, messages, schema, name="response", temperature=0.0):
            if "2. B" in messages[-1]["content"]:
                raise RuntimeError("timeout")
            return super()._chat_json_schema(messages, schema, name=name, temperature=temperature)

    claims = [
        {"id": 1, "subject": "A", "relation": "FOUNDED", "object": "Org1", "evidence": "A founded Org1."},
        {"id": 2, "subject": "B", "relation": "FOUNDED", "object": "Org2", "evidence": "B founded Org2."},
    ]
    llm = FlakyLlm([{"verdicts": [{"id": 1, "modality": "fact", "supports": True}]}])
    verdicts = judge_relations(claims, llm=llm, batch_size=1, max_workers=1)

    assert 1 in verdicts
    assert 2 not in verdicts
    # Omitted claim stays pending when remote_gate=True (D22).
    assert awaits_verdict(verdicts.get(2), remote_gate=True) is True


def test_gate_probe_supports_llm_backend(monkeypatch) -> None:
    from entity_graph.eval_facts import GoldFact
    from entity_graph.extract import llm_gate
    from entity_graph.extract.base import RelationProposal
    from entity_graph.extract.gate import RelationJudgment

    fact = GoldFact(doc="x", subject="Maria Chen", subject_aliases=(), relation="FOUNDED",
                    object="GreenGrid", object_aliases=(), modality="fact", role="fact")
    trap = GoldFact(doc="x", subject="GreenGrid", subject_aliases=(), relation="ACQUIRED",
                    object="Nordwind", object_aliases=(), modality="not_stated", role="trap")
    p_fact = RelationProposal("Maria Chen", "GreenGrid", "FOUNDED", "founded by Maria Chen", 0.6)
    p_trap = RelationProposal("GreenGrid", "Nordwind", "ACQUIRED", "partnership with Nordwind", 0.6)
    result = ProbeResult(
        facts=[fact], found=[True], traps=[trap], leaked=[True], windows=1,
        matched=[(p_fact, fact), (p_trap, trap)], self_name="GreenGrid",
    )

    monkeypatch.setattr(
        llm_gate,
        "judge_relations",
        lambda claims, **kwargs: {
            0: RelationJudgment(modality="fact", agrees=True, source="llm"),
            1: RelationJudgment(modality="not_stated", agrees=False, source="llm"),
        },
    )
    cfg = Config(gate_backend="llm", llm_api_key="local")
    report = gate_probe(result, cfg)
    assert "Gate (llm):" in report
    assert "facts kept 1/1" in report
    assert "traps kept 0/1" in report
