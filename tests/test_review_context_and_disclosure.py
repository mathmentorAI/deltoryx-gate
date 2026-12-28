"""Unit tests for review_context, human disclosure text, and quote -> concept pairs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from claimlayer.semantic.adapters import OpenAICompatibleModel
from claimlayer.v4.context import build_context
from claimlayer.v4.contracts import VerificationReceipt
from claimlayer.v4.decision_policy import decide
from claimlayer.v4.orchestration import _resolve_review_context, verify_claim


class _DummyPlanner:
    def __init__(self, model):
        self.model = model


class _StubModel:
    def __init__(self, identity=None, responses=()):
        self.identity = identity
        self._responses = list(responses)
        self._idx = 0

    def complete(self, system, payload, response_format=None):
        out = self._responses[self._idx]
        self._idx += 1
        return {"output": out, "usage": {}, "response_model": "stub-1", "provider_response": {}}


def _load_mcp_module(filename: str):
    import sys
    import types

    injected = []
    if "mcp" not in sys.modules:
        mcp_mod = types.ModuleType("mcp")
        server_mod = types.ModuleType("mcp.server")
        fastmcp_mod = types.ModuleType("mcp.server.fastmcp")
        fastmcp_mod.Context = object
        types_mod = types.ModuleType("mcp.types")
        types_mod.CallToolResult = object
        types_mod.TextContent = object
        types_mod.ToolAnnotations = object
        for name, mod in (
            ("mcp", mcp_mod),
            ("mcp.server", server_mod),
            ("mcp.server.fastmcp", fastmcp_mod),
            ("mcp.types", types_mod),
        ):
            sys.modules[name] = mod
            injected.append(name)
    try:
        path = Path(__file__).resolve().parents[1] / "integrations" / "mcp" / filename
        spec = importlib.util.spec_from_file_location(f"mcp_{filename[:-3]}", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)


def test_resolve_review_context_isolated_shared_and_unknown(tmp_path):
    http_model = OpenAICompatibleModel(
        base_url="https://api.example.com/v1",
        model="demo-model",
        api_key="test-key",
    )
    assert _resolve_review_context(_DummyPlanner(http_model)) == "isolated"

    bridge = _load_mcp_module("bridge.py")
    for transport in ("conversation", "mcp", "artifact"):
        live = bridge.LiveModel(tmp_path, transport)
        assert _resolve_review_context(_DummyPlanner(live)) == "shared"
        # Even if someone tried to declare isolated on a conversation transport, MCP must never report isolated.
        live.identity["review_context"] = "isolated"
        assert _resolve_review_context(_DummyPlanner(live)) == "shared"

    assert _resolve_review_context(_DummyPlanner(_StubModel(identity=None))) == "unknown"
    assert _resolve_review_context(_DummyPlanner(_StubModel(identity={"provider": "custom"}))) == "unknown"
    assert _resolve_review_context(_DummyPlanner(_StubModel(identity={"review_context": "isolated"}))) == "isolated"
    assert _resolve_review_context(_DummyPlanner(_StubModel(identity={"review_context": "shared"}))) == "shared"


def test_decide_disclosure_and_quote_concept_pairs():
    src = "Invoice A totals 1200 EUR. A credit of 200 EUR applies."
    ctx = build_context({"doc_1": src}, "The balance due on invoice A is 1000 EUR.")
    vp = {
        "derivation_status": "valid",
        "semantic_review": "no_objection",
        "review_context": "shared",
        "evidence_checks": [
            {
                "claim_id": "p1",
                "kind": "literal",
                "grade": "A",
                "entity": "invoice A",
                "concept": "invoice total",
                "predicate": "invoice_total",
                "value": 1200,
                "unit": "EUR",
                "evidence": {"document_id": "doc_1", "quote": "Invoice A totals 1200 EUR."},
            },
            {
                "claim_id": "p2",
                "kind": "literal",
                "grade": "A",
                "entity": "invoice A",
                "concept": "credit",
                "predicate": "credit",
                "value": 200,
                "unit": "EUR",
                "evidence": {"document_id": "doc_1", "quote": "A credit of 200 EUR applies."},
            },
        ],
        "goals": [
            {
                "goal_id": "g1",
                "target": {"value": 1000, "unit": "EUR", "conditions": [], "polarity": 1},
                "derivation_status": "valid",
                "formal_comparison": "satisfied",
                "proof_verdict": "proved",
                "conclusion": {"claim_id": "c1", "value": 1000, "unit": "EUR"},
                "reliability": {"grade": "A"},
                "assumptions": [],
                "proof": {"operand_leaves": ["p1", "p2"], "applicability_leaves": []},
                "verified_steps": [],
            }
        ],
    }
    ver = VerificationReceipt.create(vp, producer={"component": "test", "version": "1"}, parents=[ctx])
    dec = decide(ctx, None, ver).payload

    assert dec["disposition"] == "INFORM"
    assert dec["semantic_review"] == "no_objection"
    assert dec["review_context"] == "shared"
    summary = dec["human_summary"]
    assert "Número y unidad comprobados en la fuente. Significado asignado por el modelo." in summary
    assert "Revisión semántica sin objeciones en la misma conversación (shared)." in summary
    assert "«Invoice A totals 1200 EUR.» -> invoice total" in summary
    assert "«A credit of 200 EUR applies.» -> credit" in summary
    assert dec["quote_concept_pairs"] == [
        {
            "claim_id": "p1",
            "quote": "Invoice A totals 1200 EUR.",
            "concept": "invoice total",
            "entity": "invoice A",
            "value": 1200,
            "unit": "EUR",
            "kind": "literal",
            "document_id": "doc_1",
        },
        {
            "claim_id": "p2",
            "quote": "A credit of 200 EUR applies.",
            "concept": "credit",
            "entity": "invoice A",
            "value": 200,
            "unit": "EUR",
            "kind": "literal",
            "document_id": "doc_1",
        },
    ]


def test_verify_claim_preserves_review_context_and_mcp_report_exposes_fields():
    src = "Widget X weighs 50 kg."
    plan_proposal = {
        "facts": [
            {
                "name": "w",
                "kind": "literal",
                "entity": "Widget X",
                "predicate": "weight",
                "concept": "weight",
                "value": 50,
                "unit": "kg",
                "polarity": 1,
                "document_id": "spec",
                "quote": "Widget X weighs 50 kg.",
            }
        ],
        "goals": [
            {
                "name": "g1",
                "subject": "Widget X",
                "predicate": "weight",
                "concept": "weight",
                "value": 50,
                "unit": "kg",
                "kind": "fact",
                "polarity": 1,
                "claim_span": "Widget X weighs 50 kg.",
                "conclusion": "c1",
                "steps": [{"name": "c1", "operation": "identity", "args": ["w"]}],
            }
        ],
    }
    review_ok = {"issues": []}

    model = _StubModel(identity={"transport": "conversation"}, responses=[plan_proposal, review_ok])
    res = verify_claim(
        {"spec": src},
        "Widget X weighs 50 kg.",
        model=model,
        max_retries=0,
    )
    dec = res.decision.payload
    assert dec["disposition"] == "INFORM"
    assert dec["semantic_review"] == "no_objection"
    assert dec["review_context"] == "shared"
    assert len(dec["quote_concept_pairs"]) == 1
    assert dec["quote_concept_pairs"][0]["quote"] == "Widget X weighs 50 kg."
    assert dec["quote_concept_pairs"][0]["concept"] == "weight"
    assert "Número y unidad comprobados en la fuente. Significado asignado por el modelo." in dec["human_summary"]

    conv = _load_mcp_module("conversation.py")

    class _FakeBatch:
        run_id = "chat-test"
        results = None
        record = {"inputs": {"claim": "Widget X weighs 50 kg."}, "gate_result": res.to_dict()}

    rep = conv.report(_FakeBatch())
    assert rep["semantic_review"] == "no_objection"
    assert rep["review_context"] == "shared"
    assert "Número y unidad comprobados en la fuente." in rep["human_summary"]
    assert len(rep["quote_concept_pairs"]) == 1
