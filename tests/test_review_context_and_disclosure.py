"""Unit tests for review_context, per-premise disclosure text, and quote -> concept pairs."""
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


def _decide_with_premises(src: str, claim: str, evidence_checks: list[dict], *, grade: str = "A", value=1000, unit="EUR"):
    ctx = build_context({"doc_1": src}, claim)
    leaf_ids = [rec["claim_id"] for rec in evidence_checks]
    vp = {
        "derivation_status": "valid",
        "semantic_review": "no_objection",
        "review_context": "shared",
        "evidence_checks": evidence_checks,
        "goals": [
            {
                "goal_id": "g1",
                "target": {"value": value, "unit": unit, "conditions": [], "polarity": 1},
                "derivation_status": "valid",
                "formal_comparison": "satisfied",
                "proof_verdict": "proved",
                "conclusion": {"claim_id": "c1", "value": value, "unit": unit},
                "reliability": {"grade": grade},
                "assumptions": [],
                "proof": {"operand_leaves": leaf_ids, "applicability_leaves": []},
                "verified_steps": [],
            }
        ],
    }
    ver = VerificationReceipt.create(vp, producer={"component": "test", "version": "1"}, parents=[ctx])
    return decide(ctx, None, ver).payload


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
        live.identity["review_context"] = "isolated"
        assert _resolve_review_context(_DummyPlanner(live)) == "shared"

    assert _resolve_review_context(_DummyPlanner(_StubModel(identity=None))) == "unknown"
    assert _resolve_review_context(_DummyPlanner(_StubModel(identity={"provider": "custom"}))) == "unknown"
    assert _resolve_review_context(_DummyPlanner(_StubModel(identity={"review_context": "isolated"}))) == "isolated"
    assert _resolve_review_context(_DummyPlanner(_StubModel(identity={"review_context": "shared"}))) == "shared"


def test_disclosure_all_literal_shows_counts_values_and_pairs():
    src = "Invoice A totals 1200 EUR. A credit of 200 EUR applies."
    dec = _decide_with_premises(
        src,
        "The balance due on invoice A is 1000 EUR.",
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "grade": "A",
                "value_fixed_by_source": True,
                "unit_provenance": "explicit",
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
                "value_fixed_by_source": True,
                "unit_provenance": "explicit",
                "entity": "invoice A",
                "concept": "credit",
                "predicate": "credit",
                "value": 200,
                "unit": "EUR",
                "evidence": {"document_id": "doc_1", "quote": "A credit of 200 EUR applies."},
            },
        ],
    )
    summary = dec["human_summary"]
    assert "2 números y unidades comprobados en la fuente." in summary
    assert "Significado asignado por el modelo." in summary
    assert "Revisión semántica sin objeciones en la misma conversación (shared)." in summary
    assert "«Invoice A totals 1200 EUR.» -> invoice total = 1200 EUR" in summary
    assert "«A credit of 200 EUR applies.» -> credit = 200 EUR" in summary
    assert len(dec["quote_concept_pairs"]) == 2


def test_disclosure_separates_unitless_number_and_literal_text():
    src = "Count is 3. Subject sex is female. Weight is 70 kg."
    dec = _decide_with_premises(
        src,
        "Score is 3.",
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "grade": "A",
                "value_fixed_by_source": True,
                "unit_provenance": "none",
                "entity": "subject",
                "concept": "item count",
                "predicate": "count",
                "value": 3,
                "unit": None,
                "evidence": {"document_id": "doc_1", "quote": "Count is 3."},
            },
            {
                "claim_id": "p2",
                "kind": "literal",
                "grade": "A",
                "value_fixed_by_source": True,
                "unit_provenance": "none",
                "entity": "subject",
                "concept": "sex",
                "predicate": "sex",
                "value": "female",
                "unit": None,
                "evidence": {"document_id": "doc_1", "quote": "Subject sex is female."},
            },
            {
                "claim_id": "p3",
                "kind": "literal",
                "grade": "A",
                "value_fixed_by_source": True,
                "unit_provenance": "explicit",
                "entity": "subject",
                "concept": "weight",
                "predicate": "weight",
                "value": 70,
                "unit": "kg",
                "evidence": {"document_id": "doc_1", "quote": "Weight is 70 kg."},
            },
        ],
        grade="A",
        value=3,
        unit=None,
    )
    summary = dec["human_summary"]
    assert "1 número y unidad comprobados en la fuente; 1 número sin unidad comprobado en la fuente; 1 texto literal comprobado en la fuente." in summary
    assert "«Count is 3.» -> item count = 3" in summary
    assert "«Subject sex is female.» -> sex = female" in summary
    assert "«Weight is 70 kg.» -> weight = 70 kg" in summary


def test_disclosure_booleans_only_never_claims_verified_numbers():
    src = "The contract includes an automatic renewal clause. No early termination fee applies."
    dec = _decide_with_premises(
        src,
        "The score is 1 point.",
        [
            {
                "claim_id": "p1",
                "kind": "interpreted",
                "grade": "E",
                "value_fixed_by_source": False,
                "unit_provenance": "none",
                "entity": "contract",
                "concept": "automatic renewal",
                "predicate": "auto_renewal",
                "value": True,
                "unit": None,
                "evidence": {"document_id": "doc_1", "quote": "The contract includes an automatic renewal clause."},
            },
            {
                "claim_id": "p2",
                "kind": "interpreted",
                "grade": "E",
                "value_fixed_by_source": False,
                "unit_provenance": "none",
                "entity": "contract",
                "concept": "early termination fee",
                "predicate": "termination_fee",
                "value": False,
                "unit": None,
                "evidence": {"document_id": "doc_1", "quote": "No early termination fee applies."},
            },
        ],
        grade="E",
        value=1,
        unit="points",
    )
    summary = dec["human_summary"]
    assert "2 criterios interpretados por el modelo (sin datos literales comprobados en la fuente)." in summary
    assert "números y unidades comprobados" not in summary
    assert "«The contract includes an automatic renewal clause.» -> automatic renewal = true" in summary
    assert "«No early termination fee applies.» -> early termination fee = false" in summary


def test_disclosure_inferred_unit_never_claims_verified_unit():
    src = "Measured temperature was 38.2 at intake."
    dec = _decide_with_premises(
        src,
        "Temperature is 38.2 degC.",
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "grade": "E",
                "value_fixed_by_source": True,
                "unit_provenance": "inferred",
                "entity": "subject",
                "concept": "temperature",
                "predicate": "temp",
                "value": 38.2,
                "unit": "degC",
                "evidence": {"document_id": "doc_1", "quote": "Measured temperature was 38.2 at intake."},
            }
        ],
        grade="E",
        value=38.2,
        unit="degC",
    )
    summary = dec["human_summary"]
    assert "1 unidad deducida o compartida por el modelo." in summary
    assert "valor y unidad comprobados en la fuente" not in summary
    assert "«Measured temperature was 38.2 at intake.» -> temperature = 38.2 degC" in summary


def test_disclosure_mixed_premises_and_long_quote_never_truncated():
    long_quote = (
        "During the annual compliance review conducted across all regional branches, the operations "
        "committee confirmed that the primary facility maintained continuous certification without any "
        "recorded suspension or administrative penalty during the entire fiscal year."
    )
    assert len(long_quote) > 120
    src = f"Baseline fee is 500 EUR. Surcharge is 25. {long_quote}"
    dec = _decide_with_premises(
        src,
        "Total is 525 EUR.",
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "grade": "A",
                "value_fixed_by_source": True,
                "unit_provenance": "explicit",
                "entity": "account",
                "concept": "baseline fee",
                "predicate": "baseline_fee",
                "value": 500,
                "unit": "EUR",
                "evidence": {"document_id": "doc_1", "quote": "Baseline fee is 500 EUR."},
            },
            {
                "claim_id": "p2",
                "kind": "literal",
                "grade": "E",
                "value_fixed_by_source": True,
                "unit_provenance": "inferred",
                "entity": "account",
                "concept": "surcharge",
                "predicate": "surcharge",
                "value": 25,
                "unit": "EUR",
                "evidence": {"document_id": "doc_1", "quote": "Surcharge is 25."},
            },
            {
                "claim_id": "p3",
                "kind": "interpreted",
                "grade": "E",
                "value_fixed_by_source": False,
                "unit_provenance": "none",
                "entity": "account",
                "concept": "continuous certification",
                "predicate": "certified",
                "value": True,
                "unit": None,
                "evidence": {"document_id": "doc_1", "quote": long_quote},
            },
        ],
        grade="E",
        value=525,
        unit="EUR",
    )
    summary = dec["human_summary"]
    assert "1 número y unidad comprobados en la fuente; 1 unidad deducida o compartida por el modelo; 1 criterio interpretado por el modelo." in summary
    assert "[p3 (doc_1), cita completa en quote_concept_pairs] -> continuous certification = true" in summary
    assert "..." not in summary
    p3_pair = next(p for p in dec["quote_concept_pairs"] if p["claim_id"] == "p3")
    assert p3_pair["quote"] == long_quote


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
    assert "1 número y unidad comprobados en la fuente." in dec["human_summary"]
    assert "«Widget X weighs 50 kg.» -> weight = 50 kg" in dec["human_summary"]

    conv = _load_mcp_module("conversation.py")

    class _FakeBatch:
        run_id = "chat-test"
        results = None
        record = {"inputs": {"claim": "Widget X weighs 50 kg."}, "gate_result": res.to_dict()}

    rep = conv.report(_FakeBatch())
    assert rep["semantic_review"] == "no_objection"
    assert rep["review_context"] == "shared"
    assert "1 número y unidad comprobados en la fuente." in rep["human_summary"]
    assert len(rep["quote_concept_pairs"]) == 1
