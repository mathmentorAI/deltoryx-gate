"""Synthetic unit tests for boolean_basis (stated, inferred, not_mentioned) and policy toggle."""
from __future__ import annotations

import pytest

from claimlayer.semantic.models import SourceDocument
from claimlayer.v4.orchestration import verify_claim
from claimlayer.v4.plan_synthesis import DERIVATION_PLANNER_PROMPT_VERSION, build_named_schema
from claimlayer.v4.premise_builder import bind_premise
from claimlayer.v4.vocabulary import STANDARD_UNITS


class _StubModel:
    def __init__(self, responses):
        self.identity = {"transport": "conversation"}
        self._responses = list(responses)
        self._idx = 0

    def complete(self, system, payload, response_format=None):
        out = self._responses[self._idx]
        self._idx += 1
        return {"output": out, "usage": {}, "response_model": "stub-1", "provider_response": {}}


def _doc(doc_id: str, text: str) -> dict[str, SourceDocument]:
    return {doc_id: SourceDocument(document_id=doc_id, text=text)}


def test_bind_premise_boolean_basis_values_and_rejections():
    docs = _doc("note", "The inspector reported absence of leaks and minor surface wear.")

    # stated (works cleanly with value=True even on a negative-sounding criterion)
    rec_stated = bind_premise(
        {
            "claim_id": "p1",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "The inspector reported absence of leaks and minor surface wear.",
            "entity": "unit_7",
            "predicate": "absence_of_leaks",
            "concept": "absence of leaks",
            "value": True,
            "unit": None,
            "boolean_basis": "stated",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_stated["grade"] == "E"
    assert rec_stated["boolean_basis"] == "stated"

    # inferred requires nonempty basis_note
    with pytest.raises(ValueError, match="MISSING_BASIS_NOTE"):
        bind_premise(
            {
                "claim_id": "p2",
                "kind": "interpreted",
                "document_id": "note",
                "quote": "The inspector reported absence of leaks and minor surface wear.",
                "entity": "unit_7",
                "predicate": "needs_repaint",
                "concept": "needs repaint",
                "value": True,
                "unit": None,
                "boolean_basis": "inferred",
            },
            docs,
            STANDARD_UNITS,
        )

    rec_inf = bind_premise(
        {
            "claim_id": "p2",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "The inspector reported absence of leaks and minor surface wear.",
            "entity": "unit_7",
            "predicate": "needs_repaint",
            "concept": "needs repaint",
            "value": True,
            "unit": None,
            "boolean_basis": "inferred",
            "basis_note": "Minor surface wear triggers cosmetic repainting.",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_inf["grade"] == "E"
    assert rec_inf["boolean_basis"] == "inferred"
    assert rec_inf["basis_note"] == "Minor surface wear triggers cosmetic repainting."

    # affirmed / negated are explicitly rejected
    for bad_basis in ("affirmed", "negated", "assumed"):
        with pytest.raises(ValueError, match="INVALID_BOOLEAN_BASIS"):
            bind_premise(
                {
                    "claim_id": "p3",
                    "kind": "interpreted",
                    "document_id": "note",
                    "quote": "The inspector reported absence of leaks and minor surface wear.",
                    "entity": "unit_7",
                    "predicate": "leaks",
                    "concept": "leaks",
                    "value": False,
                    "unit": None,
                    "boolean_basis": bad_basis,
                },
                docs,
                STANDARD_UNITS,
            )

    # not_mentioned is allowed WITHOUT quote
    rec_nm = bind_premise(
        {
            "claim_id": "p4",
            "kind": "interpreted",
            "document_id": "note",
            "entity": "unit_7",
            "predicate": "structural_crack",
            "concept": "structural crack",
            "value": False,
            "unit": None,
            "boolean_basis": "not_mentioned",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_nm["grade"] == "E"
    assert rec_nm["boolean_basis"] == "not_mentioned"
    assert rec_nm["evidence"]["quote"] == ""
    assert "boolean_not_mentioned" in rec_nm["checks_passed"]


def test_verify_claim_not_mentioned_informs_by_default_and_escalates_by_policy():
    sources = {
        "record": "Inspection report: pump pressure is stable.",
        "policy_doc": "Checklist rule: add 1 point if vibration is present, 0 otherwise; add 1 point if corrosion is present.",
    }
    claim = "The checklist score is 0."
    proposal = {
        "facts": [
            {
                "name": "rule_vib",
                "kind": "quote",
                "document_id": "policy_doc",
                "quote": "Checklist rule: add 1 point if vibration is present, 0 otherwise; add 1 point if corrosion is present.",
            },
            {
                "name": "has_vibration",
                "kind": "interpreted",
                "document_id": "record",
                "entity": "pump",
                "predicate": "vibration",
                "concept": "vibration",
                "value": False,
                "unit": None,
                "polarity": 1,
                "boolean_basis": "not_mentioned",
                "default_rule_id": "rule_vib",
            },
            {
                "name": "has_corrosion",
                "kind": "interpreted",
                "document_id": "record",
                "entity": "pump",
                "predicate": "corrosion",
                "concept": "corrosion",
                "value": False,
                "unit": None,
                "polarity": 1,
                "boolean_basis": "not_mentioned",
            },
        ],
        "goals": [
            {
                "name": "g1",
                "subject": "pump",
                "predicate": "checklist_score",
                "concept": "checklist score",
                "value": 0,
                "unit": None,
                "kind": "fact",
                "polarity": 1,
                "claim_span": claim,
                "conclusion": "score",
                "steps": [
                    {
                        "name": "score",
                        "formula": "choose(has_vibration, 1, 0) + choose(has_corrosion, 1, 0)",
                        "unit": None,
                        "rule_sources": ["rule_vib"],
                    }
                ],
            }
        ],
    }
    review_ok = {"issues": []}

    # Default policy: INFORM, Grade E, conditioned, enumerates both assumptions explicitly
    res_inform = verify_claim(sources, claim, model=_StubModel([proposal, review_ok]), max_retries=0)
    dec = res_inform.decision.payload
    vp = res_inform.verification.payload
    assert dec["disposition"] == "INFORM"
    assert vp["goals"][0]["reliability"]["grade"] == "E"
    assert dec["conditioned_on_assumptions"] is True
    assert len(dec["unmentioned_assumptions"]) == 2
    by_concept = {a["concept"]: a for a in dec["unmentioned_assumptions"]}
    assert by_concept["vibration"]["rule_check_scope"] == "quote_exists_in_source_only"
    assert by_concept["vibration"]["default_rule_quote"].startswith("Checklist rule:")
    assert by_concept["corrosion"]["rule_check_scope"] == "no_rule_cited"
    assert by_concept["corrosion"]["default_rule_id"] is None

    summary = dec["human_summary"]
    assert "Resultado condicionado a suposiciones por datos no mencionados:" in summary
    assert "Gate comprueba que la cita existe en la fuente, no que autorice la suposición" in summary
    assert "sin regla que lo autorice" in summary

    grade_e_reasons = vp["goals"][0]["reliability"]["grade_e_reasons"]
    assert all(r["yes_no_basis"] == "not_mentioned" for r in grade_e_reasons)

    # Single policy toggle: escalate_on_unmentioned_assumptions=True -> ESCALATE
    res_esc = verify_claim(
        sources,
        claim,
        model=_StubModel([proposal, review_ok]),
        max_retries=0,
        escalate_on_unmentioned_assumptions=True,
    )
    dec_esc = res_esc.decision.payload
    assert dec_esc["disposition"] == "ESCALATE"
    assert dec_esc["escalation_category"] == "unmentioned_assumptions"
    assert "UNMENTIONED_ASSUMPTIONS_REQUIRE_REVIEW" in dec_esc["reasons"]


def test_omitted_boolean_basis_stays_undetermined_without_repair():
    sources = {"record": "The device passed inspection."}
    claim = "The device passed inspection."
    proposal = {
        "facts": [
            {
                "name": "passed",
                "kind": "interpreted",
                "document_id": "record",
                "quote": "The device passed inspection.",
                "entity": "device",
                "predicate": "passed_inspection",
                "concept": "passed inspection",
                "value": True,
                "unit": None,
                "polarity": 1,
            }
        ],
        "goals": [
            {
                "name": "g1",
                "subject": "device",
                "predicate": "passed_inspection",
                "concept": "passed inspection",
                "value": True,
                "unit": None,
                "kind": "fact",
                "polarity": 1,
                "claim_span": claim,
                "conclusion": "c1",
                "steps": [{"name": "c1", "operation": "identity", "args": ["passed"]}],
            }
        ],
    }
    res = verify_claim(sources, claim, model=_StubModel([proposal, {"issues": []}]), max_retries=0)
    assert res.decision.payload["disposition"] == "INFORM"
    assert res.decision.payload["conditioned_on_assumptions"] is False
    reasons = res.verification.payload["goals"][0]["reliability"]["grade_e_reasons"]
    assert reasons[0]["yes_no_basis"] == "undetermined"


def test_prompt_version_bumped_and_schema_supports_not_mentioned():
    assert DERIVATION_PLANNER_PROMPT_VERSION == "gate-layers-planner-52"
    schema = build_named_schema(["doc_1"], ["kg"])
    variants = schema["properties"]["facts"]["items"]["anyOf"]
    assert len(variants) == 3
    nm = variants[2]
    assert nm["properties"]["boolean_basis"]["enum"] == ["not_mentioned"]
    assert "quote" not in nm["properties"]
