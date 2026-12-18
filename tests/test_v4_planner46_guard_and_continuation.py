"""Tests for gate-layers-planner-46: linear-scaled/2-arg extremum guard normalization & sound continuation."""
from __future__ import annotations

import pytest
from _layer_fixtures import PRODUCER

from claimlayer.semantic.models import SourceDocument
from claimlayer.v4._formal_utils import _resolve_derivation_profile
from claimlayer.v4.conclusions import continuation_reason
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective
from claimlayer.v4.equivalence import certify, equivalent
from claimlayer.v4.intermediate import compile_named
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation


def _verify_single(sources: dict[str, str], raw_plan: dict, *, value: float, unit: str | None = None):
    claim_text = "Compute answer."
    ctx = build_context(sources, claim_text)
    profile, _, unit_fp = _resolve_derivation_profile(
        None,
        "physical",
        claim_text,
        {k: SourceDocument(document_id=k, text=v) for k, v in sources.items()},
    )
    ctx = bind_objective(ctx, {"question": "Compute answer", "value_type": "number"}, "answer", None, unit_fp)
    plan_in = dict(raw_plan)
    goals = plan_in["goals"]
    assert len(goals) == 1
    goals[0].setdefault("subject", "patient")
    goals[0].setdefault("predicate", "ans")
    goals[0].setdefault("concept", "ans")
    goals[0]["value"] = value
    goals[0]["unit"] = unit
    compiled, _ = compile_named(plan_in, {"sources": ctx.payload["sources"], "original_claim": claim_text})
    task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=profile.effective_unit_registry())
    prem = build_premises(compiled["premises"], ctx, task, profile, PRODUCER)
    plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
    vp = verify_derivation(ctx, task, prem, plan, profile=profile).payload
    certify(vp, plan.payload, profile.effective_unit_registry())
    assert vp["goals"][0]["derivation_status"] == "valid"
    return vp["goals"][0]["operation_certificate"]


def test_scaled_min_max_matches_choose_and_applicability_guards() -> None:
    sources = {
        "note": "A 54-year-old male with serum creatinine 0.8 mg/dL, actual weight 65 kg, IBW 70 kg.",
        "rule": "Cap age at 70 years; floor creatinine at 0.7 mg/dL; dose weight is min(ibw, actual_weight).",
    }
    facts_age = [
        {"name": "age", "kind": "literal", "document_id": "note", "quote": "54-year-old", "entity": "patient", "event": "", "concept": "age", "value": 54, "unit": "years"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]
    cert_choose = _verify_single(
        sources,
        {"facts": facts_age, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "choose(age > qty(70, 'years'), 70, age / qty(1, 'years'))", "unit": None, "rule_sources": ["r1"], "applicability": []}]}]},
        value=54,
        unit=None,
    )
    cert_min = _verify_single(
        sources,
        {"facts": facts_age, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "min(age / qty(1, 'years'), 70)", "unit": None, "rule_sources": ["r1"], "applicability": []}]}]},
        value=54,
        unit=None,
    )
    cert_app = _verify_single(
        sources,
        {"facts": facts_age, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "age / qty(1, 'years')", "unit": None, "rule_sources": ["r1"], "applicability": [{"fact": "age", "operator": "le", "value": 70, "unit": "years"}]}]}]},
        value=54,
        unit=None,
    )
    assert equivalent(cert_choose, cert_min)
    assert equivalent(cert_min, cert_app)

    # Negative: different cap threshold (65 vs 70) must NEVER be equivalent
    cert_min_65 = _verify_single(
        sources,
        {"facts": facts_age, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "min(age / qty(1, 'years'), 65)", "unit": None, "rule_sources": ["r1"], "applicability": []}]}]},
        value=54,
        unit=None,
    )
    assert not equivalent(cert_min, cert_min_65)

    # max(cr / qty(1, 'mg/dL'), 0.7) == choose(cr < qty(0.7, 'mg/dL'), 0.7, cr / qty(1, 'mg/dL'))
    facts_cr = [
        {"name": "cr", "kind": "literal", "document_id": "note", "quote": "serum creatinine 0.8 mg/dL", "entity": "patient", "event": "", "concept": "creatinine", "value": 0.8, "unit": "mg/dL"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]
    cert_cr_choose = _verify_single(
        sources,
        {"facts": facts_cr, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "choose(cr < qty(0.7, 'mg/dL'), 0.7, cr / qty(1, 'mg/dL'))", "unit": None, "rule_sources": ["r1"], "applicability": []}]}]},
        value=0.8,
        unit=None,
    )
    cert_cr_max = _verify_single(
        sources,
        {"facts": facts_cr, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "max(cr / qty(1, 'mg/dL'), 0.7)", "unit": None, "rule_sources": ["r1"], "applicability": []}]}]},
        value=0.8,
        unit=None,
    )
    assert equivalent(cert_cr_choose, cert_cr_max)

    # Two-variable min(ibw, wt) == choose(ibw < wt, ibw, wt)
    facts_wt = [
        {"name": "ibw", "kind": "literal", "document_id": "note", "quote": "IBW 70 kg", "entity": "patient", "event": "", "concept": "ibw", "value": 70, "unit": "kg"},
        {"name": "wt", "kind": "literal", "document_id": "note", "quote": "actual weight 65 kg", "entity": "patient", "event": "", "concept": "weight", "value": 65, "unit": "kg"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]
    cert_2v_min = _verify_single(
        sources,
        {"facts": facts_wt, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "min(ibw, wt)", "unit": "kg", "rule_sources": ["r1"], "applicability": []}]}]},
        value=65,
        unit="kg",
    )
    cert_2v_choose = _verify_single(
        sources,
        {"facts": facts_wt, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "choose(ibw < wt, ibw, wt)", "unit": "kg", "rule_sources": ["r1"], "applicability": []}]}]},
        value=65,
        unit="kg",
    )
    assert equivalent(cert_2v_min, cert_2v_choose)


def test_continuation_reason_handles_evidence_split_and_unrequired_abstentions_safely() -> None:
    assert continuation_reason("answer", False, [None, "insufficient_evidence"]) == "inconsistent_evidence_retrieval"
    assert continuation_reason("answer", False, ["insufficient_evidence", None]) == "inconsistent_evidence_retrieval"
    assert continuation_reason("answer", False, ["insufficient_evidence", "insufficient_evidence"]) is None
    assert continuation_reason(
        "abstention",
        False,
        ["insufficient_evidence", "insufficient_evidence"],
        all_unmet_empty=True,
    ) == "unrequired_abstention_field"
    assert continuation_reason(
        "abstention",
        False,
        ["insufficient_evidence", "insufficient_evidence"],
        all_unmet_empty=False,
    ) is None
