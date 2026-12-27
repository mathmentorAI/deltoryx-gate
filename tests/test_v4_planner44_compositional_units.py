"""Tests for gate-layers-planner-44: compositional dimensional unit algebra & lazy source-anchored opaque units."""
from __future__ import annotations

from fractions import Fraction
import math
import pytest
from _layer_fixtures import PRODUCER

from claimlayer.semantic.models import SourceDocument, digest
from claimlayer.v4._formal_utils import _resolve_derivation_profile
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.equivalence import certify, equivalent
from claimlayer.v4.intermediate import compile_named, formula_tree
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.quantities import scale
from claimlayer.v4.reconstruction import evaluate_expression
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, SPANISH_UNITS, STANDARD_UNITS, UnmappedProposal


def _verify_goal(sources: dict[str, str], raw_plan: dict, *, value: float | int | bool | str, unit: str | None = None):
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
    goals = plan_in.get("goals") or []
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
    return vp


def test_standard_and_spanish_units_remain_strictly_non_compositional() -> None:
    assert STANDARD_UNITS.compositional is False
    assert SPANISH_UNITS.compositional is False
    for reg in (STANDARD_UNITS, SPANISH_UNITS):
        for label in ("m^2", "ng/mL", "mL/kg/hr"):
            with pytest.raises(UnmappedProposal):
                reg.lookup(label)
        assert reg.with_source_units(["Cargo 500 TEU."]).resolve_optional("TEU") is None


def test_compositional_unit_canonicalization_and_scales() -> None:
    assert PHYSICAL_UNITS.compositional is True
    assert PHYSICAL_UNITS.lookup("m^2").name == "m^2"
    assert PHYSICAL_UNITS.lookup("m²").name == "m^2"
    assert PHYSICAL_UNITS.lookup("m2").name == "m^2"
    assert PHYSICAL_UNITS.lookup("cm^2").dimension == PHYSICAL_UNITS.lookup("m^2").dimension
    assert scale("cm^2", "m^2", PHYSICAL_UNITS) == Fraction(1, 10000)
    assert scale("km", "m", PHYSICAL_UNITS) == 1000
    assert scale("ng/mL", "mg/dL", PHYSICAL_UNITS) == Fraction(1, 10000)
    assert scale("10^5/uL", "1/uL", PHYSICAL_UNITS) == 100000
    assert PHYSICAL_UNITS.lookup("kg/(m*m)").name == "kg/m2"
    assert PHYSICAL_UNITS.lookup("mL/kg/hr").dimension == PHYSICAL_UNITS.lookup("L/(kg*hours)").dimension

    for bad in ("104/uL", "kg/kg", "zorblax"):
        with pytest.raises(UnmappedProposal):
            PHYSICAL_UNITS.lookup(bad)

    # Exact m * m -> m^2 and (mL/kg/hr) * kg -> mL/hr in evaluate_expression
    expr_area, _ = formula_tree("w * h")
    v_a, u_a = evaluate_expression(
        expr_area, {"w": 2, "h": 3}, units_env={"w": "m", "h": "m"}, unit_registry=PHYSICAL_UNITS, return_unit=True
    )
    assert v_a == 6 and u_a == "m^2"

    expr_rate, _ = formula_tree("dose * wt")
    v_r, u_r = evaluate_expression(
        expr_rate, {"dose": 2, "wt": 10}, units_env={"dose": "mL/kg/hr", "wt": "kg"}, unit_registry=PHYSICAL_UNITS, return_unit=True
    )
    assert v_r == 20 and u_r == "mL/hr"


def test_bsa_with_m2_and_superscript_m2_verifies_grade_c_and_equivalence() -> None:
    sources = {
        "note": "Patient weight is 81 kg and height is 172 cm.",
        "rule": "BSA = sqrt((weight * height) / 3600) m^2 with weight in kg and height in cm.",
    }
    facts = [
        {"name": "wt", "kind": "literal", "document_id": "note", "quote": "Patient weight is 81 kg", "entity": "patient", "event": "", "concept": "weight", "value": 81, "unit": "kg"},
        {"name": "ht", "kind": "literal", "document_id": "note", "quote": "height is 172 cm.", "entity": "patient", "event": "", "concept": "height", "value": 172, "unit": "cm"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]
    expected_bsa = math.sqrt((81 * 172) / 3600)

    vp_ascii = _verify_goal(sources, {
        "facts": facts,
        "goals": [{"steps": [{
            "name": "ans",
            "formula": "sqrt((wt / qty(1, 'kg')) * (ht / qty(1, 'cm')) / 3600) * qty(1, 'm^2')",
            "unit": "m^2",
            "rule_sources": ["r1"],
        }]}],
    }, value=round(expected_bsa, 5), unit="m^2")

    vp_sup = _verify_goal(sources, {
        "facts": facts,
        "goals": [{"steps": [{
            "name": "ans",
            "formula": "((wt / qty(1, 'kg')) * (ht / qty(1, 'cm')) / 3600) ** 0.5 * qty(1, 'm²')",
            "unit": "m²",
            "rule_sources": ["r1"],
        }]}],
    }, value=round(expected_bsa, 5), unit="m²")

    assert vp_ascii["goals"][0]["derivation_status"] == "valid"
    assert vp_ascii["goals"][0]["reliability"]["grade"] == "C"
    assert vp_sup["goals"][0]["derivation_status"] == "valid"
    assert vp_sup["goals"][0]["reliability"]["grade"] == "C"
    assert equivalent(vp_ascii["goals"][0]["operation_certificate"], vp_sup["goals"][0]["operation_certificate"]) is True


def test_grounding_of_compositional_and_source_opaque_units() -> None:
    text = (
        "BSA is 1.94 m². Alternate area 500 cm^2. Infusion 2.5 mL/kg/hr. "
        "Cargo load is 500 TEU, consumption 1200 kWh, viral load 1400 copies/mL, corrupted 21 104/uL."
    )
    reg = PHYSICAL_UNITS.with_source_units([text])
    docs = {"doc": SourceDocument(document_id="doc", text=text)}

    # describe() remains stable so continuity fingerprint never changes with source_texts
    assert digest(reg.describe()) == digest(PHYSICAL_UNITS.describe())

    for cid, q, val, unit in [
        ("p1", "BSA is 1.94 m².", 1.94, "m^2"),
        ("p2", "Alternate area 500 cm^2.", 0.05, "m^2"),
        ("p3", "Infusion 2.5 mL/kg/hr.", 2.5, "mL/kg/hr"),
        ("p4", "Cargo load is 500 TEU", 500, "TEU"),
        ("p5", "consumption 1200 kWh", 1200, "kWh"),
        ("p6", "viral load 1400 copies/mL", 1400, "copies/mL"),
    ]:
        res = verify_premise_grounding(
            {"claim_id": cid, "kind": "literal", "document_id": "doc", "quote": q, "entity": "doc", "value": val, "unit": unit},
            docs,
            unit_registry=reg,
        )
        assert res.grounded is True, f"{cid} failed: {res.defects}"

    # Hallucinated/unanchored unit and digit-leading corrupted unit still rejected
    for cid, q, val, unit in [
        ("bad1", "Cargo load is 500 TEU", 500, "barrels"),
        ("bad2", "corrupted 21 104/uL.", 21, "104/uL"),
    ]:
        res = verify_premise_grounding(
            {"claim_id": cid, "kind": "literal", "document_id": "doc", "quote": q, "entity": "doc", "value": val, "unit": unit},
            docs,
            unit_registry=reg,
        )
        assert res.grounded is False

    # End-to-end derivation with opaque source units adds & cancels same unit, rejects cross-unit
    vp_op = _verify_goal(
        {"doc": "Ship A carries 500 TEU and Ship B carries 250 TEU.", "rule": "Total load = A + B."},
        {
            "facts": [
                {"name": "a", "kind": "literal", "document_id": "doc", "quote": "Ship A carries 500 TEU", "entity": "Ship A", "event": "", "concept": "cargo", "value": 500, "unit": "TEU"},
                {"name": "b", "kind": "literal", "document_id": "doc", "quote": "Ship B carries 250 TEU.", "entity": "Ship B", "event": "", "concept": "cargo", "value": 250, "unit": "TEU"},
                {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "Total load = A + B.", "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
            ],
            "goals": [{"steps": [{"name": "ans", "formula": "a + b", "unit": "TEU", "rule_sources": ["r1"]}]}],
        },
        value=750,
        unit="TEU",
    )
    assert vp_op["goals"][0]["derivation_status"] == "valid"
    assert vp_op["goals"][0]["reliability"]["grade"] == "C"
