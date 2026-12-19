"""Tests for gate-layers-planner-47: exact RationalPoly (P/Q), abstention-gap discharge, mM/micro-IU aliases."""
from __future__ import annotations

import pytest
from _layer_fixtures import PRODUCER

from claimlayer.semantic.models import SourceDocument, digest
from claimlayer.v4._formal_utils import _resolve_derivation_profile
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective, progress
from claimlayer.v4.equivalence import certify, equivalent
from claimlayer.v4.intermediate import compile_named
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, STANDARD_UNITS, UnmappedProposal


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


def test_rational_polynomial_equivalence_and_cancellation() -> None:
    sources = {
        "note": "Sodium 140 mEq/L, chloride 100 mEq/L, bicarbonate 18 mEq/L, albumin 3.2 g/dL.",
        "rule": "DR = (AG - 12) / (24 - HCO3), AG = Na - (Cl + HCO3); CorrAG = AG + 2.5 * (4 - Alb).",
    }
    facts = [
        {"name": "na", "kind": "literal", "document_id": "note", "quote": "Sodium 140 mEq/L", "entity": "patient", "event": "", "concept": "sodium", "value": 140, "unit": "mEq/L"},
        {"name": "cl", "kind": "literal", "document_id": "note", "quote": "chloride 100 mEq/L", "entity": "patient", "event": "", "concept": "chloride", "value": 100, "unit": "mEq/L"},
        {"name": "hco3", "kind": "literal", "document_id": "note", "quote": "bicarbonate 18 mEq/L", "entity": "patient", "event": "", "concept": "bicarb", "value": 18, "unit": "mEq/L"},
        {"name": "alb", "kind": "literal", "document_id": "note", "quote": "albumin 3.2 g/dL", "entity": "patient", "event": "", "concept": "albumin", "value": 3.2, "unit": "g/dL"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]

    # Delta ratio: (na - (cl + hco3) - 12) / (24 - hco3) == -(12 + hco3 + cl - na) / (hco3 - 24)
    dr_expected = (140 - (100 + 18) - 12) / (24 - 18)
    c1 = _verify_single(
        sources,
        {
            "facts": facts[:3] + [facts[4]],
            "goals": [{"original_quote": "Compute answer.", "steps": [
                {"name": "ag", "formula": "na - (cl + hco3)", "unit": "mEq/L", "rule_sources": ["r1"], "applicability": []},
                {"name": "dr", "formula": "(ag - qty(12, 'mEq/L')) / (qty(24, 'mEq/L') - hco3)", "unit": None, "rule_sources": ["r1"], "applicability": []},
            ]}],
        },
        value=dr_expected,
        unit=None,
    )
    c2 = _verify_single(
        sources,
        {
            "facts": facts[:3] + [facts[4]],
            "goals": [{"original_quote": "Compute answer.", "steps": [
                {"name": "dr", "formula": "(qty(12, 'mEq/L') + hco3 + cl - na) / (hco3 - qty(24, 'mEq/L'))", "unit": None, "rule_sources": ["r1"], "applicability": []},
            ]}],
        },
        value=dr_expected,
        unit=None,
    )
    assert c1.get("status") is None and c2.get("status") is None
    assert equivalent(c1, c2)

    # Multi-term common denominator addition + nested Albumin Corrected Delta Ratio equivalence
    c_alb1 = _verify_single(
        sources,
        {
            "facts": facts,
            "goals": [{"original_quote": "Compute answer.", "steps": [
                {"name": "ag", "formula": "na - (cl + hco3)", "unit": "mEq/L", "rule_sources": ["r1"], "applicability": []},
                {"name": "cag", "formula": "ag + qty(2.5, 'mEq/L') * (4 - alb / qty(1, 'g/dL'))", "unit": "mEq/L", "rule_sources": ["r1"], "applicability": []},
                {"name": "dr", "formula": "(cag - qty(12, 'mEq/L')) / (qty(24, 'mEq/L') - hco3)", "unit": None, "rule_sources": ["r1"], "applicability": []},
            ]}],
        },
        value=(140 - 118 + 2.5 * (4 - 3.2) - 12) / 6,
        unit=None,
    )
    c_alb2 = _verify_single(
        sources,
        {
            "facts": facts,
            "goals": [{"original_quote": "Compute answer.", "steps": [
                {"name": "part1", "formula": "(na - cl - hco3 - qty(12, 'mEq/L')) / (qty(24, 'mEq/L') - hco3)", "unit": None, "rule_sources": ["r1"], "applicability": []},
                {"name": "part2", "formula": "(qty(2.5, 'mEq/L') * ((qty(4, 'g/dL') - alb) / qty(1, 'g/dL'))) / (qty(24, 'mEq/L') - hco3)", "unit": None, "rule_sources": ["r1"], "applicability": []},
                {"name": "dr", "formula": "part1 + part2", "unit": None, "rule_sources": ["r1"], "applicability": []},
            ]}],
        },
        value=(140 - 118 + 2.5 * (4 - 3.2) - 12) / 6,
        unit=None,
    )
    assert equivalent(c_alb1, c_alb2)

    # Non-equivalent denominator must strictly fail
    c_bad_den = _verify_single(
        sources,
        {
            "facts": facts[:3] + [facts[4]],
            "goals": [{"original_quote": "Compute answer.", "steps": [
                {"name": "dr", "formula": "(na - cl - hco3 - qty(12, 'mEq/L')) / (qty(25, 'mEq/L') - hco3)", "unit": None, "rule_sources": ["r1"], "applicability": []},
            ]}],
        },
        value=(140 - 118 - 12) / 7,
        unit=None,
    )
    assert not equivalent(c1, c_bad_den)

    # Exact cancellation (x - y) / (y - x) == -1 preserves nonzero_poly domain constraint
    c_cancel = _verify_single(
        sources,
        {
            "facts": [facts[0], facts[2], facts[4]],
            "goals": [{"original_quote": "Compute answer.", "steps": [
                {"name": "r", "formula": "(na - hco3) / (hco3 - na)", "unit": None, "rule_sources": ["r1"], "applicability": []},
            ]}],
        },
        value=-1,
        unit=None,
    )
    assert c_cancel["form"]["terms"] == [[[], "-1"]]
    assert len(c_cancel["form"]["nonzero"]) == 1


def test_mm_molarity_and_micro_iu_opaque_unification() -> None:
    # STANDARD_UNITS stays untouched
    with pytest.raises(UnmappedProposal):
        STANDARD_UNITS.lookup("mM/L")
    assert PHYSICAL_UNITS.lookup("mM/L").name == "mmol/L"
    assert PHYSICAL_UNITS.lookup("mmol/l").name == "mmol/L"
    assert PHYSICAL_UNITS.lookup("mEq/l").name == "mEq/L"

    res_mm = verify_premise_grounding(
        raw_premise={
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "note",
            "quote": "sodium 125 mM/L",
            "entity": "patient",
            "predicate": "sodium",
            "concept": "sodium",
            "value": 125,
            "unit": "mmol/L",
        },
        documents={"note": SourceDocument(document_id="note", text="Blood chemistry showed sodium 125 mM/L.")},
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_mm.grounded is True

    # Unicode micro symbols (U+00B5, U+03BC) and ASCII 'u' share grounding for both registered and opaque units
    reg_iu = PHYSICAL_UNITS.with_source_units(["Immunoreactive insulin was 14.5 μIU/mL."])
    iu1 = reg_iu.lookup("μIU/mL")
    iu2 = reg_iu.lookup("µIU/mL")
    iu3 = reg_iu.lookup("uIU/mL")
    assert iu1.name == iu2.name == iu3.name == "uIU/mL"
    assert iu1.dimension == iu2.dimension == iu3.dimension == "enzyme_activity_u_l"

    reg = PHYSICAL_UNITS.with_source_units(["Catalytic activity was 2.5 μkat/L."])
    u1 = reg.lookup("μkat/L")
    u2 = reg.lookup("µkat/L")
    u3 = reg.lookup("ukat/L")
    assert u1.dimension == u2.dimension == u3.dimension == "opaque:ukat/l"


def test_stale_abstention_gap_discharged_only_when_question_valid_with_zero_unmet_inputs() -> None:
    state = {
        "key": "k1",
        "response_kind": "question",
        "turn": 4,
        "objective": {"question": "Compute FENa", "value_type": "number"},
        "prior": [
            {
                "obligation_id": "o1",
                "kind": "gap",
                "category": "evidence",
                "turn": 1,
                "predicate": "present:weight",
                "source_response_kind": "abstention",
            }
        ],
    }
    goal_valid = {
        "goal_id": "g1",
        "derivation_status": "valid",
        "formal_comparison": "not_evaluated",
        "conclusion": {"value": 2.7, "unit": "percent"},
        "proof": {"operand_leaves": [], "applicability_leaves": [], "rule_leaves": []},
    }
    vp_clean = {
        "derivation_status": "valid",
        "semantic_review": "no_objection",
        "unmet_inputs": [],
        "goals": [goal_valid],
        "evidence_checks": [],
        "interpretations": [],
        "repair_checks": [],
    }
    review_ok = {"answer_goals": ["g1"], "links": []}
    prog_clean = progress(state, vp_clean, review_ok, PHYSICAL_UNITS)
    assert prog_clean["status"] == "fulfilled"
    assert prog_clean["checks"][0]["status"] == "rechecked"
    assert prog_clean["checks"][0]["discharged_by"] == "independent_question_derivation"

    # With non-empty unmet_inputs -> must remain open!
    vp_unmet = dict(vp_clean, unmet_inputs=[{"concept": "creatinine"}])
    prog_unmet = progress(state, vp_unmet, review_ok, PHYSICAL_UNITS)
    assert prog_unmet["status"] == "open"
    assert prog_unmet["checks"][0]["status"] == "open"

    # Requirement (not gap) -> never auto-discharged
    state_req = dict(state, prior=[{**state["prior"][0], "kind": "requirement"}])
    prog_req = progress(state_req, vp_clean, review_ok, PHYSICAL_UNITS)
    assert prog_req["status"] == "open"
    assert prog_req["checks"][0]["status"] == "open"
