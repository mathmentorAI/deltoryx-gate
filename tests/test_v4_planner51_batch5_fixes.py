"""Tests for gate-layers-planner-51: Unicode/space thousands separators, microliter aliases,
algebraic normalization of built-in arithmetic ops, and abstention/default-branch review prompts."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "claim-layer" / "src"))

from claimlayer.semantic.models import digest
from claimlayer.v4.equivalence import equivalent, signature
from claimlayer.v4.fidelity import (
    _extract_typed_v4_quantity_details,
    _extract_standalone_decimal_spans_untyped,
)
from claimlayer.v4.normalizers import normalize_separator_number
from claimlayer.v4.obligations import REVIEW_PROMPT
from claimlayer.v4.plan_synthesis import DERIVATION_PLANNER_PROMPT_VERSION
from claimlayer.v4.premise_grounding import _extract_clause_numbers
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, STANDARD_UNITS


def _fact(cid: str, concept: str | None, kind: str, value, unit=None, quote: str = "src", doc: str = "patient_note", start: int = 0) -> dict:
    return {
        "claim_id": cid,
        "concept": concept,
        "entity": "patient",
        "event": "",
        "predicate": concept or cid,
        "semantic_id": concept or cid,
        "conditions": [],
        "scope": {},
        "revision_mode": "source",
        "polarity": 1,
        "kind": kind,
        "value": value,
        "unit": unit,
        "value_fixed_by_source": kind == "literal",
        "unit_provenance": "explicit" if unit else "none",
        "evidence": {"document_id": doc, "revision": "r1", "start": start, "end": start + len(quote), "quote": quote},
    }


def test_normalize_separator_number_unicode_and_ascii_spaces():
    assert normalize_separator_number("160\u202f000") == "160000"
    assert normalize_separator_number("160\u00a0000") == "160000"
    assert normalize_separator_number("160\u2009000") == "160000"
    assert normalize_separator_number("160\u2007000") == "160000"
    assert normalize_separator_number("167 000") == "167000"
    assert normalize_separator_number("1 250.50") == "1250.5"
    assert normalize_separator_number("16 00") is None


def test_fidelity_unicode_thousands_and_microliter_aliases():
    text1 = "reduced platelet count of 160\u202f000 per microliter"
    det1, _ = _extract_typed_v4_quantity_details(text1, PHYSICAL_UNITS)
    assert len(det1) == 1
    assert det1[0][0] == Decimal("160000000000")
    assert det1[0][1] == "1/L"
    assert det1[0][3] == "1/uL"

    text2 = "platelet count 160,000 per mcL"
    det2, _ = _extract_typed_v4_quantity_details(text2, PHYSICAL_UNITS)
    assert len(det2) == 1
    assert det2[0][0] == Decimal("160000000000")
    assert det2[0][3] == "1/uL"

    text3 = "platelets of 167 000"
    spans3 = _extract_standalone_decimal_spans_untyped(text3, [])
    vals3 = {v for v, _ in spans3}
    assert Decimal("167000") in vals3
    clause_vals3 = {v for v, _ in _extract_clause_numbers(text3)}
    assert Decimal("167000") in clause_vals3

    # Non-shadowing: occupied unit span "500 mg" must stay intact and not merge with "2"
    text4 = "on day 2 500 mg was given"
    det4, occ4 = _extract_typed_v4_quantity_details(text4, PHYSICAL_UNITS)
    assert len(det4) == 1
    assert det4[0][3] == "mg"
    spans4 = _extract_standalone_decimal_spans_untyped(text4, occ4)
    assert all(v != Decimal("2500") for v, _ in spans4)
    assert any(v == Decimal("2") for v, _ in spans4)

    # STANDARD_UNITS must remain untouched
    assert STANDARD_UNITS.resolve_optional("per microliter") is None
    assert STANDARD_UNITS.resolve_optional("per mcL") is None


def test_builtin_add_and_formula_sum_are_equivalent():
    facts = {
        "p1": _fact("p1", "eye_response", "interpreted", "To pain", quote="To pain", start=0),
        "p2": _fact("p2", None, "quote", None, quote="GCS rules.", doc="clinical_protocol", start=0),
        "p3": _fact("p3", "motor_response", "interpreted", "Extension to pain", quote="Extension to pain", start=10),
        "p4": _fact("p4", "verbal_response", "interpreted", "Inappropriate words", quote="Inappropriate words", start=30),
    }

    def _case_expr(var_name: str, mapping: list[tuple[str, int]], default: int) -> dict:
        expr: dict = {"const": default}
        for label, pts in reversed(mapping):
            expr = {
                "op": "if",
                "args": [
                    {"op": "eq", "args": [{"input": var_name}, {"const": label}]},
                    {"const": pts},
                    expr,
                ],
            }
        return expr

    def _case_branches(expr: dict, var_name: str, val: str) -> dict:
        out: list[dict] = []
        node = expr
        while node.get("op") == "if":
            cond = node["args"][0]
            label = cond["args"][1]["const"]
            truth = val == label
            out.append({
                "node": digest(node),
                "operation": "if",
                "selected": 1 if truth else 2,
                "truth": truth,
                "condition": cond,
                "readings": {var_name: {"value": val, "unit": None}},
            })
            node = node["args"][1] if truth else node["args"][2]
        return {"decisions": out}

    eye_op = {
        "name": "eye_op",
        "inputs": ["eye_response"],
        "expression": _case_expr("eye_response", [("Spontaneously", 4), ("To pain", 2)], 4),
    }
    verbal_op = {
        "name": "verbal_op",
        "inputs": ["verbal_response"],
        "expression": _case_expr("verbal_response", [("Oriented", 5), ("Inappropriate words", 3)], 5),
    }
    motor_op = {
        "name": "motor_op",
        "inputs": ["motor_response"],
        "expression": _case_expr("motor_response", [("Obeys commands", 6), ("Extension to pain", 2)], 6),
    }
    eye_details = _case_branches(eye_op["expression"], "eye_response", "To pain")
    verbal_details = _case_branches(verbal_op["expression"], "verbal_response", "Inappropriate words")
    motor_details = _case_branches(motor_op["expression"], "motor_response", "Extension to pain")
    sum3_op = {
        "name": "sum3_op",
        "inputs": ["a", "b", "c"],
        "expression": {
            "op": "add",
            "args": [
                {"op": "add", "args": [{"input": "a"}, {"input": "b"}]},
                {"input": "c"},
            ],
        },
    }

    goal1 = {
        "goal_id": "g1",
        "proof": {
            "root": "c_total",
            "operand_leaves": ["p1", "p3", "p4"],
            "rule_leaves": ["p2"],
            "applicability_leaves": [],
        },
        "verified_steps": [
            {"step_id": "s1", "operation": "eye_op", "operation_version": "1", "premises": ["p1"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_eye", "recomputed_unit": None, "details": eye_details},
            {"step_id": "s2", "operation": "verbal_op", "operation_version": "1", "premises": ["p4"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_verb", "recomputed_unit": None, "details": verbal_details},
            {"step_id": "s3", "operation": "motor_op", "operation_version": "1", "premises": ["p3"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_mot", "recomputed_unit": None, "details": motor_details},
            {"step_id": "s4", "operation": "sum3_op", "operation_version": "1", "premises": ["c_eye", "c_verb", "c_mot"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_total", "recomputed_unit": None, "details": {}},
        ],
    }
    plan1 = {
        "assumptions": [],
        "proposed_operations": [eye_op, verbal_op, motor_op, sum3_op],
        "goals": [
            {
                "goal_id": "g1",
                "steps": [
                    {"step_id": "s1", "parameters": {}, "assumptions": []},
                    {"step_id": "s2", "parameters": {}, "assumptions": []},
                    {"step_id": "s3", "parameters": {}, "assumptions": []},
                    {"step_id": "s4", "parameters": {}, "assumptions": []},
                ],
            }
        ],
    }

    goal2 = {
        "goal_id": "g1",
        "proof": {
            "root": "c_total",
            "operand_leaves": ["p1", "p3", "p4"],
            "rule_leaves": ["p2"],
            "applicability_leaves": [],
        },
        "verified_steps": [
            {"step_id": "s1", "operation": "eye_op", "operation_version": "1", "premises": ["p1"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_eye", "recomputed_unit": None, "details": eye_details},
            {"step_id": "s2", "operation": "verbal_op", "operation_version": "1", "premises": ["p4"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_verb", "recomputed_unit": None, "details": verbal_details},
            {"step_id": "s3", "operation": "motor_op", "operation_version": "1", "premises": ["p3"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_mot", "recomputed_unit": None, "details": motor_details},
            {"step_id": "s4a", "operation": "add", "operation_version": "1", "premises": ["c_eye", "c_verb"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_ev", "recomputed_unit": None, "details": {}},
            {"step_id": "s4b", "operation": "add", "operation_version": "1", "premises": ["c_ev", "c_mot"], "rule_sources": ["p2"], "applicability": [], "conclusion_id": "c_total", "recomputed_unit": None, "details": {}},
        ],
    }
    plan2 = {
        "assumptions": [],
        "proposed_operations": [eye_op, verbal_op, motor_op],
        "goals": [
            {
                "goal_id": "g1",
                "steps": [
                    {"step_id": "s1", "parameters": {}, "assumptions": []},
                    {"step_id": "s2", "parameters": {}, "assumptions": []},
                    {"step_id": "s3", "parameters": {}, "assumptions": []},
                    {"step_id": "s4a", "parameters": {}, "assumptions": []},
                    {"step_id": "s4b", "parameters": {}, "assumptions": []},
                ],
            }
        ],
    }

    sig1 = signature(goal1, facts, plan1, PHYSICAL_UNITS)
    sig2 = signature(goal2, facts, plan2, PHYSICAL_UNITS)
    assert sig1["form"] == sig2["form"]
    assert equivalent(sig1, sig2)


def test_builtin_identity_sub_mul_div_match_formulas():
    facts = {
        "p1": _fact("p1", "alpha", "literal", 10, quote="10", start=0),
        "p2": _fact("p2", "beta", "literal", 4, quote="4", start=5),
        "p3": _fact("p3", None, "quote", None, quote="rule.", doc="doc", start=0),
    }

    for builtin_op, expr_op in [("sub", "sub"), ("mul", "mul"), ("div", "div")]:
        g_builtin = {
            "goal_id": "g1",
            "proof": {"root": "c1", "operand_leaves": ["p1", "p2"], "rule_leaves": ["p3"], "applicability_leaves": []},
            "verified_steps": [
                {"step_id": "s0", "operation": "identity", "operation_version": "1", "premises": ["p1"], "rule_sources": [], "applicability": [], "conclusion_id": "c0", "recomputed_unit": None, "details": {}},
                {"step_id": "s1", "operation": builtin_op, "operation_version": "1", "premises": ["c0", "p2"], "rule_sources": ["p3"], "applicability": [], "conclusion_id": "c1", "recomputed_unit": None, "details": {}},
            ],
        }
        p_builtin = {
            "assumptions": [],
            "proposed_operations": [],
            "goals": [{"goal_id": "g1", "steps": [{"step_id": "s0", "parameters": {}, "assumptions": []}, {"step_id": "s1", "parameters": {}, "assumptions": []}]}],
        }
        g_formula = {
            "goal_id": "g1",
            "proof": {"root": "c1", "operand_leaves": ["p1", "p2"], "rule_leaves": ["p3"], "applicability_leaves": []},
            "verified_steps": [
                {"step_id": "s1", "operation": "f_op", "operation_version": "1", "premises": ["p1", "p2"], "rule_sources": ["p3"], "applicability": [], "conclusion_id": "c1", "recomputed_unit": None, "details": {}},
            ],
        }
        p_formula = {
            "assumptions": [],
            "proposed_operations": [{"name": "f_op", "inputs": ["x", "y"], "expression": {"op": expr_op, "args": [{"input": "x"}, {"input": "y"}]}}],
            "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "parameters": {}, "assumptions": []}]}],
        }
        s_b = signature(g_builtin, facts, p_builtin, PHYSICAL_UNITS)
        s_f = signature(g_formula, facts, p_formula, PHYSICAL_UNITS)
        assert s_b["form"] == s_f["form"]
        assert equivalent(s_b, s_f)


def test_builtin_non_polynomial_falls_back_safely_to_congruence():
    facts = {
        "p1": _fact("p1", "alpha", "literal", 10, quote="10", start=0),
    }
    goal = {
        "goal_id": "g1",
        "proof": {"root": "c1", "operand_leaves": ["p1"], "rule_leaves": [], "applicability_leaves": []},
        "verified_steps": [
            {"step_id": "s1", "operation": "identity", "operation_version": "1", "premises": ["p1"], "rule_sources": [], "applicability": [], "conclusion_id": "c1", "recomputed_unit": None, "details": {}},
        ],
    }
    plan = {
        "assumptions": [],
        "proposed_operations": [],
        "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "parameters": {"custom": True}, "assumptions": []}]}],
    }
    sig = signature(goal, facts, plan, PHYSICAL_UNITS)
    assert sig["form"]["terms"]


def test_duplicate_operand_identity_rejected_for_repair():
    from _layer_fixtures import PRODUCER
    from claimlayer.semantic.models import SourceDocument
    from claimlayer.v4._formal_utils import _resolve_derivation_profile
    from claimlayer.v4.context import build_context
    from claimlayer.v4.continuity import bind_objective
    from claimlayer.v4.equivalence import certify
    from claimlayer.v4.intermediate import compile_named
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation

    sources = {
        "patient_note": "Patient takes 20 mg of tramadol and 20 mg of methadone.",
        "protocol": "Sum both daily doses in mg.",
    }
    claim_text = "Total dose is 40 mg."

    def _run_with_concepts(c1: str, c2: str) -> dict:
        ctx = build_context(sources, claim_text)
        profile, _, unit_fp = _resolve_derivation_profile(
            None,
            "physical",
            claim_text,
            {k: SourceDocument(document_id=k, text=v) for k, v in sources.items()},
        )
        ctx = bind_objective(ctx, {"question": "Total dose?", "value_type": "number"}, "answer", None, unit_fp)
        named = {
            "facts": [
                {
                    "name": "tramadol_dose",
                    "concept": c1,
                    "kind": "literal",
                    "document_id": "patient_note",
                    "quote": "20 mg of tramadol",
                    "entity": "patient",
                    "value": 20,
                    "unit": "mg",
                },
                {
                    "name": "methadone_dose",
                    "concept": c2,
                    "kind": "literal",
                    "document_id": "patient_note",
                    "quote": "20 mg of methadone",
                    "entity": "patient",
                    "value": 20,
                    "unit": "mg",
                },
                {
                    "name": "rule_sum",
                    "concept": None,
                    "kind": "quote",
                    "document_id": "protocol",
                    "quote": "Sum both daily doses in mg.",
                    "entity": "patient",
                },
            ],
            "goals": [
                {
                    "subject": "patient",
                    "predicate": "total_dose",
                    "concept": "total_dose",
                    "value": 40,
                    "unit": "mg",
                    "original_quote": claim_text,
                    "steps": [
                        {
                            "name": "total",
                            "operation": "add",
                            "args": ["tramadol_dose", "methadone_dose"],
                            "parameters": {},
                            "rule_sources": ["rule_sum"],
                            "applicability": [],
                        }
                    ],
                    "missing": [],
                }
            ],
        }
        compiled, _ = compile_named(named, {"sources": ctx.payload["sources"], "original_claim": claim_text})
        task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=profile.effective_unit_registry())
        prem = build_premises(compiled["premises"], ctx, task, profile, PRODUCER)
        plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
        vp = verify_derivation(ctx, task, prem, plan, profile=profile).payload
        certify(vp, plan.payload, profile.effective_unit_registry())
        return vp

    dup_vp = _run_with_concepts("dose amount", "dose amount")
    assert dup_vp["derivation_status"] == "invalid"
    dup_issues = [i for i in dup_vp["issues"] if i.get("code") == "DUPLICATE_OPERAND_IDENTITY"]
    assert len(dup_issues) == 1
    assert len(dup_issues[0]["claim_ids"]) == 2

    ok_vp = _run_with_concepts("tramadol dose", "methadone dose")
    assert ok_vp["derivation_status"] == "valid"
    cert = ok_vp["goals"][0]["operation_certificate"]
    assert cert.get("fingerprint") is not None


def test_planner51_prompts_and_orchestration_hint():
    from claimlayer.v4.plan_synthesis import BACKWARD_PROMPT

    assert DERIVATION_PLANNER_PROMPT_VERSION == "gate-layers-planner-51"
    assert "do NOT flag in issues that the field is unnecessary or unrelated to the objective" in REVIEW_PROMPT
    assert "explicit default/fallback" in REVIEW_PROMPT
    assert "never reject both the default branch and abstention" in REVIEW_PROMPT
    assert "Never embed unit names (such as percentage, fraction, or mg/dL) inside concept" in BACKWARD_PROMPT
    assert "Never mentally convert a verbatim percentage such as 30% into an interpreted decimal fraction (0.3)" in BACKWARD_PROMPT
    orch_src = (ROOT / "claim-layer" / "src" / "claimlayer" / "v4" / "orchestration.py").read_text(encoding="utf-8")
    assert "include top-level reinterpretation=true with complete goals." in orch_src
