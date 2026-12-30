"""Tests for gate-layers-planner-43: nonlinear math primitives, dosing/enzyme units, and {interpreted, interpreted} selector alignment."""
from __future__ import annotations

from fractions import Fraction
import math
import pytest
from _layer_fixtures import PRODUCER

from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective, progress
from claimlayer.v4.contracts import DecisionReceipt, GateResult, VerificationReceipt
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.equivalence import certify, equivalent
from claimlayer.v4.intermediate import compile_named, formula_tree
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.semantic.models import SourceDocument
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.quantities import product_scale
from claimlayer.v4.reconstruction import ExpressionError, evaluate_expression
from claimlayer.v4.selector_alignment import pairs, reviewed_pairs, translate
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


def _verify_single_goal(sources: dict[str, str], raw_plan: dict, *, value: float | int | bool | str, unit: str | None = None):
    claim_text = "Compute answer."
    ctx = build_context(sources, claim_text)
    ctx = bind_objective(ctx, {"question": "Compute answer", "value_type": "number"}, "answer", None, "unit_fp")
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    plan_in = dict(raw_plan)
    goals = plan_in.get("goals") or []
    assert len(goals) == 1
    goals[0].setdefault("subject", "patient")
    goals[0].setdefault("predicate", "ans")
    goals[0].setdefault("concept", "ans")
    goals[0]["value"] = value
    goals[0]["unit"] = unit
    compiled, _ = compile_named(plan_in, {"sources": ctx.payload["sources"], "original_claim": claim_text})
    task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=PHYSICAL_UNITS)
    prem = build_premises(compiled["premises"], ctx, task, profile, PRODUCER)
    plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
    vp = verify_derivation(ctx, task, prem, plan, profile=profile).payload
    certify(vp, plan.payload, PHYSICAL_UNITS)
    return vp


def test_nonlinear_primitives_exact_clinical_formulas() -> None:
    # CKD-EPI-like fractional power and exponential age term
    expr_ckd, _ = formula_tree("142 * (cr / qty(0.7, 'mg/dL')) ** -1.2 * 0.9938 ** (age / qty(1, 'years'))")
    val_ckd, u_ckd = evaluate_expression(
        expr_ckd,
        {"cr": Fraction(14, 10), "age": 50},
        units_env={"cr": "mg/dL", "age": "years"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
    )
    assert u_ckd is None
    expected_ckd = 142 * ((1.4 / 0.7) ** -1.2) * (0.9938 ** 50)
    assert abs(float(val_ckd) - expected_ckd) < 1e-6

    # MELD-like ln() and log alias
    expr_ln, _ = formula_tree("3.78 * ln(bili / qty(1, 'mg/dL'))")
    val_ln, u_ln = evaluate_expression(
        expr_ln,
        {"bili": Fraction(25, 10)},
        units_env={"bili": "mg/dL"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
    )
    assert u_ln is None
    assert abs(float(val_ln) - 3.78 * math.log(2.5)) < 1e-9

    expr_log, _ = formula_tree("log(bili / qty(1, 'mg/dL'))")
    assert expr_log["op"] == "ln"

    # log10 and exp
    expr_l10, _ = formula_tree("log10(x)")
    assert evaluate_expression(expr_l10, {"x": 1000}, unit_registry=PHYSICAL_UNITS) == 3

    expr_exp, _ = formula_tree("exp(x)")
    val_exp = evaluate_expression(expr_exp, {"x": -2}, unit_registry=PHYSICAL_UNITS)
    assert abs(float(val_exp) - math.exp(-2)) < 1e-9

    # FIB-4 sqrt(ALT) and QTc Fridericia cube root
    expr_sqrt, _ = formula_tree("sqrt(alt / qty(1, 'U/L'))")
    val_sqrt = evaluate_expression(
        expr_sqrt,
        {"alt": 36},
        units_env={"alt": "U/L"},
        unit_registry=PHYSICAL_UNITS,
    )
    assert val_sqrt == 6

    expr_qtc, _ = formula_tree("qt / ((rr / qty(1, 'seconds')) ** (1 / 3))")
    val_qtc, u_qtc = evaluate_expression(
        expr_qtc,
        {"qt": 400, "rr": Fraction(8, 10)},
        units_env={"qt": "ms", "rr": "seconds"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
    )
    assert u_qtc == "ms"
    assert abs(float(val_qtc) - (400 / (0.8 ** (1 / 3)))) < 1e-6


def test_nonlinear_primitives_reject_dimensions_and_domain_errors() -> None:
    for formula, env, uenv in [
        ("sqrt(alt)", {"alt": 36}, {"alt": "U/L"}),
        ("ln(bili)", {"bili": 2}, {"bili": "mg/dL"}),
        ("log10(age)", {"age": 10}, {"age": "years"}),
        ("exp(qt)", {"qt": 1}, {"qt": "ms"}),
        ("cr ** 0.5", {"cr": 1}, {"cr": "mg/dL"}),
    ]:
        expr, _ = formula_tree(formula)
        with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
            evaluate_expression(expr, env, units_env=uenv, unit_registry=PHYSICAL_UNITS)

    for formula, env in [
        ("sqrt(x)", {"x": -1}),
        ("ln(x)", {"x": 0}),
        ("ln(x)", {"x": -2}),
        ("log10(x)", {"x": 0}),
        ("exp(x)", {"x": 600}),
        ("x ** 0.5", {"x": -4}),
        ("x ** -1", {"x": 0}),
        ("x ** 150", {"x": 2}),
        ("x ** 1500.5", {"x": 2}),
    ]:
        expr, _ = formula_tree(formula)
        with pytest.raises(ExpressionError):
            evaluate_expression(expr, env, unit_registry=PHYSICAL_UNITS)


def test_symbolic_equivalence_sqrt_vs_half_power_and_monomial_pow() -> None:
    sources = {
        "note": "Patient ALT is 36 U/L.",
        "rule": "Compute dimensionless factor from ALT in U/L.",
    }
    base_facts = [
        {"name": "alt", "kind": "literal", "document_id": "note", "quote": "Patient ALT is 36 U/L.", "entity": "patient", "event": "", "concept": "alt", "value": 36, "unit": "U/L"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "Compute dimensionless factor from ALT in U/L.", "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]
    vp_sqrt = _verify_single_goal(sources, {
        "facts": base_facts,
        "goals": [{"steps": [{"name": "ans", "formula": "sqrt(alt / qty(1, 'U/L'))", "unit": None, "rule_sources": ["r1"]}]}],
    }, value=6)
    vp_dec = _verify_single_goal(sources, {
        "facts": base_facts,
        "goals": [{"steps": [{"name": "ans", "formula": "(alt / qty(1, 'U/L')) ** 0.5", "unit": None, "rule_sources": ["r1"]}]}],
    }, value=6)
    vp_frac = _verify_single_goal(sources, {
        "facts": base_facts,
        "goals": [{"steps": [{"name": "ans", "formula": "(alt / qty(1, 'U/L')) ** (1 / 2)", "unit": None, "rule_sources": ["r1"]}]}],
    }, value=6)
    vp_diff = _verify_single_goal(sources, {
        "facts": base_facts,
        "goals": [{"steps": [{"name": "ans", "formula": "(alt / qty(1, 'U/L')) ** 0.6", "unit": None, "rule_sources": ["r1"]}]}],
    }, value=round(36 ** 0.6, 6))

    c_sqrt = vp_sqrt["goals"][0]["operation_certificate"]
    c_dec = vp_dec["goals"][0]["operation_certificate"]
    c_frac = vp_frac["goals"][0]["operation_certificate"]
    c_diff = vp_diff["goals"][0]["operation_certificate"]

    assert vp_sqrt["goals"][0]["derivation_status"] == "valid"
    assert vp_sqrt["goals"][0]["reliability"]["grade"] == "C"
    assert equivalent(c_sqrt, c_dec) is True
    assert equivalent(c_sqrt, c_frac) is True
    assert equivalent(c_sqrt, c_diff) is False


def test_dosing_and_enzymology_units_and_product_scale() -> None:
    doc = SourceDocument(
        document_id="note",
        text=(
            "Patient takes oxycodone 30 mg 3 times a day, methadone 45 mg/day, "
            "and fentanyl 25 µg/day. Labs: AST 28 IU/L, platelets 21 x 10^4/uL, corrupted 21 104/uL."
        ),
    )
    docs = {"note": doc}

    res_freq = verify_premise_grounding(
        {"claim_id": "p1", "kind": "literal", "document_id": "note", "quote": "Patient takes oxycodone 30 mg 3 times a day", "entity": "patient", "value": 3, "unit": "1/day"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_freq.grounded is True

    res_mme = verify_premise_grounding(
        {"claim_id": "p2", "kind": "literal", "document_id": "note", "quote": "methadone 45 mg/day", "entity": "methadone", "value": 45, "unit": "mg/day"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_mme.grounded is True

    res_ast = verify_premise_grounding(
        {"claim_id": "p3", "kind": "literal", "document_id": "note", "quote": "AST 28 IU/L", "entity": "AST", "value": 28, "unit": "U/L"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_ast.grounded is True

    res_plt = verify_premise_grounding(
        {"claim_id": "p4", "kind": "literal", "document_id": "note", "quote": "platelets 21 x 10^4/uL", "entity": "platelets", "value": 21, "unit": "10^4/uL"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_plt.grounded is True

    res_bad = verify_premise_grounding(
        {"claim_id": "p5", "kind": "literal", "document_id": "note", "quote": "corrupted 21 104/uL", "entity": "patient", "value": 21, "unit": "10^4/uL"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    # The quote is real and names no other owner, so the reading stands on the model's word: never as a stated unit.
    assert "unit_inferred" in res_bad.checks_passed
    assert "unit_correspondence" not in res_bad.checks_passed

    expr_mul, _ = formula_tree("dose * freq")
    assert product_scale(expr_mul, {"dose": "mg", "freq": "1/day"}, "mg/day", PHYSICAL_UNITS) == 1
    assert product_scale(expr_mul, {"dose": "mcg", "freq": "1/day"}, "mg/day", PHYSICAL_UNITS) == Fraction(1, 1000)
    assert product_scale(expr_mul, {"dose": "g", "freq": "1/day"}, "mg/day", PHYSICAL_UNITS) == 1000


def test_interpreted_interpreted_selector_alignment_supports_operand_branches() -> None:
    note = "The patient awaits a scheduled joint replacement and remained confined to bed for 4 days."
    rule = "Elective arthroplasty adds 5 points. Bed rest >72 hours adds 2 points."
    sources = {"note": note, "rule": rule}
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    obj = {"question": "Compute score", "value_type": "number"}
    fp = "unit_fp"

    ctx1 = bind_objective(build_context(sources, "Compute score"), obj, "question", None, fp)
    raw1 = {
        "facts": [
            {"name": "arth", "kind": "interpreted", "document_id": "note", "quote": "awaits a scheduled joint replacement", "entity": "patient", "event": "", "concept": "elective_arthroplasty", "value": "Elective major lower extremity arthroplasty", "unit": None},
            {"name": "bed", "kind": "interpreted", "document_id": "note", "quote": "remained confined to bed for 4 days", "entity": "patient", "event": "", "concept": "bed_rest_72h", "value": "Patient confined to bed >72 hours", "unit": None},
            {"name": "r1", "kind": "quote", "document_id": "rule", "quote": rule, "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
        ],
        "goals": [{
            "subject": "patient",
            "predicate": "score",
            "concept": "score",
            "value": None,
            "unit": "points",
            "steps": [{
                "name": "ans",
                "formula": "choose(arth == 'Elective major lower extremity arthroplasty', 5, 0) + choose(bed == 'Patient confined to bed >72 hours', 2, 0)",
                "unit": "points",
                "rule_sources": ["r1"],
            }],
        }],
    }
    c1_data, _ = compile_named(raw1, {"sources": ctx1.payload["sources"], "original_claim": "Compute score"})
    t1 = capture_task(c1_data["task"], ctx1, PRODUCER, unit_registry=PHYSICAL_UNITS)
    p1 = build_premises(c1_data["premises"], ctx1, t1, profile, PRODUCER)
    pl1 = capture_plan({"proposed_operations": c1_data["proposed_operations"], "plans": c1_data["plans"]}, t1, p1, PRODUCER)
    vp1 = verify_derivation(ctx1, t1, p1, pl1, profile=profile).payload
    certify(vp1, pl1.payload, PHYSICAL_UNITS)
    assert vp1["derivation_status"] == "valid"

    ver1 = VerificationReceipt.create(dict(vp1, semantic_review="no_objection"), producer=PRODUCER, parents=[ctx1])
    dec1 = DecisionReceipt.create(dict(disposition="INFORM", authorized=False), producer=PRODUCER, parents=[ctx1, ver1])
    g1_res = GateResult(ctx1, t1, p1, pl1, ver1, dec1, {})

    ctx2 = bind_objective(build_context(sources, "Score is 7 points."), obj, "answer", g1_res, fp)
    raw2 = {
        "facts": [
            {"name": "arth2", "kind": "interpreted", "document_id": "note", "quote": "awaits a scheduled joint replacement", "entity": "patient", "event": "", "concept": "elective_arthroplasty", "value": True, "unit": None},
            {"name": "bed2", "kind": "interpreted", "document_id": "note", "quote": "remained confined to bed for 4 days", "entity": "patient", "event": "", "concept": "bed_rest_72h", "value": "confined_to_bed_over_72h", "unit": None},
            {"name": "r1", "kind": "quote", "document_id": "rule", "quote": rule, "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
        ],
        "goals": [{
            "subject": "patient",
            "predicate": "score",
            "concept": "score",
            "value": 7,
            "unit": "points",
            "steps": [{
                "name": "ans",
                "formula": "choose(arth2, 5, 0) + choose(bed2 == 'confined_to_bed_over_72h', 2, 0)",
                "unit": "points",
                "rule_sources": ["r1"],
            }],
        }],
    }
    c2_data, _ = compile_named(raw2, {"sources": ctx2.payload["sources"], "original_claim": "Score is 7 points."})
    t2 = capture_task(c2_data["task"], ctx2, PRODUCER, unit_registry=PHYSICAL_UNITS)
    p2 = build_premises(c2_data["premises"], ctx2, t2, profile, PRODUCER)
    pl2 = capture_plan({"proposed_operations": c2_data["proposed_operations"], "plans": c2_data["plans"]}, t2, p2, PRODUCER)
    vp2 = verify_derivation(ctx2, t2, p2, pl2, profile=profile).payload
    certify(vp2, pl2.payload, PHYSICAL_UNITS)
    assert vp2["derivation_status"] == "valid"

    state = ctx2.payload["continuity"]
    admitted = vp2["evidence_checks"]
    cands = list(pairs(state, admitted))
    assert len(cands) == 2

    links = [{"obligation_id": item["obligation_id"], "current_id": fact["claim_id"]} for _, item, fact in cands]
    links.append({"obligation_id": "o1", "current_id": vp2["goals"][0]["goal_id"]})
    rule_prior = next(p for p in state["prior"] if p["kind"] == "rule")
    rule_cur = next(f for f in admitted if f["kind"] == "quote")
    links.append({"obligation_id": rule_prior["obligation_id"], "current_id": rule_cur["claim_id"]})

    good_review = {
        "answer_goals": [vp2["goals"][0]["goal_id"]],
        "links": links,
        "alignments": [
            {"pair_id": p["pair_id"], "equivalent": True, "quote": p["anchor"][:16].strip() or p["anchor"], "reason": "same clinical criterion"}
            for p, _, _ in cands
        ],
    }
    cont = progress(state, vp2, good_review, PHYSICAL_UNITS)
    assert cont["status"] == "fulfilled"

    bad_review = {
        "answer_goals": [vp2["goals"][0]["goal_id"]],
        "links": links,
        "alignments": [
            {"pair_id": cands[0][0]["pair_id"], "equivalent": True, "quote": "nonexistent paraphrase", "reason": "same"},
            {"pair_id": cands[1][0]["pair_id"], "equivalent": False, "quote": cands[1][0]["anchor"][:10], "reason": "different"},
        ],
    }
    assert reviewed_pairs(state, {f["claim_id"]: f for f in admitted}, bad_review) == {}
    c1 = vp1["goals"][0]["operation_certificate"]
    c2 = vp2["goals"][0]["operation_certificate"]
    assert translate(c1, c2, []) is False


def test_compound_dosing_add_sub_and_mme_equivalence() -> None:
    sources = {
        "note": (
            "Patient takes methadone 10 mg 3 times a day, tapentadol 10 mg 2 times a day, "
            "and fentanyl 500 mcg 2 times a day."
        ),
        "rule": "MME/day = (methadone mg/day * 4.7) + (tapentadol mg/day * 0.4). Equivalency converts mg/day to MME/day.",
    }
    facts = [
        {"name": "meth_dose", "kind": "literal", "document_id": "note", "quote": "methadone 10 mg 3 times a day", "entity": "methadone", "event": "", "concept": "meth_dose", "value": 10, "unit": "mg"},
        {"name": "meth_freq", "kind": "literal", "document_id": "note", "quote": "methadone 10 mg 3 times a day", "entity": "methadone", "event": "", "concept": "meth_freq", "value": 3, "unit": "1/day"},
        {"name": "tap_dose", "kind": "literal", "document_id": "note", "quote": "tapentadol 10 mg 2 times a day", "entity": "tapentadol", "event": "", "concept": "tap_dose", "value": 10, "unit": "mg"},
        {"name": "tap_freq", "kind": "literal", "document_id": "note", "quote": "tapentadol 10 mg 2 times a day", "entity": "tapentadol", "event": "", "concept": "tap_freq", "value": 2, "unit": "1/day"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]

    # Single combined formula summing two (mg * 1/day) products and converting mg/day -> MME/day
    vp_combined = _verify_single_goal(sources, {
        "facts": facts,
        "goals": [{
            "steps": [{
                "name": "ans",
                "formula": "(meth_dose * meth_freq * 4.7 + tap_dose * tap_freq * 0.4) * qty(1, 'MME/day') / (qty(1, 'mg') * qty(1, '1/day'))",
                "unit": "MME/day",
                "rule_sources": ["r1"],
            }],
        }],
    }, value=149, unit="MME/day")

    # Equivalent multi-step derivation
    vp_split = _verify_single_goal(sources, {
        "facts": facts,
        "goals": [{
            "steps": [
                {"name": "meth_daily", "formula": "meth_dose * meth_freq", "unit": "mg/day", "rule_sources": ["r1"]},
                {"name": "tap_daily", "formula": "tap_dose * tap_freq", "unit": "mg/day", "rule_sources": ["r1"]},
                {"name": "ans", "formula": "(meth_daily * 4.7 + tap_daily * 0.4) * qty(1, 'MME/day') / qty(1, 'mg/day')", "unit": "MME/day", "rule_sources": ["r1"]},
            ],
        }],
    }, value=149, unit="MME/day")

    assert vp_combined["goals"][0]["derivation_status"] == "valid"
    assert vp_combined["goals"][0]["reliability"]["grade"] == "C"
    assert vp_split["goals"][0]["derivation_status"] == "valid"
    assert equivalent(vp_combined["goals"][0]["operation_certificate"], vp_split["goals"][0]["operation_certificate"]) is True

    # Mixed-unit compound addition: mg * 1/day + mcg * 1/day
    expr_mix, _ = formula_tree("d_mg * f1 + d_mcg * f2")
    val_mix, u_mix = evaluate_expression(
        expr_mix,
        {"d_mg": 10, "f1": 3, "d_mcg": 500, "f2": 2},
        units_env={"d_mg": "mg", "f1": "1/day", "d_mcg": "mcg", "f2": "1/day"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
    )
    assert val_mix == 31 and u_mix == "mg/day"

    # Unregistered/incompatible compound product addition fails cleanly with UNIT_MISMATCH_IN_PROPOSED_EXPRESSION
    from claimlayer.v4.vocabulary import STANDARD_UNITS
    expr_bad, _ = formula_tree("a * b + c * d")
    with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
        evaluate_expression(
            expr_bad,
            {"a": 1, "b": 2, "c": 3, "d": 4},
            units_env={"a": "USD", "b": "hours", "c": "USD", "d": "hours"},
            unit_registry=STANDARD_UNITS,
        )


def test_review_prompt_includes_registry_and_abstention_guardrails() -> None:
    from claimlayer.v4.obligations import REVIEW_PROMPT

    assert "already verifies every registered unit_conversion factor" in REVIEW_PROMPT
    assert "On an abstention turn, never flag other present inputs" in REVIEW_PROMPT
