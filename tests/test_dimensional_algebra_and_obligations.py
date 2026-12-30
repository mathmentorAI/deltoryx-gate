"""Offline engineering checks for canonical dimensional algebra, compositional source-anchored rate units,
semantic mandatory obligations, and honest escalation classification.

These deterministic pytest checks are NOT live-LLM product evaluations (see AGENTS.md).
"""
from __future__ import annotations

from fractions import Fraction
import pytest

from _layer_fixtures import PRODUCER, goal_row, step
from claimlayer.semantic.models import EvidenceRef, SourceDocument, digest
from claimlayer.v4._formal_utils import _resolve_derivation_profile
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective
from claimlayer.v4.decision_policy import decide
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.equivalence import certify, equivalent
from claimlayer.v4.evaluation import VerificationBudget, evaluate_response
from claimlayer.v4.intermediate import compile_named, formula_tree
from claimlayer.v4.justification import (
    ClaimNode,
    InferenceStep,
    JustificationGraph,
    infer_conclusion_semantic_domain,
)
from claimlayer.v4.operations import build_default_operation_catalog
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import bind_premise, build_premises
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.proof_search import proof_verdict
from claimlayer.v4.quantities import (
    DimSignature,
    dim_signature,
    div_signatures,
    mul_signatures,
    resolve_exact_product_unit,
    resolve_signature_unit,
)
from claimlayer.v4.reconstruction import (
    ExpressionError,
    ProposedOperation,
    _make_executor,
    evaluate_expression,
)
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, SPANISH_UNITS, STANDARD_UNITS, UnmappedProposal


def _run_named_plan(sources: dict[str, str], claim_text: str, raw_plan: dict, *, unit_profile: str = "standard"):
    ctx = build_context(sources, claim_text)
    profile, _, unit_fp = _resolve_derivation_profile(
        None,
        unit_profile,
        claim_text,
        {k: SourceDocument(document_id=k, text=v) for k, v in sources.items()},
    )
    ctx = bind_objective(ctx, {"question": "Verify claim.", "value_type": "number"}, "answer", None, unit_fp)
    compiled, _ = compile_named(raw_plan, {"sources": ctx.payload["sources"], "original_claim": claim_text})
    task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=profile.effective_unit_registry())
    prem = build_premises(compiled["premises"], ctx, task, profile, PRODUCER)
    plan = capture_plan(
        {"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]},
        task,
        prem,
        PRODUCER,
    )
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    vp = ver.payload
    certify(vp, plan.payload, profile.effective_unit_registry())
    dec = decide(ctx, task, ver, unit_registry=profile.effective_unit_registry())
    return ctx, task, prem, plan, vp, dec


# ---------------------------------------------------------------------------
# 1. Canonical dimensional algebra (quantities, reconstruction, operations)
# ---------------------------------------------------------------------------

def test_canonical_dim_signature_algebra_and_standard_fingerprint() -> None:
    assert STANDARD_UNITS.compositional is False
    assert SPANISH_UNITS.compositional is False

    s_count = dim_signature("count", STANDARD_UNITS)
    s_eur = dim_signature("EUR", STANDARD_UNITS)
    s_pct = dim_signature("percent", STANDARD_UNITS)
    assert s_count.is_dimensionless and s_count.factor == 1
    assert s_pct.is_dimensionless and s_pct.factor == Fraction(1, 100)

    prod = mul_signatures([s_count, s_eur])
    assert prod.exponents == (("currency:EUR", 1),)
    assert prod.factor == 1
    assert resolve_signature_unit(prod, STANDARD_UNITS) == ("EUR", Fraction(1))
    assert resolve_exact_product_unit(["count", "EUR"], STANDARD_UNITS) == "EUR"
    assert resolve_exact_product_unit(["EUR", "multiple"], STANDARD_UNITS) == "EUR"

    quot = div_signatures(s_eur, s_count)
    assert resolve_signature_unit(quot, STANDARD_UNITS) == ("EUR", Fraction(1))

    # Percent scaling stays exact (single factor 1/100)
    prod_pct = mul_signatures([s_eur, s_pct])
    assert resolve_signature_unit(prod_pct, STANDARD_UNITS) == ("EUR", Fraction(1, 100))

    # Same-dimension product without declared non-dynamic unit returns None when allow_dynamic=False
    ft_in_sig = mul_signatures([dim_signature("ft", PHYSICAL_UNITS), dim_signature("in", PHYSICAL_UNITS)])
    assert resolve_signature_unit(ft_in_sig, PHYSICAL_UNITS, allow_dynamic=False) is None


def test_evaluate_expression_handles_count_cancellation_and_rejects_mismatch() -> None:
    expr, _ = formula_tree("seat_count * price_per_seat - fixed_discount")
    val, unit = evaluate_expression(
        expr,
        {"seat_count": 12, "price_per_seat": 50, "fixed_discount": 40},
        units_env={"seat_count": "count", "price_per_seat": "EUR", "fixed_discount": "EUR"},
        unit_registry=STANDARD_UNITS,
        return_unit=True,
    )
    assert val == 560 and unit == "EUR"

    expr_div, _ = formula_tree("total / seat_count")
    q_val, q_unit = evaluate_expression(
        expr_div,
        {"total": 600, "seat_count": 12},
        units_env={"total": "EUR", "seat_count": "count"},
        unit_registry=STANDARD_UNITS,
        return_unit=True,
    )
    assert q_val == 50 and q_unit == "EUR"

    # Intermediate compound subexpression cancelling cleanly in parent node: ((a / b) * b) - c
    expr_cancel, _ = formula_tree("((a / b) * b) - c")
    c_val, c_unit = evaluate_expression(
        expr_cancel,
        {"a": 120, "b": 4, "c": 20},
        units_env={"a": "EUR", "b": "hours", "c": "EUR"},
        unit_registry=STANDARD_UNITS,
        return_unit=True,
    )
    assert c_val == 100 and c_unit == "EUR"

    # Strict additive mismatch: count + EUR MUST still raise
    expr_bad_add, _ = formula_tree("seat_count + fixed_discount")
    with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
        evaluate_expression(
            expr_bad_add,
            {"seat_count": 12, "fixed_discount": 40},
            units_env={"seat_count": "count", "fixed_discount": "EUR"},
            unit_registry=STANDARD_UNITS,
            return_unit=True,
        )

    # Strict currency mismatch: EUR + USD MUST still raise
    with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
        evaluate_expression(
            expr_bad_add,
            {"seat_count": 12, "fixed_discount": 40},
            units_env={"seat_count": "USD", "fixed_discount": "EUR"},
            unit_registry=STANDARD_UNITS,
            return_unit=True,
        )


def test_catalog_mul_and_div_support_count_and_cancellation_keep_ft_in_rejected() -> None:
    cat = build_default_operation_catalog()
    std_prof = DomainProfile(profile_id="std", unit_registry=STANDARD_UNITS)
    phys_prof = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)

    out_mul = cat.execute(
        "mul",
        [ClaimNode("a", value=12, unit="count"), ClaimNode("b", value=50, unit="EUR")],
        {},
        std_prof,
    )
    assert out_mul.ok and out_mul.value == 600 and out_mul.unit == "EUR"

    out_div = cat.execute(
        "div",
        [ClaimNode("a", value=600, unit="EUR"), ClaimNode("b", value=12, unit="count")],
        {},
        std_prof,
    )
    assert out_div.ok and out_div.value == 50 and out_div.unit == "EUR"

    out_rate = cat.execute(
        "mul",
        [ClaimNode("a", value=2, unit="mL/kg/hr"), ClaimNode("b", value=10, unit="kg")],
        {},
        phys_prof,
    )
    assert out_rate.ok and out_rate.value == 20 and out_rate.unit == "mL/hr"

    # Unscaled same-dimension product ft * in MUST still be rejected
    out_ft_in = cat.execute(
        "mul",
        [ClaimNode("a", value=5, unit="ft"), ClaimNode("b", value=12, unit="in")],
        {},
        phys_prof,
    )
    assert out_ft_in.ok is False and out_ft_in.error_code == "UNDECLARED_COMPOUND_UNIT"


def test_compositional_rate_grounding_and_dimensional_cancellation() -> None:
    src_text = "Order B includes 12 seats at 50 EUR per seat. A fixed discount of 40 EUR applies once to the whole order."
    reg = PHYSICAL_UNITS.with_source_units([src_text])
    docs = {"order": SourceDocument(document_id="order", text=src_text)}

    # describe() remains invariant with source texts
    assert digest(reg.describe()) == digest(PHYSICAL_UNITS.describe())

    # Singular/plural regular alignment of source-anchored unit + explicit 'per' rate unit
    seat_u = reg.lookup("seats")
    rate_u = reg.lookup("EUR/seat")
    assert "opaque:seat" in seat_u.dimension
    assert "opaque:seat" in rate_u.dimension

    gr_seats = verify_premise_grounding(
        {"claim_id": "p1", "kind": "literal", "document_id": "order", "quote": src_text, "entity": "Order B", "value": 12, "unit": "seats"},
        docs,
        unit_registry=reg,
    )
    assert gr_seats.grounded is True

    bp_rate = bind_premise(
        {"claim_id": "p2", "kind": "literal", "document_id": "order", "quote": src_text, "entity": "Order B", "predicate": "unit_price", "concept": "seat unit price", "value": 50, "unit": "EUR/seat"},
        docs,
        reg,
    )
    assert bp_rate["unit_provenance"] == "explicit"
    assert bp_rate["grade"] == "A"

    # Cancellation: 12 seats * 50 EUR/seat - 40 EUR = 560 EUR
    expr, _ = formula_tree("qty_seats * rate - discount")
    val, unit = evaluate_expression(
        expr,
        {"qty_seats": 12, "rate": 50, "discount": 40},
        units_env={"qty_seats": "seats", "rate": "EUR/seat", "discount": "EUR"},
        unit_registry=reg,
        return_unit=True,
    )
    assert val == 560 and unit == "EUR"

    # Scale conversion during cancellation: 30 min * 60 EUR/hour = 30 EUR
    reg_time = PHYSICAL_UNITS.with_source_units(["Labor lasts 30 minutes at 60 EUR per hour."])
    expr_t, _ = formula_tree("dur * rate")
    t_val, t_unit = evaluate_expression(
        expr_t,
        {"dur": 30, "rate": 60},
        units_env={"dur": "min", "rate": "EUR/hours"},
        unit_registry=reg_time,
        return_unit=True,
    )
    assert t_val == 30 and t_unit == "EUR"

    # 500 mL * 2 mg/mL = 1000 mg
    expr_c, _ = formula_tree("vol * conc")
    m_val, m_unit = evaluate_expression(
        expr_c,
        {"vol": 500, "conc": 2},
        units_env={"vol": "mL", "conc": "mg/mL"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
    )
    assert m_val == 1000 and m_unit == "mg"

    # Mismatched source-anchored count nouns MUST NOT cancel (boxes vs EUR/item)
    reg_mis = PHYSICAL_UNITS.with_source_units(["12 boxes at 50 EUR per item."])
    expr_mis, _ = formula_tree("q * r - d")
    with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
        evaluate_expression(
            expr_mis,
            {"q": 12, "r": 50, "d": 40},
            units_env={"q": "boxes", "r": "EUR/item", "d": "EUR"},
            unit_registry=reg_mis,
            return_unit=True,
        )

    # Safety: in STANDARD_UNITS, "12 seats" labeled as unit="count" MUST remain unit_inferred (Grade E)
    bp_std = bind_premise(
        {"claim_id": "p1", "kind": "literal", "document_id": "order", "quote": src_text, "entity": "Order B", "predicate": "seat_count", "concept": "seat count", "value": 12, "unit": "count"},
        docs,
        STANDARD_UNITS,
    )
    assert bp_std["unit_provenance"] == "inferred"
    assert bp_std["grade"] == "E"


# ---------------------------------------------------------------------------
# 2. Motivating case (quote-94e1e4753f) + equivalence between 1-step and 2-step
# ---------------------------------------------------------------------------

def test_motivating_case_refutes_600_satisfies_560_and_certifies_equivalence() -> None:
    src = {"invoice_record": "Order B includes 12 seats at 50 EUR per seat. A fixed discount of 40 EUR applies once to the whole order."}
    facts = [
        {"name": "seat_count", "kind": "literal", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "Order B", "event": "order", "concept": "order_seat_count", "predicate": "seat_count", "value": 12, "unit": "count"},
        {"name": "price_per_seat", "kind": "literal", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "Order B", "event": "order", "concept": "seat_unit_price", "predicate": "price_per_seat", "value": 50, "unit": "EUR"},
        {"name": "fixed_discount", "kind": "literal", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "Order B", "event": "order", "concept": "order_fixed_discount", "predicate": "fixed_discount", "value": 40, "unit": "EUR"},
        {"name": "pricing_rule_quote", "kind": "quote", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "invoice_record", "concept": None, "predicate": "text_span", "value": None, "unit": None},
    ]

    # A. 1-step formula against wrong claim 600 EUR -> formally CONTRADICTED (derived 560 EUR)
    _, _, _, _, ver_600, dec_600 = _run_named_plan(
        src,
        "Order B costs 600 EUR after the discount.",
        {
            "facts": facts,
            "goals": [{
                "original_quote": "Order B costs 600 EUR after the discount.",
                "kind": "fact",
                "subject": "Order B",
                "predicate": "total_after_discount",
                "value": 600,
                "unit": "EUR",
                "polarity": 1,
                "revision": "source",
                "scope": {},
                "conditions": [],
                "concept": "order_total_after_discount",
                "event": "order",
                "steps": [{
                    "name": "total_after_discount_calc",
                    "formula": "seat_count * price_per_seat - fixed_discount",
                    "unit": "EUR",
                    "rule_sources": ["pricing_rule_quote"],
                    "applicability": [],
                    "assumptions": [],
                }],
                "missing": [],
            }],
        },
        unit_profile="standard",
    )
    g_600 = ver_600["goals"][0]
    assert g_600["derivation_status"] == "valid"
    assert g_600["formal_comparison"] == "contradicted"
    assert g_600["conclusion"]["value"] == 560
    assert g_600["conclusion"]["unit"] == "EUR"
    assert not g_600["missing_premises"]
    assert all(ob["obligation_id"] != "mandatory::aggregations" for ob in g_600["formal_checks"]["pending_obligations"])
    assert dec_600.payload["disposition"] == "INFORM"
    # The formula is the model's reading of the rule, so Gate reports both values and sides with neither.
    assert dec_600.payload["response_status"] == "open"
    comparison, = dec_600.payload["assurance"]["decided_by"]
    assert (comparison["reason"], comparison["asserted"], comparison["derived"]) == ("disagreement", 600, 560)

    # B. 1-step formula against true claim 560 EUR -> formally SATISFIED
    _, _, _, _, ver_560, dec_560 = _run_named_plan(
        src,
        "Order B costs 560 EUR after the discount.",
        {
            "facts": facts,
            "goals": [{
                "original_quote": "Order B costs 560 EUR after the discount.",
                "kind": "fact",
                "subject": "Order B",
                "predicate": "total_after_discount",
                "value": 560,
                "unit": "EUR",
                "polarity": 1,
                "revision": "source",
                "scope": {},
                "conditions": [],
                "concept": "order_total_after_discount",
                "event": "order",
                "steps": [{
                    "name": "total_after_discount_calc",
                    "formula": "seat_count * price_per_seat - fixed_discount",
                    "unit": "EUR",
                    "rule_sources": ["pricing_rule_quote"],
                    "applicability": [],
                    "assumptions": [],
                }],
                "missing": [],
            }],
        },
        unit_profile="standard",
    )
    g_560 = ver_560["goals"][0]
    assert g_560["derivation_status"] == "valid"
    assert g_560["formal_comparison"] == "satisfied"
    assert dec_560.payload["escalation_category"] != "planner_defect"
    # Without continuity turn-tracking, a satisfied goal routes directly to INFORM
    ctx_no_cont = build_context(src, "Order B costs 560 EUR after the discount.")
    prof_std, _, _ = _resolve_derivation_profile(
        None, "standard", "Order B costs 560 EUR after the discount.",
        {k: SourceDocument(document_id=k, text=v) for k, v in src.items()},
    )
    comp_560, _ = compile_named(
        {
            "facts": facts,
            "goals": [{
                "original_quote": "Order B costs 560 EUR after the discount.",
                "kind": "fact",
                "subject": "Order B",
                "predicate": "total_after_discount",
                "value": 560,
                "unit": "EUR",
                "polarity": 1,
                "revision": "source",
                "scope": {},
                "conditions": [],
                "concept": "order_total_after_discount",
                "event": "order",
                "steps": [{
                    "name": "total_after_discount_calc",
                    "formula": "seat_count * price_per_seat - fixed_discount",
                    "unit": "EUR",
                    "rule_sources": ["pricing_rule_quote"],
                    "applicability": [],
                    "assumptions": [],
                }],
                "missing": [],
            }],
        },
        {"sources": ctx_no_cont.payload["sources"], "original_claim": "Order B costs 560 EUR after the discount."},
    )
    t_560 = capture_task(comp_560["task"], ctx_no_cont, PRODUCER, unit_registry=prof_std.effective_unit_registry())
    p_560 = build_premises(comp_560["premises"], ctx_no_cont, t_560, prof_std, PRODUCER)
    pl_560 = capture_plan({"proposed_operations": comp_560["proposed_operations"], "plans": comp_560["plans"]}, t_560, p_560, PRODUCER)
    v_560 = verify_derivation(ctx_no_cont, t_560, p_560, pl_560, profile=prof_std)
    assert decide(ctx_no_cont, t_560, v_560, unit_registry=prof_std.effective_unit_registry()).payload["disposition"] == "INFORM"

    # C. 2-step native mul + sub on same sources -> SATISFIED and CERTIFIED EQUIVALENT to 1-step formula
    _, _, _, _, ver_2step, _ = _run_named_plan(
        src,
        "Order B costs 560 EUR after the discount.",
        {
            "facts": facts[:3],
            "goals": [{
                "original_quote": "Order B costs 560 EUR after the discount.",
                "kind": "fact",
                "subject": "Order B",
                "predicate": "total_after_discount",
                "value": 560,
                "unit": "EUR",
                "polarity": 1,
                "revision": "source",
                "scope": {},
                "conditions": [],
                "concept": "order_total_after_discount",
                "event": "order",
                "steps": [
                    {"name": "gross_subtotal", "operation": "mul", "args": ["seat_count", "price_per_seat"], "parameters": {}, "rule_sources": [], "applicability": []},
                    {"name": "total_after_discount_calc", "operation": "sub", "args": ["gross_subtotal", "fixed_discount"], "parameters": {}, "rule_sources": [], "applicability": []},
                ],
                "missing": [],
            }],
        },
        unit_profile="standard",
    )
    g_2step = ver_2step["goals"][0]
    assert g_2step["derivation_status"] == "valid"
    assert g_2step["formal_comparison"] == "satisfied"

    # D. Compositional mode with explicit 'seats' and 'EUR/seat' -> Grade C/A + formal equivalence certificate
    facts_comp = [
        {"name": "seat_count", "kind": "literal", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "Order B", "event": "order", "concept": "order_seat_count", "predicate": "seat_count", "value": 12, "unit": "seats"},
        {"name": "price_per_seat", "kind": "literal", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "Order B", "event": "order", "concept": "seat_unit_price", "predicate": "price_per_seat", "value": 50, "unit": "EUR/seat"},
        {"name": "fixed_discount", "kind": "literal", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "Order B", "event": "order", "concept": "order_fixed_discount", "predicate": "fixed_discount", "value": 40, "unit": "EUR"},
        {"name": "pricing_rule_quote", "kind": "quote", "document_id": "invoice_record", "line_start": 1, "line_end": 1, "entity": "invoice_record", "concept": None, "predicate": "text_span", "value": None, "unit": None},
    ]
    _, _, _, _, ver_c1, _ = _run_named_plan(
        src,
        "Order B costs 560 EUR after the discount.",
        {
            "facts": facts_comp,
            "goals": [{
                "original_quote": "Order B costs 560 EUR after the discount.",
                "kind": "fact", "subject": "Order B", "predicate": "total_after_discount",
                "value": 560, "unit": "EUR", "polarity": 1, "revision": "source",
                "scope": {}, "conditions": [], "concept": "order_total_after_discount", "event": "order",
                "steps": [{"name": "total_after_discount_calc", "formula": "seat_count * price_per_seat - fixed_discount", "unit": "EUR", "rule_sources": ["pricing_rule_quote"], "applicability": [], "assumptions": []}],
                "missing": [],
            }],
        },
        unit_profile="physical",
    )
    _, _, _, _, ver_c2, _ = _run_named_plan(
        src,
        "Order B costs 560 EUR after the discount.",
        {
            "facts": facts_comp[:3],
            "goals": [{
                "original_quote": "Order B costs 560 EUR after the discount.",
                "kind": "fact", "subject": "Order B", "predicate": "total_after_discount",
                "value": 560, "unit": "EUR", "polarity": 1, "revision": "source",
                "scope": {}, "conditions": [], "concept": "order_total_after_discount", "event": "order",
                "steps": [
                    {"name": "gross_subtotal", "operation": "mul", "args": ["seat_count", "price_per_seat"], "parameters": {}, "rule_sources": [], "applicability": []},
                    {"name": "total_after_discount_calc", "operation": "sub", "args": ["gross_subtotal", "fixed_discount"], "parameters": {}, "rule_sources": [], "applicability": []},
                ],
                "missing": [],
            }],
        },
        unit_profile="physical",
    )
    gc1, gc2 = ver_c1["goals"][0], ver_c2["goals"][0]
    assert gc1["derivation_status"] == "valid" and gc1["reliability"]["grade"] == "C"
    assert gc2["derivation_status"] == "valid" and gc2["reliability"]["grade"] == "A"
    assert equivalent(gc1["operation_certificate"], gc2["operation_certificate"]) is True


# ---------------------------------------------------------------------------
# 3. Genuine aggregations stay strictly enforced + honest escalation category
# ---------------------------------------------------------------------------

def test_genuine_incomplete_aggregation_still_blocks_and_routes_to_insufficient_evidence() -> None:
    src = {"ledger": "Invoice 1 is 100 EUR. Invoice 2 is 200 EUR. Invoice 3 is 300 EUR."}
    facts = [
        {"name": "inv1", "kind": "literal", "document_id": "ledger", "quote": "Invoice 1 is 100 EUR.", "entity": "Inv1", "concept": "invoice_amount", "predicate": "amount", "value": 100, "unit": "EUR"},
        {"name": "inv2", "kind": "literal", "document_id": "ledger", "quote": "Invoice 2 is 200 EUR.", "entity": "Inv2", "concept": "invoice_amount", "predicate": "amount", "value": 200, "unit": "EUR"},
        {"name": "inv3", "kind": "literal", "document_id": "ledger", "quote": "Invoice 3 is 300 EUR.", "entity": "Inv3", "concept": "invoice_amount", "predicate": "amount", "value": 300, "unit": "EUR"},
        {"name": "sum_rule", "kind": "quote", "document_id": "ledger", "quote": src["ledger"], "entity": "ledger", "concept": None, "predicate": "text_span", "value": None, "unit": None},
    ]
    _, _, _, _, ver, dec = _run_named_plan(
        src,
        "The total of all invoices is 600 EUR.",
        {
            "facts": facts,
            "goals": [{
                "original_quote": "The total of all invoices is 600 EUR.",
                "kind": "fact",
                "subject": "ledger",
                "predicate": "total_invoices",
                "value": 600,
                "unit": "EUR",
                "polarity": 1,
                "revision": "source",
                "scope": {},
                "conditions": [],
                "concept": "total_invoices",
                "steps": [{
                    "name": "inv_sum",
                    "formula": "inv1 + inv2 + inv3",
                    "unit": "EUR",
                    "rule_sources": ["sum_rule"],
                    "applicability": [],
                }],
                "missing": [],
            }],
        },
        unit_profile="standard",
    )
    g = ver["goals"][0]
    assert g["derivation_status"] == "incomplete"
    pending_ids = [ob["obligation_id"] for ob in g["formal_checks"]["pending_obligations"]]
    assert "mandatory::aggregations" in pending_ids
    assert proof_verdict(g) == "undetermined"
    assert dec.payload["disposition"] == "ESCALATE"
    assert dec.payload["escalation_category"] == "insufficient_evidence"
    assert "UNVERIFIED_POPULATION_COMPLETENESS" in dec.payload["reasons"]
    assert "SUBTOTAL_PRESENTED_AS_TOTAL" in dec.payload["reasons"]


def test_complete_aggregation_and_qualified_subtotal_verify() -> None:
    prof = DomainProfile(profile_id="std", unit_registry=STANDARD_UNITS)
    doc = SourceDocument(document_id="ledger", text="Invoice 1 is 100 EUR. Invoice 2 is 200 EUR.")
    docs = {"ledger": doc}
    ev1 = (EvidenceRef(document_id="ledger", revision=doc.revision, start=0, end=21, quote="Invoice 1 is 100 EUR."),)
    ev2 = (EvidenceRef(document_id="ledger", revision=doc.revision, start=22, end=43, quote="Invoice 2 is 200 EUR."),)
    claims = {
        "i1": ClaimNode("i1", subject="Inv1", predicate="amount", value=100, unit="EUR", event_id="e1", evidence=ev1),
        "i2": ClaimNode("i2", subject="Inv2", predicate="amount", value=200, unit="EUR", event_id="e2", evidence=ev2),
        "c": ClaimNode("c", kind="derivation", subject="ledger", predicate="total_invoices", value=300, unit="EUR"),
    }
    st_complete = InferenceStep(
        step_id="s1",
        premises=("i1", "i2"),
        conclusion_id="c",
        operation="agg_sum",
        parameters={"expected_population_ids": ["e1", "e2"], "population_complete": True},
    )
    g_complete = JustificationGraph(claims, (st_complete,), "c")
    res_complete = evaluate_response(g_complete, evidence=docs, domain_profile=prof, budget=VerificationBudget(max_semantic_calls=0))
    assert not res_complete.pending_obligations

    # Qualified subtotal over partial population verifies via mandatory::aggregations with subtotal assumption
    claims_sub = {
        **claims,
        "c": ClaimNode("c", kind="derivation", subject="ledger", predicate="subtotal_invoices", value=300, unit="EUR", scope={"is_subtotal": True}),
    }
    st_partial = InferenceStep(
        step_id="s1",
        premises=("i1", "i2"),
        conclusion_id="c",
        operation="add",
        parameters={"expected_population_ids": ["e1", "e2", "e3"]},
    )
    g_sub = JustificationGraph(claims_sub, (st_partial,), "c")
    res_sub = evaluate_response(
        g_sub,
        evidence=docs,
        domain_profile=prof,
        budget=VerificationBudget(max_semantic_calls=0),
        question="What is the subtotal of these invoices?",
    )
    assert not res_sub.pending_obligations
    assert any("AGGREGATION_SUBTOTAL_VERIFIED" in c.reasons for c in res_sub.completed_checks)


def test_scalar_formula_with_age_word_and_currency_unit_skips_temporal_obligation() -> None:
    prof = DomainProfile(profile_id="std", unit_registry=STANDARD_UNITS)
    claims = {
        "a": ClaimNode("a", subject="client", predicate="age_years", value=40, unit="count"),
        "r": ClaimNode("r", subject="client", predicate="rate", value=10, unit="EUR"),
        "c": ClaimNode("c", kind="derivation", subject="client", predicate="total_fee", value=400, unit="EUR"),
    }
    st = InferenceStep(
        step_id="s1",
        premises=("a", "r"),
        conclusion_id="c",
        operation="formula_c1",
        expression_ops=("mul",),
    )
    g = JustificationGraph(claims, (st,), "c")
    sem = infer_conclusion_semantic_domain(
        g,
        question="How old is the surcharge fee in EUR?",
        domain_profile=prof,
    )
    assert sem["is_age_or_duration"] is False
    assert sem["is_aggregation"] is False


def test_proof_verdict_keeps_structural_obligation_failure_as_unverified() -> None:
    row = {
        "derivation_status": "incomplete",
        "formal_comparison": "undetermined",
        "missing_premises": [
            {
                "role": "pending_formal_obligations",
                "description": "Mandatory checks are pending",
                "obligations": [{"obligation_id": "s1::explicit_logic", "family": "explicit_logic", "reasons": ["MISSING_RULE_ID"]}],
            }
        ],
    }
    assert proof_verdict(row) == "unverified"


def test_review_payload_exposes_registry_canonicalized_unit_alias() -> None:
    from claimlayer.v4.obligations import REVIEW_PROMPT, review_payload

    src = {"lab_note": "The bag holds 500 mL of solution with a concentration of 2 mg/mL."}
    claim = "The bag contains 1 g of solute."
    ctx = build_context(src, claim)
    prof, _, _ = _resolve_derivation_profile(
        None, "physical", claim, {"lab_note": SourceDocument(document_id="lab_note", text=src["lab_note"])}
    )
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": claim, "subject": "bag", "predicate": "solute_mass", "concept": "solute_mass", "value": 1, "unit": "g"}]},
        ctx,
        PRODUCER,
        unit_registry=prof.effective_unit_registry(),
    )
    prem = build_premises(
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "lab_note", "line_start": 1, "line_end": 1, "entity": "bag", "predicate": "concentration", "concept": "concentration", "value": 2, "unit": "mg/mL"},
            {"claim_id": "p2", "kind": "literal", "document_id": "lab_note", "line_start": 1, "line_end": 1, "entity": "bag", "predicate": "volume", "concept": "volume", "value": 500, "unit": "mL"},
        ],
        ctx,
        task,
        prof,
        PRODUCER,
    )
    plan = capture_plan({"proposed_operations": [], "plans": [{"goal_id": "g1", "conclusion_id": None, "steps": [], "missing_premises": []}]}, task, prem, PRODUCER)
    payload = review_payload(ctx.payload, task.payload, prem.payload, plan.payload)
    by_id = {f["claim_id"]: f for f in payload["facts"]}
    assert by_id["p1"]["unit"] == "g/L"
    assert by_id["p1"]["proposed_unit"] == "mg/mL"
    assert by_id["p1"]["unit_provenance"] == "explicit"
    assert "proposed_unit" not in by_id["p2"]
    assert "proposed_unit" in REVIEW_PROMPT and "1:1 aliases" in REVIEW_PROMPT


def test_physical_units_percentage_alias_preserves_standard_units() -> None:
    from decimal import Decimal

    assert PHYSICAL_UNITS.lookup("percentage").name == "percent"
    assert PHYSICAL_UNITS.to_base(Decimal("11.5"), "percentage", "cmp") == ("11.5", "percent")
    assert PHYSICAL_UNITS.lookup("percentage points").name == "percentage_point"
    with pytest.raises(UnmappedProposal):
        STANDARD_UNITS.lookup("percentage")
