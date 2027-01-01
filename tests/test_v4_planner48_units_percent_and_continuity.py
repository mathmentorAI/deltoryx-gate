"""Tests for gate-layers-planner-48: prose 'per' units, uIU/mL, opaque interpreted typos, percent double-scaling guard, semantic_review order."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import pytest

from claimlayer.v4.continuity import progress
from claimlayer.v4.equivalence import equivalent
from claimlayer.v4.fidelity import _extract_typed_v4_quantity_details
from claimlayer.v4.intermediate import formula_tree
from claimlayer.v4.premise_builder import PremiseBindingError, bind_premise
from claimlayer.v4.premise_grounding import SourceDocument, verify_premise_grounding
from claimlayer.v4.quantities import product_scale
from claimlayer.v4.reconstruction import ProposedOperation, _make_executor
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, STANDARD_UNITS
from claimlayer.v4.verifiers import ClaimNode, DomainProfile


def _node(cid: str, value, unit: str | None) -> ClaimNode:
    return ClaimNode(
        claim_id=cid,
        kind="extraction",
        subject="patient",
        predicate=cid,
        value=value,
        unit=unit,
    )


def _physical_profile() -> DomainProfile:
    return DomainProfile(
        profile_id="test-physical",
        version="1.0",
        unit_registry=PHYSICAL_UNITS,
    )


def test_prose_per_units_and_standard_units_unchanged() -> None:
    # STANDARD_UNITS must remain untouched (no new physical/prose units leaked into it).
    assert STANDARD_UNITS.resolve_optional("mg/dL") is None
    assert STANDARD_UNITS.resolve_optional("uIU/mL") is None
    assert STANDARD_UNITS.resolve_optional("millimoles per liter") is None

    note = (
        "Cholesterol of 182 milligrams per deciliter, "
        "sodium of 140 millimoles per liter, "
        "vitamin B12 of 337 picograms per milliliter."
    )
    details, _ = _extract_typed_v4_quantity_details(note, PHYSICAL_UNITS)
    extracted = {(d[3], note[d[2][0]:d[2][1]]) for d in details}
    assert ("mg/dL", "182 milligrams per deciliter") in extracted
    assert ("mmol/L", "140 millimoles per liter") in extracted
    assert ("picograms/mL", "337 picograms per milliliter") in extracted
    assert PHYSICAL_UNITS.lookup("picograms/mL").dimension == "mass_conc_mg_dl"
    assert PHYSICAL_UNITS.lookup("picograms/mL").factor == "0.0000001"

    # Shorter prefix span ('182 milligrams') must be replaced by full '182 milligrams per deciliter'.
    assert not any(note[d[2][0]:d[2][1]] == "182 milligrams" for d in details)

    # Full grounding passes for batch3_581-style prose units.
    res = verify_premise_grounding(
        {
            "claim_id": "p1",
            "document_id": "note",
            "quote": "cholesterol of 182 milligrams per deciliter",
            "entity": "patient",
            "predicate": "total_cholesterol",
            "concept": "total cholesterol",
            "value": 182,
            "unit": "mg/dL",
        },
        {"note": SourceDocument(document_id="note", text=note)},
        unit_registry=PHYSICAL_UNITS,
    )
    assert res.grounded is True
    assert res.normalized_unit == "mg/dL"


def test_uiu_ml_miu_l_conversions_and_inferred_prose() -> None:
    assert PHYSICAL_UNITS.lookup("uIU/mL").name == "uIU/mL"
    assert PHYSICAL_UNITS.lookup("mIU/L").name == "uIU/mL"
    assert PHYSICAL_UNITS.lookup("mU/L").name == "uIU/mL"
    assert PHYSICAL_UNITS.lookup("uU/mL").name == "uIU/mL"
    assert PHYSICAL_UNITS.exact_factor("mIU/L") == Fraction(1, 1000)
    assert PHYSICAL_UNITS.exact_factor("U/L") == Fraction(1, 1)

    amt, base = PHYSICAL_UNITS.to_base(Decimal("4.8"), "mIU/L", "test")
    assert Decimal(amt) == Decimal("0.0048")
    assert base == "U/L"

    # Typo '4.8 mill international units/liter' is NOT added as an alias, so it binds as unit_inferred (Grade E).
    text = "Fasting insulin level of 4.8 mill international units/liter."
    bound = bind_premise(
        {
            "claim_id": "p1",
            "document_id": "note",
            "quote": text,
            "kind": "literal",
            "entity": "patient",
            "predicate": "insulin",
            "concept": "insulin",
            "value": 4.8,
            "unit": "mIU/L",
        },
        {"note": SourceDocument(document_id="note", text=text)},
        PHYSICAL_UNITS,
    )
    assert bound["unit"] == "uIU/mL"
    assert bound["unit_provenance"] == "inferred"
    assert bound["grade"] == "E"


def test_interpreted_allows_opaque_source_unit_typo_only() -> None:
    typo_text = "Serum sodium, potassium and chloride were 174mEql/L, 3.6mEq/L and 135mEq/L respectively."
    reg = PHYSICAL_UNITS.with_source_units([typo_text])
    docs_typo = {"note": SourceDocument(document_id="note", text=typo_text)}

    # Literal MUST still reject mismatch against opaque unit.
    gr_lit = verify_premise_grounding(
        {
            "claim_id": "p1",
            "document_id": "note",
            "quote": typo_text,
            "entity": "patient",
            "predicate": "sodium",
            "concept": "sodium",
            "value": 174,
            "unit": "mEq/L",
        },
        docs_typo,
        unit_registry=reg,
    )
    assert gr_lit.grounded is False
    assert gr_lit.defects[0].code == "UNIT_MISMATCH_WITH_EVIDENCE"
    assert gr_lit.defects[0].detail.get("opaque_source_unit") is True

    with pytest.raises(PremiseBindingError) as exc_lit:
        bind_premise(
            {
                "claim_id": "p1",
                "document_id": "note",
                "quote": typo_text,
                "kind": "literal",
                "entity": "patient",
                "predicate": "sodium",
                "concept": "sodium",
                "value": 174,
                "unit": "mEq/L",
            },
            docs_typo,
            reg,
        )
    assert exc_lit.value.findings[0]["code"] == "UNIT_MISMATCH_WITH_EVIDENCE"

    # Interpreted IS allowed for opaque source unit typos at Grade E (audited by semantic review).
    bound_interp = bind_premise(
        {
            "claim_id": "p1",
            "document_id": "note",
            "quote": typo_text,
            "kind": "interpreted",
            "entity": "patient",
            "predicate": "sodium",
            "concept": "sodium",
            "value": 174,
            "unit": "mEq/L",
        },
        docs_typo,
        reg,
    )
    assert bound_interp["kind"] == "interpreted"
    assert bound_interp["unit"] == "mEq/L"
    assert bound_interp["grade"] == "E"

    # Interpreted MUST STILL reject mismatch against a known registered unit (e.g. mg/dL vs mEq/L).
    known_text = "Serum sodium was 174 mg/dL."
    docs_known = {"note": SourceDocument(document_id="note", text=known_text)}
    with pytest.raises(PremiseBindingError) as exc_known:
        bind_premise(
            {
                "claim_id": "p1",
                "document_id": "note",
                "quote": known_text,
                "kind": "interpreted",
                "entity": "patient",
                "predicate": "sodium",
                "concept": "sodium",
                "value": 174,
                "unit": "mEq/L",
            },
            docs_known,
            PHYSICAL_UNITS.with_source_units([known_text]),
        )
    assert exc_known.value.findings[0]["code"] == "UNIT_MISMATCH_WITH_EVIDENCE"


def test_percent_double_scaling_guard() -> None:
    profile = _physical_profile()
    inputs = ("serum_cr", "urine_na", "serum_na", "urine_cr")
    prems = [
        _node("serum_cr", 4, "mg/dL"),
        _node("urine_na", 40, "mEq/L"),
        _node("serum_na", 138, "mEq/L"),
        _node("urine_cr", 43, "mg/dL"),
    ]

    # Bare '* 100' with output_unit='percent' is the percentage already. It is never scaled twice.
    expr_hundred, _ = formula_tree("((serum_cr * urine_na) / (serum_na * urine_cr)) * 100")
    op_hundred = ProposedOperation(
        name="fena_hundred",
        description="FENa times 100",
        inputs=inputs,
        expression=expr_hundred,
        output_type="number",
        output_unit="percent",
        grade="C",
    )
    out_hundred = _make_executor(op_hundred)(prems, {}, profile)
    assert out_hundred.ok is True and out_hundred.unit == "percent"
    assert out_hundred.details["exact_ratio"] == "8000/2967"

    # Omitting bare '* 100' scales once to 2.696326...%.
    expr_clean, _ = formula_tree("(serum_cr * urine_na) / (serum_na * urine_cr)")
    op_clean = ProposedOperation(
        name="fena_clean",
        description="FENa clean",
        inputs=inputs,
        expression=expr_clean,
        output_type="number",
        output_unit="percent",
        grade="C",
    )
    out_clean = _make_executor(op_clean)(prems, {}, profile)
    assert out_clean.ok is True
    assert out_clean.unit == "percent"
    assert out_clean.details["exact_ratio"] == "8000/2967"

    # Explicit '* qty(100, "percent")' also scales once to 2.696326...%.
    expr_qty, _ = formula_tree("((serum_cr * urine_na) / (serum_na * urine_cr)) * qty(100, 'percent')")
    op_qty = ProposedOperation(
        name="fena_qty",
        description="FENa qty",
        inputs=inputs,
        expression=expr_qty,
        output_type="number",
        output_unit="percent",
        grade="C",
    )
    out_qty = _make_executor(op_qty)(prems, {}, profile)
    assert out_qty.ok is True
    assert out_qty.unit == "percent"
    assert out_qty.details["exact_ratio"] == "8000/2967"

    # Same-dimension division with bare '* 100' and dimensionless output_unit=None still passes normally.
    expr_same, _ = formula_tree("(a / b) * 100")
    op_same = ProposedOperation(
        name="ratio_same",
        description="Same dim pct",
        inputs=("a", "b"),
        expression=expr_same,
        output_type="number",
        output_unit=None,
        grade="C",
    )
    out_same = _make_executor(op_same)([_node("a", 1, "mg/dL"), _node("b", 4, "mg/dL")], {}, profile)
    assert out_same.ok is True
    assert out_same.details["exact_ratio"] == "25"

    # pao2 / fio2 scaling remains untouched.
    expr_pf, _ = formula_tree("pao2 / fio2")
    assert product_scale(expr_pf, {"pao2": "mmHg", "fio2": "percent"}, "mmHg", PHYSICAL_UNITS) == 100


def test_orchestration_sets_semantic_review_before_progress_discharges_abstention_gap() -> None:
    from pathlib import Path

    orch_src = Path(__file__).resolve().parents[1] / "src" / "claimlayer" / "v4" / "orchestration.py"
    text = orch_src.read_text()
    idx_set = text.index("trial['semantic_review']='no_objection'")
    idx_prog = text.index("trial['objective_progress']=progress(continuity,trial,proposal")
    assert idx_set < idx_prog

    state = {
        "key": "k1",
        "response_kind": "question",
        "turn": 3,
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
    vp = {
        "derivation_status": "valid",
        "semantic_review": "no_objection",
        "unmet_inputs": [],
        "goals": [
            {
                "goal_id": "g1",
                "target": {"goal_id": "g1"},
                "derivation_status": "valid",
                "formal_comparison": "not_evaluated",
                "conclusion": {"value": 2.6963, "unit": "percent"},
                "proof": {"operand_leaves": [], "applicability_leaves": [], "rule_leaves": []},
            }
        ],
        "evidence_checks": [],
    }
    res = progress(state, vp, {"answer_goals": ["g1"], "links": [], "alignments": []}, PHYSICAL_UNITS)
    assert res["status"] == "fulfilled"
    assert res["checks"][0]["status"] == "rechecked"
    assert res["checks"][0]["discharged_by"] == "independent_question_derivation"
