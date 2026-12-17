"""Tests for gate-layers-planner-45 architectural generalizations:

1. Registry-first quantity extraction (`fidelity.py`, `premise_grounding.py`).
2. Physical time/flow unification (`hours`/`minutes`/`seconds`, `mL/hr`/`mL/min`, `1/hr`/`1/min`) + `degK` while keeping `STANDARD_UNITS`/`SPANISH_UNITS` immutable.
3. Unified parametric affine & proportional `unit_conversion` (`scale`/`offset` with cited `rule_sources`, temperature presets incl. Kelvin, and electrolyte valence).
4. General `{eq, ne}` categorical/boolean guard equivalence in `lattice_equivalent`.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import pytest
from _layer_fixtures import PRODUCER

from claimlayer.semantic.models import EvidenceRef, SourceDocument, digest
from claimlayer.v4._formal_utils import _resolve_derivation_profile
from claimlayer.v4.context import build_context
from claimlayer.v4.continuity import bind_objective
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.equivalence import certify, equivalent, lattice_equivalent
from claimlayer.v4.fidelity import _extract_typed_v4_quantity_details
from claimlayer.v4.intermediate import ContractError, compile_named, formula_tree
from claimlayer.v4.justification import ClaimNode, InferenceStep, VerificationObligation
from claimlayer.v4.operations import DEFAULT_OPERATION_CATALOG
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.quantities import scale
from claimlayer.v4.reconstruction import evaluate_expression
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.verifiers import QuantityVerifier, VerifierContext
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, SPANISH_UNITS, STANDARD_UNITS, UnmappedProposal


def _ev(doc_id: str, quote: str) -> EvidenceRef:
    return EvidenceRef(document_id=doc_id, quote=quote, start=0, end=len(quote), revision="source")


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


# ---------------------------------------------------------------------------
# Point 1: Registry-first quantity extraction + legacy currency/word fallback
# ---------------------------------------------------------------------------


def test_registry_first_extraction_and_legacy_fallback() -> None:
    # `hours` under STANDARD_UNITS vs PHYSICAL_UNITS uses the active registry base without shadowing
    std_details, _ = _extract_typed_v4_quantity_details("Infusion ran for 2 hours.", STANDARD_UNITS)
    phys_details, _ = _extract_typed_v4_quantity_details("Infusion ran for 2 hours.", PHYSICAL_UNITS)
    assert any(d[0] == Decimal("2") and d[1] == "hours" for d in std_details)
    assert any(d[0] == Decimal("7200") and d[1] == "seconds" for d in phys_details)

    # Compositional & dosing units extract cleanly as Pass 1 without legacy sub-span conflicts
    phys2, _ = _extract_typed_v4_quantity_details(
        "BSA 1.85 m^2, drip 2 mL/kg/hr, steroid 45 mg/day, ANC 5 x 10^5/uL.", PHYSICAL_UNITS
    )
    extracted = {(d[3], d[0]) for d in phys2}
    assert ("m^2", Decimal("1.85")) in extracted
    assert any(u == "mL/kg/hours" for u, _ in extracted)
    assert ("mg/day", Decimal("45")) in extracted
    assert any(u == "10^5/uL" and base == "1/L" and mag == Decimal("500000000000") for mag, base, _, u, _ in phys2)

    # Prefix currency, monthly suffix, bps, and compound heights/durations remain intact
    fin_details, _ = _extract_typed_v4_quantity_details(
        "Fee is $500, rent €1,200 per month, spread 50 bps, interest 5% per annum.", STANDARD_UNITS
    )
    fin_units = {d[3]: d[0] for d in fin_details}
    assert fin_units["USD"] == Decimal("500")
    assert fin_units["EUR_per_month"] == Decimal("14400")
    assert fin_units["basis_point"] == Decimal("0.5")
    assert fin_units["percent_per_annum"] == Decimal("5")

    cmp_details, _ = _extract_typed_v4_quantity_details("Height 5 ft 3 in, term 3 years 6 months.", PHYSICAL_UNITS)
    assert any(d[3] == "__compound__" and d[1] == "m" for d in cmp_details)
    assert any(d[3] == "__compound__" and d[1] == "months" and d[0] == Decimal("42") for d in cmp_details)


def test_second_period_rate_grounding() -> None:
    res = verify_premise_grounding(
        raw_premise={
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "note",
            "quote": "10 mL per second",
            "entity": "patient",
            "predicate": "flush_rate",
            "concept": "flush rate",
            "value": 10,
            "unit": "mL/s",
        },
        documents={
            "note": SourceDocument(
                document_id="note",
                text="Continuous output measured at 10 mL per second during flush.",
            )
        },
        unit_registry=PHYSICAL_UNITS,
    )
    assert res.grounded is True


# ---------------------------------------------------------------------------
# Point 2: Physical time & flow unification + degK while STANDARD_UNITS immutable
# ---------------------------------------------------------------------------


def test_physical_time_flow_kelvin_unification_and_standard_immutability() -> None:
    # STANDARD_UNITS and SPANISH_UNITS remain untouched
    assert STANDARD_UNITS.lookup("hours").dimension == "duration_hours"
    assert SPANISH_UNITS.lookup("horas").dimension == "duration_hours"
    assert STANDARD_UNITS.describe() == [
        {k: v for k, v in u.items()}
        for u in STANDARD_UNITS.describe()
    ]
    with pytest.raises(UnmappedProposal):
        STANDARD_UNITS.lookup("degK")

    # PHYSICAL_UNITS unifies hours/minutes/seconds, flow rates, and frequencies
    assert PHYSICAL_UNITS.lookup("hours").dimension == "duration_seconds"
    assert scale("hours", "minutes", PHYSICAL_UNITS) == Fraction(60)
    assert scale("hours", "seconds", PHYSICAL_UNITS) == Fraction(3600)
    assert scale("mL/min", "mL/hr", PHYSICAL_UNITS) == Fraction(60)
    assert scale("mL/hr", "mL/min", PHYSICAL_UNITS) == Fraction(1, 60)
    assert scale("1/min", "1/hr", PHYSICAL_UNITS) == Fraction(60)
    assert scale("1/hr", "1/min", PHYSICAL_UNITS) == Fraction(1, 60)

    # Exact rational expression evaluation (mL/kg/hr) * kg -> mL/hr and conversion to mL/min
    expr_rate, _ = formula_tree("dose * wt")
    val_hr, unit_hr = evaluate_expression(
        expr_rate, {"dose": 3, "wt": 20}, units_env={"dose": "mL/kg/hr", "wt": "kg"}, unit_registry=PHYSICAL_UNITS, return_unit=True
    )
    assert val_hr == 60 and unit_hr == "mL/hr"

    prof = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    node_hr = ClaimNode(claim_id="p1", kind="extraction", predicate="flow", subject="patient", value=60, unit="mL/hr", evidence=[_ev("n", "60 mL/hr")])
    conv = DEFAULT_OPERATION_CATALOG.execute("unit_conversion", [node_hr], {"target_unit": "mL/min"}, prof)
    assert conv.ok and conv.value == 1 and conv.unit == "mL/min"

    # Kelvin present as degK without bare 'K' collision
    assert PHYSICAL_UNITS.lookup("degK").dimension == "temperature_k"
    assert PHYSICAL_UNITS.resolve_optional("kelvin").name == "degK"
    assert PHYSICAL_UNITS.resolve_optional("K") is None


# ---------------------------------------------------------------------------
# Point 3: Unified parametric affine & proportional unit_conversion
# ---------------------------------------------------------------------------


def test_unified_affine_temperature_valence_and_parametric_conversions() -> None:
    prof = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    qv = QuantityVerifier()

    def _run_qv(p_val, p_u, params, c_val, c_u, *, exact_ratio=None, rule_sources=()):
        p_node = ClaimNode(claim_id="p1", kind="extraction", predicate="x", subject="patient", value=p_val, unit=p_u, evidence=[_ev("note", f"{p_val} {p_u}")])
        c_meta = {"exact_ratio": exact_ratio} if exact_ratio else {}
        c_node = ClaimNode(claim_id="c1", kind="derivation", predicate="x", subject="patient", value=c_val, unit=c_u, metadata=c_meta)
        obl = VerificationObligation(obligation_id="o1", family="quantities", description="verify conversion")
        step = InferenceStep(step_id="s1", premises=("p1",), conclusion_id="c1", operation="unit_conversion", parameters=params, rule_sources=tuple(rule_sources))
        return qv.verify(obl, VerifierContext(step=step, conclusion=c_node, premises=(p_node,), domain_profile=prof, documents={}, layer="execution"))

    # Temperature presets including Kelvin
    k_node = ClaimNode(claim_id="p1", kind="extraction", predicate="t", subject="patient", value=300.15, unit="degK", evidence=[_ev("n", "300.15 degK")])
    r_kc = DEFAULT_OPERATION_CATALOG.execute("unit_conversion", [k_node], {"target_unit": "degC"}, prof)
    assert r_kc.ok and r_kc.value == 27 and r_kc.unit == "degC"
    assert _run_qv(300.15, "degK", {"target_unit": "degC"}, 27, "degC").status == "verified"
    assert _run_qv(32, "degF", {"target_unit": "degK"}, 273.15, "degK").status == "verified"
    assert _run_qv(273.15, "degK", {"target_unit": "degF"}, 32, "degF").status == "verified"

    # Electrolyte valence stays identical
    na_node = ClaimNode(claim_id="p1", kind="extraction", predicate="na", subject="patient", value=141, unit="mEq/L", evidence=[_ev("n", "141 mEq/L")])
    r_v1 = DEFAULT_OPERATION_CATALOG.execute("unit_conversion", [na_node], {"target_unit": "mmol/L", "valence": 1}, prof)
    assert r_v1.ok and r_v1.value == 141
    assert _run_qv(4, "mEq/L", {"target_unit": "mmol/L", "valence": 2}, 2, "mmol/L").status == "verified"

    # Parametric proportional conversion (creatinine 176.8 umol/L -> 2 mg/dL via scale='1/88.4')
    cr_node = ClaimNode(claim_id="p1", kind="extraction", predicate="cr", subject="patient", value=176.8, unit="umol/L", evidence=[_ev("n", "176.8 umol/L")])
    r_cr = DEFAULT_OPERATION_CATALOG.execute("unit_conversion", [cr_node], {"target_unit": "mg/dL", "scale": "1/88.4"}, prof)
    assert r_cr.ok and r_cr.value == 2 and r_cr.unit == "mg/dL"
    assert _run_qv(176.8, "umol/L", {"target_unit": "mg/dL", "scale": "1/88.4"}, 2, "mg/dL", rule_sources=["r1"]).status == "verified"
    # Missing rule_sources deterministically refuted
    r_uncited = _run_qv(176.8, "umol/L", {"target_unit": "mg/dL", "scale": "1/88.4"}, 2, "mg/dL", rule_sources=[])
    assert r_uncited.status == "refuted" and "MISSING_CONVERSION_RULE_SOURCE" in r_uncited.reasons

    # Reject scale=0 and bool scale/offset
    assert DEFAULT_OPERATION_CATALOG.execute("unit_conversion", [cr_node], {"target_unit": "mg/dL", "scale": 0}, prof).error_code == "INVALID_PARAMETRIC_CONVERSION"
    assert DEFAULT_OPERATION_CATALOG.execute("unit_conversion", [cr_node], {"target_unit": "mg/dL", "scale": True}, prof).error_code == "INVALID_PARAMETRIC_CONVERSION"
    assert _run_qv(176.8, "umol/L", {"target_unit": "mg/dL", "scale": 0}, 0, "mg/dL", rule_sources=["r1"]).status == "refuted"

    # Intermediate rejects parametric unit_conversion without rule_sources
    sources = {"note": "Serum creatinine 176.8 umol/L.", "rule": "Convert creatinine umol/L to mg/dL by dividing by 88.4."}
    ctx_uc = build_context(sources, "Compute answer.")
    with pytest.raises(ContractError):
        compile_named(
            {
                "facts": [{"name": "cr", "kind": "literal", "document_id": "note", "quote": "176.8 umol/L", "entity": "patient", "concept": "creatinine", "value": 176.8, "unit": "umol/L"}],
                "goals": [{"subject": "patient", "predicate": "cr_mg", "concept": "creatinine", "value": 2, "unit": "mg/dL", "original_quote": "Compute answer.", "steps": [{"name": "s", "operation": "unit_conversion", "args": ["cr"], "parameters": {"target_unit": "mg/dL", "scale": "1/88.4"}, "rule_sources": [], "applicability": []}]}],
            },
            {"sources": ctx_uc.payload["sources"], "original_claim": "Compute answer."},
        )

    # Exact symbolic equivalence: cited parametric unit_conversion == explicit cited formula
    base_facts = [
        {"name": "cr", "kind": "literal", "document_id": "note", "quote": "176.8 umol/L", "entity": "patient", "event": "", "concept": "creatinine", "value": 176.8, "unit": "umol/L"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
    ]
    vp_uc = _verify_goal(
        sources,
        {
            "facts": base_facts,
            "goals": [{"concept": "creatinine", "original_quote": "Compute answer.", "steps": [{"name": "c", "operation": "unit_conversion", "args": ["cr"], "parameters": {"target_unit": "mg/dL", "scale": "1/88.4"}, "rule_sources": ["r1"], "applicability": []}]}],
        },
        value=2,
        unit="mg/dL",
    )
    vp_fx = _verify_goal(
        sources,
        {
            "facts": base_facts,
            "goals": [{"concept": "creatinine", "original_quote": "Compute answer.", "steps": [{"name": "c", "formula": "(cr / qty(88.4, 'umol/L')) * qty(1, 'mg/dL')", "unit": "mg/dL", "rule_sources": ["r1"], "applicability": []}]}],
        },
        value=2,
        unit="mg/dL",
    )
    assert vp_uc["goals"][0]["derivation_status"] == "valid"
    assert vp_fx["goals"][0]["derivation_status"] == "valid"
    assert equivalent(vp_uc["goals"][0]["operation_certificate"], vp_fx["goals"][0]["operation_certificate"])


# ---------------------------------------------------------------------------
# Point 4: General {eq, ne} categorical & boolean guard equivalence
# ---------------------------------------------------------------------------


def test_eq_ne_categorical_and_boolean_guard_equivalence_and_rejections() -> None:
    sources = {
        "note": "A 73-year-old Caucasian male with creatinine 1.4 mg/dL. Elevated risk surgery: no.",
        "rule": "coeff_r = 1.212 if Black else 1.0; coeff_g = 0.742 if female else 1.0; flag_pts = 1 if yes else 0.",
    }

    def _cert_mdrd(use_guards: bool, *, race_val: str = "Caucasian", gender_val: str = "male"):
        note_text = f"A 73-year-old {race_val} {gender_val} with creatinine 1.4 mg/dL."
        src = {"note": note_text, "rule": sources["rule"]}
        facts = [
            {"name": "cr", "kind": "literal", "document_id": "note", "quote": "creatinine 1.4 mg/dL", "entity": "patient", "event": "", "concept": "creatinine", "value": 1.4, "unit": "mg/dL"},
            {"name": "race", "kind": "literal", "document_id": "note", "quote": race_val, "entity": "patient", "event": "", "concept": "race", "value": race_val, "unit": None},
            {"name": "gender", "kind": "literal", "document_id": "note", "quote": gender_val, "entity": "patient", "event": "", "concept": "gender", "value": gender_val, "unit": None},
            {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
        ]
        if use_guards:
            steps = [
                {
                    "name": "gfr",
                    "formula": "175 * (cr / qty(1, 'mg/dL')) * qty(1, 'mL/min/1.73m2')",
                    "unit": "mL/min/1.73m2",
                    "rule_sources": ["r1"],
                    "applicability": [
                        {"fact": "race", "operator": "eq", "value": race_val, "unit": None},
                        {"fact": "gender", "operator": "eq", "value": gender_val, "unit": None},
                    ],
                }
            ]
        else:
            steps = [
                {"name": "rc", "formula": "choose(race == 'Black', 1.212, 1.0)", "unit": None, "rule_sources": ["r1"], "applicability": []},
                {"name": "gc", "formula": "choose(gender == 'female', 0.742, 1.0)", "unit": None, "rule_sources": ["r1"], "applicability": []},
                {"name": "gfr", "formula": "175 * (cr / qty(1, 'mg/dL')) * rc * gc * qty(1, 'mL/min/1.73m2')", "unit": "mL/min/1.73m2", "rule_sources": ["r1"], "applicability": []},
            ]
        expected_v = 175 * 1.4 * (1.212 if race_val == "Black" else 1.0) * (0.742 if gender_val == "female" else 1.0)
        vp = _verify_goal(src, {"facts": facts, "goals": [{"original_quote": "Compute answer.", "steps": steps}]}, value=expected_v, unit="mL/min/1.73m2")
        assert vp["goals"][0]["derivation_status"] == "valid"
        return vp["goals"][0]["operation_certificate"]

    cert_choose = _cert_mdrd(False)
    cert_guard = _cert_mdrd(True)
    assert not equivalent(cert_choose, cert_guard)
    assert lattice_equivalent(cert_choose, cert_guard)
    assert lattice_equivalent(cert_guard, cert_choose)

    # Boolean {flag == False} vs {choose(flag, 1, 0) false branch -> flag == False} and {flag != True}
    def _cert_bool(app: list[dict], *, val: bool = False, score: int = 0):
        facts = [
            {"name": "cr", "kind": "literal", "document_id": "note", "quote": "creatinine 1.4 mg/dL", "entity": "patient", "event": "", "concept": "creatinine", "value": 1.4, "unit": "mg/dL"},
            {"name": "flag", "kind": "interpreted", "document_id": "note", "quote": "Elevated risk surgery: no.", "entity": "patient", "event": "", "concept": "risk_flag", "value": val, "unit": None},
            {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
        ]
        expr = f"((cr / qty(1, 'mg/dL')) * 0 + {score}) * qty(1, 'points')"
        vp = _verify_goal(sources, {"facts": facts, "goals": [{"original_quote": "Compute answer.", "steps": [{"name": "pts", "formula": expr, "unit": "points", "rule_sources": ["r1"], "applicability": app}]}]}, value=score, unit="points")
        assert vp["goals"][0]["derivation_status"] == "valid"
        return vp["goals"][0]["operation_certificate"]

    cert_b_ne = _cert_bool([{"fact": "flag", "operator": "ne", "value": True, "unit": None}])
    cert_b_eq = _cert_bool([{"fact": "flag", "operator": "eq", "value": False, "unit": None}])
    assert lattice_equivalent(cert_b_ne, cert_b_eq)

    # Negative: different observed values (False vs True) or different formulas must NEVER match
    cert_b_true = _cert_bool([{"fact": "flag", "operator": "eq", "value": True, "unit": None}], val=True, score=1)
    assert not lattice_equivalent(cert_b_ne, cert_b_true)

    cert_asian = _cert_mdrd(True, race_val="Asian", gender_val="male")
    assert not lattice_equivalent(cert_choose, cert_asian)

    # Two distinct `ne` guards ({ne 'Black'} vs {ne 'Asian'}) do NOT entail equality
    def _cert_race_ne(excl: str):
        facts = [
            {"name": "cr", "kind": "literal", "document_id": "note", "quote": "creatinine 1.4 mg/dL", "entity": "patient", "event": "", "concept": "creatinine", "value": 1.4, "unit": "mg/dL"},
            {"name": "race", "kind": "literal", "document_id": "note", "quote": "Caucasian", "entity": "patient", "event": "", "concept": "race", "value": "Caucasian", "unit": None},
            {"name": "gender", "kind": "literal", "document_id": "note", "quote": "male", "entity": "patient", "event": "", "concept": "gender", "value": "male", "unit": None},
            {"name": "r1", "kind": "quote", "document_id": "rule", "quote": sources["rule"], "entity": "rule", "event": "", "concept": None, "value": None, "unit": None},
        ]
        note_src = {"note": "A 73-year-old Caucasian male with creatinine 1.4 mg/dL.", "rule": sources["rule"]}
        steps = [
            {
                "name": "gfr",
                "formula": "175 * (cr / qty(1, 'mg/dL')) * qty(1, 'mL/min/1.73m2')",
                "unit": "mL/min/1.73m2",
                "rule_sources": ["r1"],
                "applicability": [
                    {"fact": "race", "operator": "ne", "value": excl, "unit": None},
                    {"fact": "gender", "operator": "ne", "value": "female", "unit": None},
                ],
            }
        ]
        vp = _verify_goal(note_src, {"facts": facts, "goals": [{"original_quote": "Compute answer.", "steps": steps}]}, value=175 * 1.4, unit="mL/min/1.73m2")
        assert vp["goals"][0]["derivation_status"] == "valid"
        return vp["goals"][0]["operation_certificate"]

    assert not lattice_equivalent(_cert_race_ne("Black"), _cert_race_ne("Asian"))
