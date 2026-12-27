"""Unit tests for Grade-E structured reason classification (structured fields only, no regex/word lists)."""
from claimlayer.v4.reconstruction import GRADE_E_REASON_CODES, classify_grade_e_reasons


def _step(cid, premises, *, op="formula_c1_1", details=None, applicability=()):
    return {
        "step_id": f"s_{cid}",
        "conclusion_id": cid,
        "operation": op,
        "premises": list(premises),
        "applicability": list(applicability),
        "details": details or {},
        "recomputed_value": 1,
        "recomputed_unit": None,
    }


def _prem(pid, *, kind="interpreted", grade="E", value=None, unit=None, concept="item",
          u_origin="none", checks=(), quote="Synthetic sentence.", doc="doc_1", diff_presence=None):
    rec = {
        "claim_id": pid,
        "kind": kind,
        "grade": grade,
        "value": value,
        "unit": unit,
        "concept": concept,
        "predicate": concept,
        "unit_provenance": u_origin,
        "checks_passed": list(checks),
        "evidence": {"document_id": doc, "quote": quote},
    }
    if diff_presence is not None:
        rec["diff_presence"] = diff_presence
    return rec


def test_literal_unit_shared_inferred_and_undetermined():
    records = {
        "p1": _prem("p1", kind="literal", grade="E", value=120, unit="mmHg", concept="pressure",
                    u_origin="shared", checks=("shared_unit_span_bound",), quote="Pressure 120/80 mmHg."),
        "p2": _prem("p2", kind="literal", grade="E", value=7.2, unit="pH", concept="acidity",
                    u_origin="inferred", checks=("unit_inferred",), quote="Measured acidity was 7.2."),
        "p3": _prem("p3", kind="literal", grade="E", value=9, unit=None, concept="other",
                    u_origin="none", quote="Other value."),
        "p4": _prem("p4", kind="literal", grade="A", value=10, unit="kg", concept="mass",
                    u_origin="explicit", quote="Mass is 10 kg."),
    }
    reasons = classify_grade_e_reasons(
        conclusion_id="c1",
        records=records,
        verified_steps=[_step("c1", ["p1", "p2", "p3", "p4"])],
    )
    by_id = {r["premise_id"]: r for r in reasons}
    assert set(by_id) == {"p1", "p2", "p3"}
    assert by_id["p1"]["code"] == "unit_shared"
    assert by_id["p1"]["review_priority"] == "low"
    assert by_id["p2"]["code"] == "unit_inferred"
    assert by_id["p2"]["review_priority"] == "medium"
    assert by_id["p3"]["code"] == "undetermined"
    assert by_id["p3"]["review_priority"] == "medium"


def test_interpreted_numeric_uses_only_structured_provenance_and_checks():
    records = {
        "p_inf": _prem("p_inf", value=7.2, unit="pH", u_origin="inferred", checks=("unit_inferred",)),
        "p_conv": _prem("p_conv", value=1.8, unit="m", u_origin="converted", checks=("unit_converted",)),
        "p_exp_val": _prem("p_exp_val", value=250, unit="ms", u_origin="explicit", checks=("unit_explicit", "value_correspondence")),
        "p_exp_noval": _prem("p_exp_noval", value=250, unit="ms", u_origin="explicit", checks=("unit_explicit",)),
        "p_num": _prem("p_num", value=42.5, unit=None, u_origin="none"),
    }
    reasons = classify_grade_e_reasons(
        conclusion_id="c1",
        records=records,
        verified_steps=[_step("c1", list(records))],
    )
    by_id = {r["premise_id"]: r for r in reasons}
    assert by_id["p_inf"]["code"] == "unit_inferred"
    assert by_id["p_inf"]["review_priority"] == "medium"
    assert by_id["p_conv"]["code"] == "unit_converted"
    assert by_id["p_conv"]["review_priority"] == "medium"
    assert by_id["p_exp_val"]["code"] == "unit_explicit_interpreted"
    assert by_id["p_exp_val"]["review_priority"] == "low"
    assert by_id["p_exp_noval"]["code"] == "unit_explicit_interpreted"
    assert by_id["p_exp_noval"]["review_priority"] == "medium"
    assert by_id["p_num"]["code"] == "interpreted_number"
    assert by_id["p_num"]["review_priority"] == "medium"


def test_all_interpreted_strings_including_sex_and_race_map_to_interpreted_category():
    records = {
        "p_sex": _prem("p_sex", value="female", concept="applicant sex", quote="34-year-old woman."),
        "p_race": _prem("p_race", value="non-black", concept="self-reported race", quote="Form lists non-black."),
        "p_tier": _prem("p_tier", value="moderate", concept="risk tier", quote="Assessed as moderate."),
    }
    reasons = classify_grade_e_reasons(
        conclusion_id="c1",
        records=records,
        verified_steps=[_step("c1", list(records))],
    )
    assert all(r["code"] == "interpreted_category" and r["review_priority"] == "high" for r in reasons)


def test_interpreted_boolean_and_undetermined_fallback():
    records = {
        "p_bool": _prem("p_bool", value=False, concept="prior incident"),
        "p_abs": _prem("p_abs", value=False, concept="optional flag", diff_presence="absent"),
        "p_none": _prem("p_none", value=None, concept="missing"),
    }
    reasons = classify_grade_e_reasons(
        conclusion_id="c1",
        records=records,
        verified_steps=[_step("c1", list(records))],
    )
    by_id = {r["premise_id"]: r for r in reasons}
    assert by_id["p_bool"]["code"] == "interpreted_boolean"
    assert by_id["p_bool"]["yes_no_basis"] == "undetermined"
    assert by_id["p_bool"]["review_priority"] == "high"
    assert by_id["p_abs"]["yes_no_basis"] == "not_mentioned"
    assert by_id["p_none"]["code"] == "undetermined"


def test_only_ancestors_included_and_step_level_triggers_recorded():
    records = {
        "p_used": _prem("p_used", value="moderate", concept="risk tier"),
        "p_unused": _prem("p_unused", value=True, concept="unused flag"),
    }
    reasons = classify_grade_e_reasons(
        conclusion_id="c1",
        records=records,
        verified_steps=[_step("c1", ["p_used"], details={"unit_interpreted": True})],
    )
    codes = {r["code"] for r in reasons}
    assert codes == {"interpreted_category", "compound_unit_interpreted"}
    assert all(r.get("premise_id") != "p_unused" for r in reasons)
    assert all(r["code"] in GRADE_E_REASON_CODES for r in reasons)
