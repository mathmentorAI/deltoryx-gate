"""Synthetic tests for reclassifying numeric interpreted premises that pass all literal checks."""
import pytest

from claimlayer.semantic.models import SourceDocument
from claimlayer.v4.premise_builder import PremiseBindingError, bind_premise
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


def _docs(text: str) -> dict[str, SourceDocument]:
    return {"doc_1": SourceDocument("doc_1", text)}


def _raw(kind: str, value, unit, quote: str, *, entity="sensor", predicate="reading", conditions=None):
    out = {
        "claim_id": "p1",
        "kind": kind,
        "document_id": "doc_1",
        "entity": entity,
        "predicate": predicate,
        "value": value,
        "unit": unit,
        "quote": quote,
    }
    if conditions is not None:
        out["conditions"] = conditions
    return out


@pytest.mark.parametrize(
    ("quote", "value", "unit"),
    [
        ("Sensor delay was 250 msec.", 250, "ms"),
        ("Sensor pressure reached 120 mm Hg.", 120, "mmHg"),
        ("Sensor temperature measured 37.5 °C.", 37.5, "degC"),
        ("Sensor temperature measured 37.5 ℃.", 37.5, "degC"),
        ("Sensor temperature measured 99.5 °F.", 99.5, "degF"),
        ("Sensor load index was 22.4 kg/m^2.", 22.4, "kg/m2"),
        ("Sensor assay returned 12 µIU/mL.", 12, "uIU/mL"),
        ("Sensor concentration was 4.2 g/dl.", 4.2, "g/dL"),
        ("Sensor concentration was 95 mg/dl.", 95, "mg/dL"),
        ("Sensor ion level was 140 meq/L.", 140, "mEq/L"),
        ("Sensor reagent was 88 μmol/l.", 88, "umol/L"),
        ("Sensor efficiency was 92 %.", 92, "percent"),
        ("Sensor mass was 70 kilograms.", 70, "kg"),
        ("Sensor rate was 72 /min.", 72, "1/min"),
        ("Sensor rate was 72 bpm.", 72, "1/min"),
        ("Sensor rate was 72 beats per minute.", 72, "1/min"),
        ("Sensor particle density was 8500 /mm3.", 8500, "1/uL"),
        ("Sensor particle density was 8.5 K/µL.", 8.5, "10^3/uL"),
    ],
)
def test_literal_and_interpreted_yield_same_grade_for_explicit_registered_spellings(quote, value, unit):
    docs = _docs(quote)
    lit = bind_premise(_raw("literal", value, unit, quote), docs, PHYSICAL_UNITS)
    interp = bind_premise(_raw("interpreted", value, unit, quote), docs, PHYSICAL_UNITS)
    assert lit["grade"] == "A"
    assert interp["grade"] == "A"
    assert interp["unit_provenance"] == "explicit"
    assert interp["model_declared_kind"] == "interpreted"
    assert interp["reclassified_by_gate"] == "interpreted_to_literal"
    assert "reclassified_interpreted_as_literal" in interp["checks_passed"]


def test_unparseable_power_notation_stays_grade_e():
    quote = "Sensor count was 8.5 × 103/μl."
    res = bind_premise(_raw("interpreted", 8.5, "10^3/uL", quote), _docs(quote), PHYSICAL_UNITS)
    assert res["grade"] == "E"
    assert "reclassified_by_gate" not in res


def test_negative_cases_stay_grade_e_or_rejected():
    # 1. Partial numbers: 5 in "1.5" and 200 in "1,200"
    q_dec = "Sensor ratio was 1.5 ms."
    r_dec = bind_premise(_raw("interpreted", 5, "ms", q_dec), _docs(q_dec), PHYSICAL_UNITS)
    assert r_dec["grade"] == "E"

    q_thou = "Sensor mass was 1,200 kg."
    r_thou = bind_premise(_raw("interpreted", 200, "kg", q_thou), _docs(q_thou), PHYSICAL_UNITS)
    assert r_thou["grade"] == "E"

    # 2. Unit mismatch: 70 lb presented as 70 kg must be rejected (cannot bypass explicit unit)
    q_lb = "Sensor mass was 70 lb."
    with pytest.raises(PremiseBindingError):
        bind_premise(_raw("interpreted", 70, "kg", q_lb), _docs(q_lb), PHYSICAL_UNITS)

    # 3. Model-performed unit conversion stays Grade E (not unit_explicit)
    q_conv = "Sensor length was 180 cm."
    r_conv = bind_premise(_raw("interpreted", 1.8, "m", q_conv), _docs(q_conv), PHYSICAL_UNITS)
    assert r_conv["grade"] == "E"

    # 4. Inferred unit (no unit in quote) stays Grade E
    q_inf = "Sensor acidity was 7.4."
    r_inf = bind_premise(_raw("interpreted", 7.4, "pH", q_inf), _docs(q_inf), PHYSICAL_UNITS)
    assert r_inf["grade"] == "E"

    # 5. Quote with multiple competing entities/numbers (mismatched entity) stays Grade E
    q_multi = "Reactor Alpha mass was 70 kg and Reactor Beta mass was 85 kg."
    r_multi = bind_premise(
        {**_raw("interpreted", 70, "kg", q_multi, entity="Reactor Beta", predicate="mass"),
         "subjects": ["Reactor Alpha", "Reactor Beta"]},
        _docs(q_multi),
        PHYSICAL_UNITS,
    )
    assert r_multi["grade"] == "E"

    # 6. Dropped negation in quote stays Grade E (never promoted to A)
    doc_neg = "Sensor mass is not 70 kg."
    r_neg = bind_premise(_raw("interpreted", 70, "kg", "70 kg."), _docs(doc_neg), PHYSICAL_UNITS)
    assert r_neg["grade"] == "E"

    # 7. Omitted condition in quote stays Grade E (never promoted to A)
    doc_cond = "Sensor mass is 70 kg unless calibrated."
    r_cond = bind_premise(_raw("interpreted", 70, "kg", "Sensor mass is 70 kg"), _docs(doc_cond), PHYSICAL_UNITS)
    assert r_cond["grade"] == "E"

    # 8. Booleans, sex, race always stay Grade E
    q_bool = "Sensor alarm active."
    assert bind_premise(_raw("interpreted", True, None, q_bool), _docs(q_bool), PHYSICAL_UNITS)["grade"] == "E"
    q_sex = "Applicant is a 40-year-old woman."
    assert bind_premise(_raw("interpreted", "female", None, q_sex, entity="applicant", predicate="sex"), _docs(q_sex), PHYSICAL_UNITS)["grade"] == "E"
    q_race = "Applicant is non-black."
    assert bind_premise(_raw("interpreted", "non-black", None, q_race, entity="applicant", predicate="race"), _docs(q_race), PHYSICAL_UNITS)["grade"] == "E"
