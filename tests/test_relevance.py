"""Gate asks a person only about what can change the answer, and a calculation decides what can."""
import pytest

from claimlayer.v4.planner import verify_claim
from test_scale import Scripted

NOTE = ("Visit of unit 7.\nPressure on arrival 611 kPa.\nPressure had been 434 kPa the week before.\nPressure is 120 kPa today.\n"
        "Flow on arrival 50 L/min.\nFlow had been 30 L/min.\nThe seal looks worn.\nThe alarm was heard by a guard.")
RULES = "Score: 2 points if pressure is above 177 kPa. 1 point if the seal is worn.\nAlert if pressure plus ten times flow is below 800."


def literal(name, value, line, unit):
    return dict(name=name, kind="literal", document_id="record", entity="unit 7", concept=name, value=value, unit=unit,
                line_start=line, line_end=line)


PRESSURE, FLOW = literal("pressure", 611, 2, "kPa"), literal("flow", 50, 5, "L/min")
WORN = dict(name="worn", kind="interpreted", document_id="record", entity="unit 7", concept="worn seal", value=True, unit=None,
            boolean_basis="inferred", quote="The seal looks worn.", basis_note="Worn is what the rule asks for.")
ALARM = dict(name="alarm", kind="interpreted", document_id="record", entity="unit 7", concept="alarm", value=True, unit=None,
             boolean_basis="inferred", quote="The alarm was heard by a guard.", basis_note="It rang.")
SCORE = "choose(pressure > qty(177, 'kPa'), 2, 0)"


def other(value, unit, quote):
    return dict(status="other_value", value=value, unit=unit, document_id="record", quote=quote, reason="Another reading.")


def run(facts, formula, answer, account=None, doubts=()):
    rule = dict(name="rule", kind="quote", document_id="rules", line_start=1, line_end=2)
    claim = f"The score is {answer}."
    proposal = dict(subjects=["unit 7"], assumptions=[], ambiguities=list(doubts), reinterpretation=False, facts=[*facts, rule], goals=[dict(
        original_quote=claim, kind="fact", subject="unit 7", predicate="score", concept="score", value=answer, unit=None, missing=[],
        steps=[dict(name="result", formula=formula, unit=None, rule_sources=["rule"])])])
    model = Scripted(proposal, account)
    decision = verify_claim({"record": NOTE, "rules": RULES}, claim, model=model, max_retries=0,
                            objective=dict(question="What is the score?", value_type="number"), response_kind="answer").decision.payload
    run.review = model.reviews[0]
    return decision["assurance"], decision["human_summary"]


def asked(assurance):
    return [i["reason"] for i in assurance["pending"]]


def ids(facts):
    """Gate numbers the facts in the order of their names."""
    return {name: f"p{n}" for n, name in enumerate(sorted([f["name"] for f in facts] + ["rule"]), 1)}


def test_another_value_on_the_same_side_of_the_limit_is_not_asked():
    p = ids([PRESSURE])["pressure"]
    assurance, summary = run([PRESSURE], SCORE, 2, {p: other(434, "kPa", "Pressure had been 434 kPa the week before.")})
    assert asked(assurance) == [] and "same_answer" in {i["reason"] for i in assurance["items"]}
    assert "la respuesta no cambia: pressure («Pressure had been 434 kPa the week before.»)" in summary


def test_another_value_on_the_other_side_of_the_limit_is_asked():
    assurance, _ = run([PRESSURE], SCORE, 2, {ids([PRESSURE])["pressure"]: other(120, "kPa", "Pressure is 120 kPa today.")})
    assert asked(assurance) == ["other_value"]


@pytest.mark.parametrize("value, unit, quote", [
    (434, "kPa", "Pressure is 120 kPa today."),  # The number is not in the passage, so the model cannot wave it through.
    (434, "L/min", "Pressure had been 434 kPa the week before."),
    (None, None, "Pressure had been 434 kPa the week before."),
    (True, None, "Pressure had been 434 kPa the week before."),
])
def test_gate_asks_if_it_cannot_repeat_the_calculation(value, unit, quote):
    assurance, _ = run([PRESSURE], SCORE, 2, {ids([PRESSURE])["pressure"]: other(value, unit, quote)})
    assert asked(assurance) == ["other_value"]


def test_a_passage_with_the_same_value_is_not_another_value():
    assurance, _ = run([PRESSURE], SCORE, 2, {ids([PRESSURE])["pressure"]: other(611, "kPa", "Pressure on arrival 611 kPa.")})
    assert assurance["level"] in ("demonstrated", "cited") and "same_answer" not in {i["reason"] for i in assurance["items"]}


def test_two_harmless_doubts_that_change_the_answer_together_are_both_asked():
    facts, formula = [PRESSURE, FLOW], "choose(pressure / qty(1, 'kPa') + 10 * flow / qty(1, 'L/min') < 800, 1, 0)"
    low_pressure, low_flow = other(434, "kPa", "Pressure had been 434 kPa the week before."), other(30, "L/min", "Flow had been 30 L/min.")
    p = ids(facts)
    assert asked(run(facts, formula, 0, {p["pressure"]: low_pressure})[0]) == []
    assert asked(run(facts, formula, 0, {p["flow"]: low_flow})[0]) == []
    assert asked(run(facts, formula, 0, {p["pressure"]: low_pressure, p["flow"]: low_flow})[0]) == ["other_value", "other_value"]


def test_a_reading_that_counts_is_asked_and_one_that_cannot_count_is_not():
    assert asked(run([WORN], "choose(worn, 1, 0)", 1)[0]) == ["inferred"]
    # The pressure already gives the alert, whatever the alarm means.
    assurance, _ = run([PRESSURE, ALARM], "choose(pressure > qty(177, 'kPa') or alarm, 1, 0)", 1)
    assert asked(assurance) == []


def test_a_doubt_never_hides_a_disagreement():
    assurance, _ = run([PRESSURE], SCORE, 3, {ids([PRESSURE])["pressure"]: other(434, "kPa", "Pressure had been 434 kPa the week before.")})
    assert assurance["contradicted"] or "disagreement" in asked(assurance)


def test_the_review_sees_the_doubts_that_the_model_left_undecided():
    run([PRESSURE], SCORE, 2, doubts=["There is a second pressure of 120 kPa."])
    assert run.review["declared_doubts"] == ["There is a second pressure of 120 kPa."]
    run([PRESSURE], SCORE, 2)
    assert "declared_doubts" not in run.review
