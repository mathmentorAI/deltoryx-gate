"""The unit of a number and the scale of a bare answer: read by the model, quoted, and told to the reader."""
from fractions import Fraction

import pytest

from claimlayer.v4.assurance import reading_item
from claimlayer.v4.precision import followed_by_word, unit_named
from claimlayer.v4.premise_builder import bind_premise
from claimlayer.v4.verification_core import _combine, _removes, _terms
from claimlayer.v4.vocabulary import PHYSICAL_UNITS
from test_boolean_basis import _doc
from test_scale import YEARS, check

TEXT = "Costs (US dollars in millions)\nrent | 12 | 11\nWeight (kg)\nstaff | 70 | 71\nreserve S$m | 5"


def bind(**extra):
    return bind_premise({**dict(claim_id="p1", kind="literal", document_id="d", quote="rent | 12 | 11", entity="company", concept="rent",
                                predicate="rent", value=12, unit="USD", subjects=["company"]), **extra}, _doc("d", TEXT), PHYSICAL_UNITS)


def test_a_unit_in_the_heading_is_a_cited_reading():
    item = reading_item("p1", bind(unit_quote="US dollars in millions"))
    assert (item["level"], item["reason"], item["unit_quote"]) == ("cited", "unit_read_by_model", "US dollars in millions")


@pytest.mark.parametrize("quote", ["in millions", "Weight (kg)", "S$m"])
def test_words_that_do_not_name_the_unit_still_wait_for_a_person(quote):
    item = reading_item("p1", bind(unit_quote=quote))
    assert (item["level"], item["reason"], item["unit_quote"]) == ("inferred", "unit_inferred", quote)


def test_a_unit_quote_must_be_in_the_document():
    with pytest.raises(ValueError, match="UNIT_QUOTE_NOT_FOUND"):
        bind(unit_quote="Euros in millions")


def test_the_registry_decides_what_names_a_unit():
    named = lambda q, u: unit_named(q, u, PHYSICAL_UNITS)
    assert named("€m", "EUR") and named("$'000", "USD") and named("glucose (mg/dL)", "mg/dL") and named("in %", "percent")
    assert not named("€m", "USD") and not named("S$ million", "USD") and not named("in thousands", "USD")


def test_a_bare_answer_takes_the_scale_and_unit_of_the_source_as_a_supposition():
    goal = dict(value=-0.2, unit="USD", scale_factor=1000000, scale_quote="in millions")
    decision, checked, _, _ = check("The change is -0.2.", goal, YEARS, "y19 - y18")
    target = checked["goals"][0]["target"]
    assert checked["goals"][0]["formal_comparison"] == "satisfied" and target["value"] == -200000 and target["unit_supposed"]
    told = [i for i in decision["assurance"]["pending"] if i["reason"] == "scale_undeclared"]
    assert len(told) == 1 and told[0]["left_out"]["quote"] == "in millions" and decision["assurance"]["level"] == "inferred"


@pytest.mark.parametrize("claim", ["The change is -0.2 thousand.", "El cambio es -0.2 miles.", "The change is -0.2k."])
def test_an_answer_with_words_after_the_number_cannot_take_another_scale(claim):
    goal = dict(value=-0.2, unit="USD", scale_factor=1000000, scale_quote="in millions")
    decision, _, _, result = check(claim, goal, YEARS, "y19 - y18")
    assert decision["disposition"] == "ESCALATE" and "SCALE_" in str(result["trace"])


def test_an_answer_without_its_unit_is_told_to_the_reader():
    plain = [{**f, "scale_factor": None, "scale_quote": None} for f in YEARS]
    decision, checked, _, _ = check("The change is -0.2.", dict(value=-0.2, unit="USD"), plain, "y19 - y18")
    assert checked["goals"][0]["formal_comparison"] == "satisfied"
    assert "unit_undeclared" in {i["reason"] for i in decision["assurance"]["pending"]}
    decision, _, _, _ = check("The change is -0.2 USD.", dict(value=-0.2, unit="USD"), plain, "y19 - y18")
    assert "unit_undeclared" not in {i["reason"] for i in decision["assurance"]["pending"]}


@pytest.mark.parametrize("formula, told", [
    ("(y19 - y18) / 1000 / 1000", True), ("(y19 - y18) * 0.001 / 1000", True), ("(y19 - y18) / (2 * 500 * 1000)", True),
    ("15 * (y19 - y18) / 1000000", True), ("(y19 / 1000 - y18 / 1000) / 1000", True),
    ("(y19 + y18) / 2", False), ("(y19 - y18) * 12", False), ("(y19 - y18) / 1000", False),
])
def test_the_joint_effect_of_the_numbers_of_a_formula_counts(formula, told):
    decision, _, _, _ = check("The change is 7 USD.", dict(value=7, unit="USD"), YEARS, formula)
    assert ("scale_undeclared" in {i["reason"] for i in decision["assurance"]["items"]}) is told


def test_terms_follow_scales_through_sums_and_ratios():
    x = {"a": {(0, Fraction(1), Fraction(1000))}, "b": {(0, Fraction(1), Fraction(1000))}}
    ratio = {"op": "div", "args": [{"input": "a"}, {"op": "mul", "args": [{"input": "b"}, {"const": 100}]}]}
    assert not any(map(_removes, _terms(ratio, x)))
    inverse = {"op": "div", "args": [{"const": 1000}, {"input": "a"}]}
    assert all(map(_removes, _terms(inverse, x)))
    assert _combine("add", [x["a"], {(0, Fraction(1), Fraction(1))}]) == x["a"] | {(0, Fraction(1), Fraction(1))}


def test_the_word_after_a_number():
    assert followed_by_word("The answer is 318 thousand.", 318) == "thousand"
    assert followed_by_word("The answer is 318.", 318) is None and followed_by_word("$318 (2019)", 318) is None


@pytest.mark.parametrize("said", ["EUR", "kg", "CNY", "shares"])
def test_an_answer_in_another_unit_is_never_silent(said):
    plain = [{**f, "scale_factor": None, "scale_quote": None} for f in YEARS]
    decision, _, _, _ = check(f"The change is -0.2 {said}.", dict(value=-0.2, unit="USD"), plain, "y19 - y18")
    assert "unit_undeclared" in {i["reason"] for i in decision["assurance"]["pending"]}


def test_notation_of_a_unit_does_not_matter():
    from claimlayer.v4.task_interpretation import _unstated_unit
    unstated = lambda claim, value, unit: _unstated_unit(dict(value=value, unit=unit), claim, PHYSICAL_UNITS, None)
    assert not unstated("GFR is 22.44 mL/min/1.73 m².", 22.44, "mL/min/1.73m2")
    assert not unstated("It costs $318 million.", 318000000, "USD") and not unstated("3 criteria are met", 3, "count")
    assert unstated("It costs 318.", 318, "USD") and unstated("The count is 3.", 3, "USD")


def test_the_words_of_a_scale_cannot_mean_another_multiplier():
    from claimlayer.v4.precision import declared_scale, scale_words
    for factor, quote in ((1000, "in thousands"), (1000000, "€m"), (10**9, "thousand million"), (1000, "$'000"), (10**5, "lakh")):
        assert declared_scale(factor, quote, quote) == factor
    for factor, quote in ((1000000, "in thousands"), (1000, "RMB million"), (1000, "€m")):
        with pytest.raises(ValueError, match="SCALE_WORDS_DISAGREE"):
            declared_scale(factor, quote, quote)
    assert scale_words("except per share data") == set()


@pytest.mark.parametrize("claim", ["The change is -0.2 EUR.", "The change is -0.2 kg.", "The change is $-0.2.", "The change is -0.2 million."])
def test_a_unit_that_the_goal_leaves_out_is_never_silent(claim):
    bare = [{**f, "scale_factor": None, "scale_quote": None, "unit": None} for f in YEARS]
    decision, _, _, _ = check(claim, dict(value=-0.2, unit=None), bare, "y19 - y18", unit=None)
    assert "unit_left_out" in {i["reason"] for i in decision["assurance"]["pending"]}
    decision, _, _, _ = check("The change is -0.2.", dict(value=-0.2, unit=None), bare, "y19 - y18", unit=None)
    assert "unit_left_out" not in {i["reason"] for i in decision["assurance"]["items"]}


def test_another_currency_is_shown_and_settles_nothing():
    goal = dict(value=-0.2, unit="EUR", scale_factor=1000000, scale_quote="million")
    decision, checked, _, _ = check("The change is -0.2 million EUR.", goal, YEARS, "y19 - y18")
    item = next(i for i in decision["assurance"]["pending"] if i["reason"] == "different_currency")
    assert (item["asserted_unit"], item["derived_unit"]) == ("EUR", "USD")
    assert decision["disposition"] == "INFORM" and decision["assurance"]["level"] == "open"
    assert not decision["assurance"]["contradicted"] and "EUR" in decision["human_summary"]
