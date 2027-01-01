"""Sums are asked about their parts, and differences of percentages are percentage points. No word decides."""
import pytest

from claimlayer.v4.quantities import difference_scales
from claimlayer.v4.vocabulary import PHYSICAL_UNITS
from test_scale import YEARS, check, fact

PLAIN = [{**f, "scale_factor": None, "scale_quote": None, "unit": None} for f in YEARS]


def test_every_sum_is_asked_about_its_parts():
    *_, model, _ = check("The sum is 173.8 million USD.", dict(value=173.8, unit="USD", scale_factor=1000000, scale_quote="million"), YEARS, "y19 + y18")
    assert "g1:parts" in model.reviews[0]["account_ids"]
    *_, model, _ = check("The change is -0.2 million USD.", dict(value=-0.2, unit="USD", scale_factor=1000000, scale_quote="million"), YEARS, "y19 - y18")
    assert "g1:parts" not in model.reviews[0]["account_ids"]


def test_a_missing_part_leaves_the_sum_open():
    missing = dict(status="incomplete", document_id="record", quote="installation | 41.5 | 39.2", reason="Installation is part of the total.")
    decision, _, _, _ = check("The sum is 173.8 million USD.", dict(value=173.8, unit="USD", scale_factor=1000000, scale_quote="million"),
                              YEARS, "y19 + y18", account={"g1:parts": missing})
    assert decision["assurance"]["level"] == "open"
    assert "a la suma le falta «installation | 41.5 | 39.2»" in decision["human_summary"]


@pytest.mark.parametrize("claim", ["The total is 173.8.", "The average age is 173.8.", "How old is it, in total? 173.8."])
def test_words_of_the_answer_do_not_block_it(claim):
    decision, checked, _, _ = check(claim, dict(value=173.8, unit=None), PLAIN, "y19 + y18", unit=None)
    assert decision["disposition"] == "INFORM" and checked["goals"][0]["formal_comparison"] == "satisfied"


@pytest.mark.parametrize("unit, value, steps", [
    ("percentage_point", -0.23, ["(y19 - y18) / y18 * 100", "y18 / y18 * 100 - y18 / y18 * 100 + 0"]),
])
def test_percent_written_with_100_is_the_percentage(unit, value, steps):
    decision, checked, _, _ = check("The change is -0.23 percent.", dict(value=-0.23, unit="percent"), PLAIN, steps[0], unit="percent")
    assert abs(float(checked["goals"][0]["conclusion"]["value"]) + 0.2298850574712644) < 1e-9


@pytest.mark.parametrize("formula", ["y19 / 100 - y18 / 100", "y19 / 100 * 100 - y18 / 100 * 100"])
def test_a_difference_of_ratios_is_in_points(formula):
    _, checked, _, _ = check("The difference is -0.2 percentage points.", dict(value=-0.2, unit="percentage_point"), PLAIN, formula, unit="percentage_point")
    assert checked["goals"][0]["formal_comparison"] == "satisfied"


def test_a_difference_where_only_one_term_has_100_is_rejected():
    decision, _, _, _ = check("The difference is -0.2 percentage points.", dict(value=-0.2, unit="percentage_point"), PLAIN,
                              "y19 / 100 * 100 - y18 / 100", unit="percentage_point")
    assert decision["disposition"] == "ESCALATE"


def test_levels_and_changes():
    scales = lambda op, a, b, out=None: difference_scales(op, [a, b], PHYSICAL_UNITS, out)
    assert scales("sub", "percent", "percent", "percentage_point") == ("percentage_point", [1, 1])
    assert scales("sub", "percent", "percent", "basis_point") == ("basis_point", [100, 100])
    assert scales("sub", "percent", "percentage_point") == ("percent", [1, 1])
    assert scales("add", "basis_point", "percent")[0] == "percent"
    assert scales("add", "percent", "percent", "percentage_point") is None
    assert scales("sub", "percentage_point", "percent") is None and scales("sub", "kg", "kg", "percentage_point") is None


def test_the_last_digit_of_a_cut_decimal_is_not_a_mismatch():
    expense = [fact("e13", 3, 86.8, factor=None, quote=None), fact("e14", 3, 87.0, factor=None, quote=None, event="2018")]
    proposal_steps = "e13 / 7 - e14 / 9"
    _, checked, _, _ = check("The change is 2.7333 USD.", dict(value=2.7333, unit="USD"), expense, proposal_steps)
    assert checked["goals"][0]["derivation_status"] == "valid"
