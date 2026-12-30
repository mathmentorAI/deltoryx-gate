"""One rule decides what a result can claim: its weakest item. No kind of defect has a verdict of its own."""
import itertools

import pytest

from claimlayer.v4.assurance import LEVELS, LINKS, build_assurance, reading_item, rule_item, weakest_level, with_confirmation

QUOTE = {"document_id": "log", "quote": "The tank holds 40 litres."}
LITERAL = {"kind": "literal", "value": "40", "unit": "l", "evidence": QUOTE}
READING = {
    "demonstrated": LITERAL,
    "cited": {"kind": "interpreted", "value": True, "boolean_basis": "stated", "evidence": QUOTE},
    "inferred": {"kind": "interpreted", "value": True, "boolean_basis": "inferred", "evidence": QUOTE},
    "unconfirmed": {"kind": "interpreted", "value": False, "boolean_basis": "not_mentioned"},
}
STEP = {
    "demonstrated": {"step_id": "s", "operation": "add"},
    "cited": {"step_id": "s", "operation": "formula_1", "rule_sources": ["r"]},
    "inferred": {"step_id": "s", "operation": "formula_1", "rule_sources": []},
}


def goal(step, outcome="satisfied", relation=None, assumptions=()):
    return {"goal_id": "g", "target": {"value": 40}, "conclusion": {"value": 41}, "formal_comparison": outcome,
            "precision": {"relation": relation}, "assumptions": list(assumptions), "proof": {"backward_edges": [step]}}


@pytest.mark.parametrize("reading,step", list(itertools.product(READING, STEP)))
def test_the_weakest_item_sets_the_level_whatever_link_it_belongs_to(reading, step):
    result = build_assurance([goal(STEP[step])], [("p", READING[reading])])
    assert result["level"] == weakest_level([reading, step])
    assert all(i["level"] == result["level"] for i in result["decided_by"])
    assert {i["link"] for i in result["items"]} <= set(LINKS)


@pytest.mark.parametrize("reading,step", list(itertools.product(READING, STEP)))
def test_gate_sides_against_an_answer_only_when_all_the_rest_is_demonstrated(reading, step):
    result = build_assurance([goal(STEP[step], "contradicted")], [("p", READING[reading])])
    proved = weakest_level([reading, step]) == "demonstrated"
    assert result["contradicted"] is proved
    assert result["level"] == ("demonstrated" if proved else "open")
    assert any(i["reason"] == "disagreement" for i in result["decided_by"]) is not proved


def test_agreement_after_rounding_is_not_demonstrated_equality():
    result = build_assurance([goal(STEP["demonstrated"], "contradicted", "compatible_if_rounded")], [("p", LITERAL)])
    assert (result["level"], result["contradicted"]) == ("cited", False)


def test_a_prose_assumption_of_the_model_lowers_the_level_and_codes_do_not():
    coded = build_assurance([goal(STEP["demonstrated"], assumptions=["unit_x:p:kg", "single_token"])], [("p", LITERAL)])
    prose = build_assurance([goal(STEP["demonstrated"], assumptions=["The tank was full"])], [("p", LITERAL)])
    assert (coded["level"], prose["level"]) == ("demonstrated", "inferred")
    assert prose["decided_by"][0]["note"] == "The tank was full"


def test_nothing_derived_and_unknown_comparisons_stay_open():
    assert build_assurance([], [])["level"] == "open"
    assert build_assurance([goal(STEP["demonstrated"], "not_compared")], [("p", LITERAL)])["level"] == "open"
    assert weakest_level([]) == "open"


def test_a_question_has_no_comparison_link():
    result = build_assurance([goal(STEP["cited"], "contradicted")], [("p", LITERAL)], is_question=True)
    assert result["level"] == "cited" and all(i["link"] != "comparison" for i in result["items"])


def test_every_result_says_what_was_not_examined():
    assert build_assurance([goal(STEP["demonstrated"])], [("p", LITERAL)])["not_examined"] == ["completeness"]


def test_units_and_values_outside_the_quote_are_recorded():
    assert reading_item("p", {**LITERAL, "unit_provenance": "inferred"})["reason"] == "unit_inferred"
    text = reading_item("p", {"kind": "interpreted", "value": "full", "evidence": QUOTE, "checks_passed": []})
    assert (text["level"], text["reason"]) == ("cited", "value_not_in_quote")
    assert rule_item(STEP["inferred"])["level"] == "inferred"
    assert LEVELS.index("open") == max(LEVELS.index(k) for k in LEVELS)


def test_only_absent_data_can_be_confirmed_by_a_person():
    absent = build_assurance([goal(STEP["cited"])], [("p", READING["unconfirmed"])])
    assert with_confirmation(absent)["level"] == "cited" and not with_confirmation(absent)["pending"]
    # Confirming an absence settles neither an inference, nor a missing rule, nor a disagreement.
    both = build_assurance([goal(STEP["inferred"])], [("p", READING["unconfirmed"])])
    assert {i["level"] for i in both["pending"]} == {"inferred", "unconfirmed"}
    assert with_confirmation(both)["level"] == "inferred"
    other = build_assurance([goal(STEP["cited"], "contradicted")], [("p", READING["unconfirmed"])])
    assert with_confirmation(other)["level"] == "open" and not with_confirmation(other)["contradicted"]


def test_a_missing_rule_leaves_the_result_open_and_an_unused_fact_is_only_shown():
    row = {"document_id": "log", "quote": "The tank holds 40 litres.", "reason": "why"}
    missing = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[{**row, "status": "rule_missing"}])
    assert (missing["level"], missing["decided_by"][0]["reason"]) == ("open", "rule_missing")
    shown = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[{**row, "status": "no_effect"}])
    assert shown["level"] == "cited" and shown["unused"][0]["quote"] == row["quote"]


def test_the_owner_of_a_value_is_read_by_the_model_unless_its_own_sentence_names_another():
    from claimlayer.semantic.models import SourceDocument
    from claimlayer.v4.premise_grounding import verify_premise_grounding
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    def ground(text, quote, entity, value):
        docs = {"n": SourceDocument(document_id="n", text=text)}
        return verify_premise_grounding({"claim_id": "p", "kind": "literal", "document_id": "n", "quote": quote,
                                         "entity": entity, "value": value, "unit": "kg"}, docs,
                                        unit_registry=PHYSICAL_UNITS)

    text = "Ana Ruiz lifts weights. The bar is 82 kg. Her coach is Leo Mora. Then Leo Mora lifts 90 kg."
    hers = ground(text, "The bar is 82 kg.", "Ana Ruiz", 82)
    assert hers.grounded and "owner_declared_by_model" in hers.checks_passed
    item = reading_item("p", {**LITERAL, "checks_passed": hers.checks_passed})
    assert (item["level"], item["reason"]) == ("cited", "owner_read_by_model")
    # The sentence itself names another person.
    assert not ground(text, "Then Leo Mora lifts 90 kg.", "Ana Ruiz", 90).grounded
    # One capitalized opening word may be a name. Gate cannot tell, so the result is never presented as settled.
    swapped = ground("Alice weighs 50 kg. Bob weighs 70 kg.", "Alice weighs 50 kg.", "Bob", 50)
    assert reading_item("p", {**LITERAL, "checks_passed": swapped.checks_passed})["level"] == "inferred"
