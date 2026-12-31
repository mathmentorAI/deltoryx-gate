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


def test_a_person_confirms_readings_one_by_one_and_nothing_else():
    both = build_assurance([goal(STEP["cited"])], [("p", READING["unconfirmed"]), ("q", READING["inferred"])])
    places = {i["claim_id"]: i["position"] for i in both["pending"]}
    assert with_confirmation(both, [])["level"] == "unconfirmed"
    assert with_confirmation(both, [places["p"]])["level"] == "inferred"
    assert with_confirmation(both, list(places.values()))["level"] == "cited"
    # A formula with no rule, a missing rule or a different result stay as they are.
    row = {"document_id": "log", "quote": "The tank holds 40 litres.", "reason": "why", "status": "rule_missing", "other_value_of": ""}
    fixed = build_assurance([goal(STEP["inferred"], "contradicted")], [("p", LITERAL)], unused=[row])
    after = with_confirmation(fixed, range(len(fixed["items"])))
    assert after["items"] == fixed["items"] and after["level"] == "open" and not after["contradicted"]


def test_every_supporting_item_is_challenged_and_real_objections_lower_the_level():
    from claimlayer.v4.reasoning_state import challenged_items
    sources = [{"document": {"document_id": "log", "text": "The tank holds 40 litres. A later entry says 38 litres."}}]
    calm = dict(status="settled", document_id="", quote="", reason="")
    doubt = dict(status="other_value", document_id="log", quote="A later entry says 38 litres.", reason="38 litres")
    assert challenged_items([dict(calm, id="p"), dict(calm, id="g")], ["p", "g"], sources) == []
    for bad in ([dict(calm, id="p")], [dict(calm, id="p"), dict(calm, id="p"), dict(calm, id="g")],
                [dict(doubt, id="p", quote="not there"), dict(calm, id="g")], [dict(doubt, id="p", reason=" "), dict(calm, id="g")]):
        with pytest.raises(ValueError):
            challenged_items(bad, ["p", "g"], sources)
    rows = challenged_items([dict(doubt, id="p"), dict(calm, id="g")], ["p", "g"], sources)
    result = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], challenged=rows)
    assert (result["level"], result["decided_by"][0]["reason"], result["decided_by"][0]["value"]) == ("inferred", "other_value", "40")
    for status in ("rule_missing", "incomplete"):
        result = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], challenged=[dict(doubt, id="g", status=status)])
        assert (result["level"], result["decided_by"][0]["reason"]) == ("open", status)
    # A fact that supports nothing cannot lower the result because of another value.
    assert build_assurance([goal(STEP["cited"])], [("p", LITERAL)], challenged=[dict(doubt, id="z")])["level"] == "cited"


def test_a_missing_rule_leaves_the_result_open_and_an_unused_fact_is_only_shown():
    row = {"document_id": "log", "quote": "The tank holds 40 litres.", "reason": "why", "other_value_of": ""}
    missing = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[{**row, "status": "rule_missing"}])
    assert (missing["level"], missing["decided_by"][0]["reason"]) == ("open", "rule_missing")
    shown = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[{**row, "status": "no_effect"}])
    assert shown["level"] == "cited" and shown["unused"][0]["quote"] == row["quote"]


def test_a_second_value_is_the_models_choice_even_if_it_says_that_it_has_no_effect():
    row = dict(document_id="log", quote="A later entry says 38 litres.", other_value_of="p", status="no_effect",
               reason="The first entry is the right one.")
    result = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[row])
    item, = result["pending"]
    assert (result["level"], item["reason"], item["value"], item["note"]) == ("inferred", "other_value", "40", row["reason"])
    assert result["unused"] == []
    # A person can settle the choice, and saying it twice does not add a second item.
    assert with_confirmation(result, [item["position"]])["level"] == "cited"
    twice = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[row], challenged=[
        dict(id="p", status="other_value", document_id="log", quote=row["quote"], reason="38 litres")])
    assert len(twice["pending"]) == 1
    # A shorter quote of the passage, or the result that follows from the datum, is the same choice. Another datum is not.
    same = [dict(id=i, status="other_value", document_id="log", quote=q, reason="38 litres")
            for i, q in (("g", row["quote"]), ("p", "says 38 litres"), ("q", row["quote"]))]
    many = build_assurance([goal(STEP["cited"])], [("p", LITERAL), ("q", LITERAL)], unused=[row], challenged=same)
    assert sorted(i["claim_id"] for i in many["pending"]) == ["p", "q"]
    alone = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], challenged=same[:1])
    assert (alone["level"], alone["pending"][0]["claim_id"]) == ("inferred", "g")
    # A value of something that supports nothing stays visible as unused evidence.
    aside = build_assurance([goal(STEP["cited"])], [("p", LITERAL)], unused=[{**row, "other_value_of": "z"}])
    assert aside["level"] == "cited" and aside["unused"][0]["quote"] == row["quote"]


def test_an_unused_passage_must_quote_a_source_and_link_to_an_item_of_the_review():
    from claimlayer.v4.reasoning_state import unused_evidence
    sources = [{"document": {"document_id": "log", "text": "The tank holds 40 litres. A later entry says 38 litres."}}]
    row = dict(document_id="log", quote="A later entry says 38 litres.", other_value_of="p", status="no_effect", reason="why")
    assert unused_evidence([row, {**row, "other_value_of": ""}], ["p", "g"], sources)[0]["other_value_of"] == "p"
    for bad in ({**row, "other_value_of": "p9"}, {**row, "quote": "not there"}, {**row, "reason": ""},
                {k: v for k, v in row.items() if k != "other_value_of"}):
        with pytest.raises(ValueError):
            unused_evidence([bad], ["p", "g"], sources)


def test_the_owner_of_a_value_is_checked_against_the_names_the_model_declares():
    from claimlayer.semantic.models import SourceDocument
    from claimlayer.v4.premise_grounding import verify_premise_grounding
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    def ground(text, quote, entity, value, subjects):
        raw = {"claim_id": "p", "kind": "literal", "document_id": "n", "quote": quote, "entity": entity,
               "value": value, "unit": "kg", "subjects": subjects}
        return verify_premise_grounding(raw, {"n": SourceDocument(document_id="n", text=text)}, unit_registry=PHYSICAL_UNITS)

    def level(result):
        item = reading_item("p", {**LITERAL, "checks_passed": result.checks_passed})
        return item["level"], item["reason"]

    text = "Ana Ruiz lifts weights. The bar is 82 kg. Her coach is Leo Mora. The other bar is 90 kg."
    people = ["Ana Ruiz", "Leo Mora"]
    assert level(ground(text, "The bar is 82 kg.", "Ana Ruiz", 82, people)) == ("cited", "owner_read_by_model")
    # Another declared name was written last, or nobody declared the names: never presented as settled.
    assert level(ground(text, "The other bar is 90 kg.", "Ana Ruiz", 90, people)) == ("inferred", "owner_unclear")
    assert level(ground(text, "The bar is 82 kg.", "Ana Ruiz", 82, None)) == ("inferred", "owner_unclear")
    # The sentence itself names another declared person. Case, accents and language are irrelevant.
    assert not ground("alice pesa 50 kg. bob pesa 70 kg.", "alice pesa 50 kg.", "bob", 50, ["alice", "bob"]).grounded
    # A capitalized word is never taken for a name.
    assert ground("The patient fell. Weight, SCr and Caucasian Male BP: 50 kg.", "Weight, SCr and Caucasian Male BP: 50 kg.",
                  "The patient", 50, ["The patient"]).grounded
