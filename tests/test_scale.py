"""The scale of a number is part of the datum: declared by the model, quoted, and applied by Gate."""
import copy

import pytest

from claimlayer.v4.planner import verify_claim
from claimlayer.v4.precision import compare_display, declared_scale, is_written, power_of_ten

TABLE = ("Revenue by market ( in millions ) :\n | 2019 | 2018\nmaintenance | 86.8 | 87.0\ninstallation | 41.5 | 39.2\n"
         "Headcount ( in thousands ) :\nstaff | 12 | 11")
RULES = "Change = later value - earlier value.\nRatio of A to B = A / B."


class Scripted:
    timeout = 60
    identity = {"provider": "test", "model": "scripted", "adapter": "test"}

    def __init__(self, proposal, account=None):
        self.proposal, self.account, self.reviews = proposal, account or {}, []

    def complete(self, system_prompt, payload, response_format=None):
        if "account_ids" in payload:
            self.reviews.append(payload)
            settled = dict(status="settled", document_id="", quote="", reason="")
            out = dict(issues=[], answer_goals=["g1"], links=[], unmet_inputs=[], selectors=[], unused=[],
                       account=[{"id": i, **settled, **self.account.get(i, {})} for i in payload["account_ids"]])
        else:
            out = copy.deepcopy(self.proposal)
        return dict(output=out, response_model="scripted", usage={}, provider_response=None)


def fact(name, line, value, *, unit="USD", factor=1000000, quote="in millions", event="2019", **extra):
    return {**dict(name=name, kind="literal", document_id="record", entity="company", event=event, concept="maintenance revenue",
                   predicate="maintenance_revenue", value=value, unit=unit, line_start=line, line_end=line,
                   scale_factor=factor, scale_quote=quote), **extra}


def check(claim, goal, facts, formula, rule_line=1, unit="USD", account=None):
    rule = dict(name="rule", kind="quote", document_id="rules", line_start=rule_line, line_end=rule_line)
    proposal = dict(subjects=["company"], assumptions=[], ambiguities=[], reinterpretation=False, facts=[*facts, rule], goals=[dict(
        original_quote=claim, kind="fact", subject="company", predicate="change", concept="change in maintenance revenue",
        event="2018 to 2019", missing=[], steps=[dict(name="result", formula=formula, unit=unit, rule_sources=["rule"])], **goal)])
    model = Scripted(proposal, account)
    result = verify_claim(claim=claim, sources={"record": TABLE, "rules": RULES}, model=model, max_retries=0,
                          objective=dict(question="What is the change?", value_type="number"), response_kind="answer").to_dict()
    decision, checked = result["decision"]["payload"], result["verification"]["payload"]
    return decision, checked, model, result


YEARS = [fact("y19", 3, 86.8), fact("y18", 3, 87.0, event="2018")]


def test_gate_applies_the_scale_and_compares_in_the_scale_of_the_answer():
    decision, checked, model, _ = check("The change is -0.2 million USD.", dict(
        value=-0.2, unit="USD", scale_factor=1000000, scale_quote="million"), YEARS, "y19 - y18")
    goal = checked["goals"][0]
    assert goal["conclusion"]["value"] == -200000 and goal["formal_comparison"] == "satisfied"
    assert {i["reason"] for i in decision["assurance"]["items"] if i.get("scale")} <= {"scale_read_by_model", "unit_inferred"}
    assert "× 1000000" in decision["human_summary"] and "in millions" in decision["human_summary"]
    # The review sees the written number, the factor and the words, so it can challenge them.
    seen = [f["scale"] for f in model.reviews[0]["facts"] if f.get("scale")]
    assert {"factor": 1000000, "quote": "in millions", "written": 86.8} in seen


def test_a_rounded_answer_in_millions_is_not_a_disagreement():
    assert compare_display(382666666, 382670000, "The average was 382.67 million USD.")["relation"] == "compatible_if_rounded"
    assert compare_display(382600000, 382670000, "The average was 382.67 million USD.")["relation"] == "different"
    # Two written numbers could give the value, so the display step is unknown.
    assert compare_display(4999, 5000, "5 thousand, or 50 hundred")["relation"] == "precision_unavailable"


def test_an_answer_that_drops_the_scale_does_not_agree():
    decision, checked, _, _ = check("The change is -0.2 USD.", dict(value=-0.2, unit="USD"), YEARS, "y19 - y18")
    assert checked["goals"][0]["formal_comparison"] == "contradicted"
    assert decision["assurance"]["level"] == "open"


def test_a_scale_that_the_model_supposes_in_the_answer_waits_for_a_person():
    decision, checked, _, _ = check("The change is -0.2 USD.", dict(value=-200000, unit="USD"), YEARS, "y19 - y18")
    assert checked["goals"][0]["formal_comparison"] == "satisfied"
    supposed = [i for i in decision["assurance"]["pending"] if i["reason"] == "scale_undeclared"]
    assert supposed and decision["assurance"]["level"] == "inferred"


def test_different_scales_do_not_mix():
    staff = fact("staff", 6, 12, unit=None, factor=1000, quote="in thousands", concept="staff", predicate="staff")
    _, checked, _, _ = check("Revenue per employee is 7233.33 USD.", dict(value=7233.33, unit="USD"),
                             [fact("y19", 3, 86.8), staff], "y19 / staff", rule_line=2)
    assert abs(float(checked["goals"][0]["conclusion"]["value"]) - 7233.3333) < 0.01


@pytest.mark.parametrize("change, code", [
    (dict(value=86800000), "SCALE_ALREADY_APPLIED"),
    (dict(scale_quote="in billions"), "SCALE_QUOTE_NOT_FOUND"),
    (dict(scale_factor=12), "INVALID_SCALE_FACTOR"),
    (dict(scale_factor=1), "INVALID_SCALE_FACTOR"),
    (dict(scale_factor=0.001), "INVALID_SCALE_FACTOR"),
    (dict(scale_factor=True), "INVALID_SCALE_FACTOR"),
    (dict(scale_quote=None), "INCOMPLETE_SCALE"),
    (dict(kind="interpreted"), "SCALE_NEEDS_LITERAL"),
])
def test_a_scale_that_does_not_hold_is_rejected(change, code):
    decision, _, _, result = check("The change is -0.2 million USD.", dict(
        value=-0.2, unit="USD", scale_factor=1000000, scale_quote="million"), [{**YEARS[0], **change}, YEARS[1]], "y19 - y18")
    assert decision["disposition"] == "ESCALATE" and code in str(result["trace"])


def test_a_scale_of_the_answer_must_be_written_in_the_answer():
    for goal in (dict(value=-0.2, scale_factor=1000000, scale_quote="in millions"),
                 dict(value=-200000, scale_factor=1000000, scale_quote="million")):
        decision, _, _, result = check("The change is -0.2 million USD.", dict(unit="USD", **goal), YEARS, "y19 - y18")
        assert decision["disposition"] == "ESCALATE" and "SCALE" in str(result["trace"])


def test_the_review_can_say_that_another_scale_governs_the_number():
    staff = fact("staff", 6, 12, unit=None, quote="in millions", concept="staff", predicate="staff")
    prior = fact("prior", 6, 11, unit=None, quote="in millions", concept="staff", predicate="staff", event="2018")
    wrong = dict(status="other_value", document_id="record", quote="Headcount ( in thousands )", reason="12 thousand, not 12 million")
    decision, _, _, _ = check("The change is 1 million.", dict(value=1, unit=None, scale_factor=1000000, scale_quote="million"),
                              [staff, prior], "staff - prior", unit=None, account={"p3": wrong, "p1": wrong})
    assert decision["assurance"]["level"] == "inferred"
    assert "in thousands" in decision["human_summary"]


def test_a_scale_between_the_number_and_its_unit_is_applied_once():
    from claimlayer.v4.premise_builder import bind_premise
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS
    from test_boolean_basis import _doc
    docs = _doc("d", "Contributions were $ 385 million in 2014.")
    raw = dict(claim_id="p1", kind="literal", document_id="d", quote="Contributions were $ 385 million in 2014.", entity="company",
               predicate="contributions", value=385, unit="USD", scale_factor=1000000, scale_quote="million")
    record = bind_premise(raw, docs, PHYSICAL_UNITS)
    assert record["value"] == 385000000 and record["scale"]["written"] == 385
    with pytest.raises(ValueError, match="SCALE_ALREADY_APPLIED"):
        bind_premise({**raw, "value": 385000000}, docs, PHYSICAL_UNITS)


def test_exact_powers_of_ten_and_written_numbers():
    assert [power_of_ten(v) for v in (1000, 10, 1, 0.01, 20, 0, -10, "x")] == [3, 1, 0, -2, None, None, None, None]
    assert is_written("a total of 1,496.5 and (21)", 1496.5) and is_written("a total of (21)", -21)
    assert not is_written("a total of 1,496.5", 1496500)
    assert declared_scale(None, None, "") is None


def test_a_formula_that_removes_the_scale_again_is_told_to_the_reader():
    # The answer is a bare number. The derivation divides by the multiplier so that both agree.
    bare = dict(value=-0.2, unit=None)
    decision, checked, _, _ = check("The change is -0.2.", bare, YEARS, "(y19 - y18) / qty(1000000, 'USD')", unit=None)
    assert checked["goals"][0]["formal_comparison"] == "satisfied"
    told = [i for i in decision["assurance"]["pending"] if i["reason"] == "scale_undeclared"]
    assert told and told[0]["left_out"]["quote"] == "in millions" and decision["assurance"]["level"] == "inferred"
    assert "«in millions»" in decision["human_summary"]
    # The same holds when the answer gives a unit and the formula divides by a plain number.
    decision, _, _, _ = check("The change is -0.2 USD.", dict(value=-0.2, unit="USD"), YEARS, "(y19 - y18) / 1000000")
    assert "scale_undeclared" in {i["reason"] for i in decision["assurance"]["pending"]}


def test_a_ratio_does_not_depend_on_the_scale():
    decision, _, _, _ = check("The change is -0.23 percent.", dict(value=-0.23, unit="percent"), YEARS,
                              "(y19 - y18) / y18 * qty(100, 'percent')", unit="percent")
    assert "scale_undeclared" not in {i["reason"] for i in decision["assurance"]["items"]}


def test_an_assumption_for_the_whole_proposal_reaches_the_reader():
    from claimlayer.v4.assurance import build_assurance
    text = "The figures are in millions of dollars."
    goal = dict(goal_id="g1", target={}, assumptions=["one:code"], proof=dict(declared_assumptions=[text, text]), formal_comparison="satisfied")
    result = build_assurance([goal, {**goal, "goal_id": "g2"}], [])
    assert [i["note"] for i in result["pending"]] == [text] and result["level"] == "inferred"


@pytest.mark.parametrize("quote, value, ok, check_name", [
    ("Interest expense | (598) | (268)", -598, True, "sign_read_by_model"),
    ("Interest expense | $ (598) | $ (268)", -598, True, "sign_read_by_model"),
    ("Interest expense | (598) | (268)", 598, True, "sign_unclear"),
    ("Interest expense | 598 | 268", -598, False, None),
    ("Interest expense | -598 | -268", 598, False, None),
    ("The ratio was 70.6% ( 70.6 % ) in 2010", 70.6, True, None),
    ("Patients (n = 598) were followed", -598, False, None),
    ("Patients (n = 598) were followed", 598, True, None),
])
def test_parentheses_leave_the_sign_to_the_model_and_say_so(quote, value, ok, check_name):
    from claimlayer.v4.premise_builder import bind_premise
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS
    from test_boolean_basis import _doc
    raw = dict(claim_id="p1", kind="literal", document_id="d", quote=quote, entity="company", predicate="x", value=value,
               unit="percent" if "%" in quote else "USD" if "$" in quote else None)
    if not ok:
        with pytest.raises(ValueError):
            bind_premise(raw, _doc("d", quote), PHYSICAL_UNITS)
        return
    record = bind_premise(raw, _doc("d", quote), PHYSICAL_UNITS)
    assert record["value"] == value
    assert {"sign_read_by_model", "sign_unclear"} & set(record["checks_passed"]) == ({check_name} if check_name else set())


def test_a_second_attempt_does_not_hide_the_first_error():
    from claimlayer.v4.premise_builder import PremiseBindingError, bind_premise
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS
    from test_boolean_basis import _doc
    text = "in thousand NT dollars\nLegal reserve | $707,299 | $963,947"
    raw = dict(claim_id="p1", kind="literal", document_id="d", quote="Legal reserve | $707,299 | $963,947", entity="company",
               predicate="reserve", value=707299, unit=None, scale_factor=1000, scale_quote="in thousand NT dollars")
    with pytest.raises(PremiseBindingError) as error:
        bind_premise(raw, _doc("d", text), PHYSICAL_UNITS)
    assert [f["code"] for f in error.value.findings] == ["EXPLICIT_UNIT_DROPPED"]
