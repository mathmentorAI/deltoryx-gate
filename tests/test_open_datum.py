"""A doubt that the sources leave open becomes a question, and an objection that stands is shown. Neither one blocks the calculation."""
import pytest

import pytest

from claimlayer.v4.assurance import confirmable, with_confirmation
from claimlayer.v4.planner import verify_claim
from test_relevance import ALARM, NOTE, PRESSURE, RULES, SCORE, WORN, asked, ids, run
from test_scale import Scripted

STATED = dict(WORN, boolean_basis="stated")
OBJECTION = dict(kind="rule_mapping", field="result", document_id="rules", quote="1 point if the seal is worn.",
                 description="The seal criterion is not in the calculation.")


def unsettled(quote):
    return dict(status="unsettled", document_id="record", quote=quote, reason="Looking worn may not be enough.")


class Objecting(Scripted):
    """The review raises the same objection every time, or returns something that is not a review."""
    plans, broken, drop = 0, False, ()

    def complete(self, system_prompt, payload, response_format=None):
        reply = super().complete(system_prompt, payload, response_format)
        if "account_ids" in payload:
            reply["output"]["issues"] = "nothing" if self.broken else [dict(OBJECTION)]
            for field in self.drop:
                reply["output"][field] = [dict(id="nobody")]
        else:
            self.plans += 1
        return reply


def objected(*, account=None, max_retries=0, broken=False, drop=(), facts=(PRESSURE,)):
    rule = dict(name="rule", kind="quote", document_id="rules", line_start=1, line_end=2)
    claim = "The score is 2."
    model = Objecting(dict(subjects=["unit 7"], assumptions=[], ambiguities=[], reinterpretation=False, facts=[*facts, rule], goals=[dict(
        original_quote=claim, kind="fact", subject="unit 7", predicate="score", concept="score", value=2, unit=None, missing=[],
        steps=[dict(name="result", formula=SCORE, unit=None, rule_sources=["rule"])])]), account)
    model.broken, model.drop = broken, drop
    decision = verify_claim({"record": NOTE, "rules": RULES}, claim, model=model, max_retries=max_retries,
                            objective=dict(question="What is the score?", value_type="number"), response_kind="answer").decision.payload
    return decision, model


def test_an_unclear_reading_that_counts_is_one_question_for_the_person():
    p = ids([STATED])["worn"]
    assert asked(run([STATED], "choose(worn, 1, 0)", 1)[0]) == []
    assurance, summary = run([STATED], "choose(worn, 1, 0)", 1, {p: unsettled("The seal looks worn.")})
    assert asked(assurance) == ["unsettled"] and confirmable(assurance["pending"][0])
    assert "la fuente no lo deja claro" in summary and "Looking worn may not be enough." in summary
    everything = range(len(assurance["items"]))
    assert with_confirmation(assurance, list(everything))["level"] in ("demonstrated", "cited")


def test_a_reading_that_was_already_a_question_is_not_asked_twice():
    assurance, _ = run([WORN], "choose(worn, 1, 0)", 1, {ids([WORN])["worn"]: unsettled("The seal looks worn.")})
    assert asked(assurance) == ["inferred"] and assurance["pending"][0]["note"] == "Looking worn may not be enough."


def test_an_unclear_reading_that_cannot_change_the_answer_is_not_asked():
    facts = [PRESSURE, dict(ALARM, boolean_basis="stated")]
    assurance, _ = run(facts, "choose(pressure > qty(177, 'kPa') or alarm, 1, 0)", 1,
                       {ids(facts)["alarm"]: unsettled("The alarm was heard by a guard.")})
    assert asked(assurance) == []


def test_an_unclear_number_is_asked_because_gate_has_no_other_value_to_try():
    assurance, _ = run([PRESSURE], SCORE, 2, {ids([PRESSURE])["pressure"]: unsettled("Pressure on arrival 611 kPa.")})
    assert asked(assurance) == ["unsettled"]


def test_a_doubt_about_the_whole_answer_cannot_be_confirmed_away():
    assurance, _ = run([PRESSURE], SCORE, 2, {"g1": unsettled("The seal looks worn.")})
    assert assurance["level"] == "open"
    assert with_confirmation(assurance, list(range(len(assurance["items"]))))["level"] == "open"


def test_an_objection_that_stands_shows_the_calculation_and_nobody_can_confirm_it_away():
    decision, _ = objected()
    assurance = decision["assurance"]
    assert decision["disposition"] == "INFORM" and not decision["authorized"]
    assert decision["response_status"] == assurance["level"] == "open" and assurance["pending"][0]["reason"] == "objection"
    assert with_confirmation(assurance, list(range(len(assurance["items"]))))["level"] == "open"
    assert decision["claim_assessment"] == decision["answer_resolution"]["status"] == "review_required"
    assert decision["gate_conclusion"] is None
    assert "la revisión objeta: The seal criterion is not in the calculation." in decision["human_summary"]


def test_an_objection_does_not_hide_the_other_doubts():
    p = ids([PRESSURE])["pressure"]
    other = dict(status="other_value", value=120, unit="kPa", document_id="record", quote="Pressure is 120 kPa today.", reason="Later.")
    assert sorted(asked(objected(account={p: other})[0]["assurance"])) == ["objection", "other_value"]


def test_an_objection_stands_even_if_the_rest_of_the_review_is_malformed():
    assert "objection" in asked(objected(drop=("unused",))[0]["assurance"])


def test_the_same_objection_twice_ends_the_repair():
    decision, model = objected(max_retries=5)
    assert model.plans == 2 and asked(decision["assurance"]) == ["objection"]


def test_a_review_that_cannot_be_read_still_blocks():
    decision, _ = objected(broken=True)
    assert decision["disposition"] == "ESCALATE" and decision["assurance"] is None


def missing_rule(quote, of=""):
    return dict(document_id="record", quote=quote, other_value_of=of, status="rule_missing", reason="No rule says what worn looks like.")


@pytest.mark.parametrize("linked", [False, True])
def test_one_passage_that_leaves_a_datum_open_is_one_question(linked):
    quote, p = "The seal looks worn.", ids([STATED])["worn"]
    assurance = with_unused([missing_rule(quote, p if linked else "")], {p: unsettled(quote)})
    assert asked(assurance) == ["unsettled"]


def test_a_missing_rule_about_more_text_or_without_a_question_stays_open():
    quote, p = "The seal looks worn.", ids([STATED])["worn"]
    wider = "The seal looks worn.\nThe alarm was heard by a guard."
    assert sorted(asked(with_unused([missing_rule(wider)], {p: unsettled(quote)}))) == ["rule_missing", "unsettled"]
    assert asked(with_unused([missing_rule(quote)], {})) == ["rule_missing"]
    # The doubt is about the whole answer, so no question about a datum covers the missing rule.
    assert "rule_missing" in asked(with_unused([missing_rule(quote)], {"g1": unsettled(quote)}))


def with_unused(unused, account):
    class Reviewer(Scripted):
        def complete(self, system_prompt, payload, response_format=None):
            reply = super().complete(system_prompt, payload, response_format)
            if "account_ids" in payload:
                reply["output"]["unused"] = unused
            return reply

    rule = dict(name="rule", kind="quote", document_id="rules", line_start=1, line_end=2)
    claim = "The score is 1."
    model = Reviewer(dict(subjects=["unit 7"], assumptions=[], ambiguities=[], reinterpretation=False, facts=[STATED, rule], goals=[dict(
        original_quote=claim, kind="fact", subject="unit 7", predicate="score", concept="score", value=1, unit=None, missing=[],
        steps=[dict(name="result", formula="choose(worn, 1, 0)", unit=None, rule_sources=["rule"])])]), account)
    return verify_claim({"record": NOTE, "rules": RULES}, claim, model=model, max_retries=0,
                        objective=dict(question="What is the score?", value_type="number"), response_kind="answer").decision.payload["assurance"]


def test_a_datum_that_a_passage_leaves_open_is_not_also_absent_by_a_rule():
    from claimlayer.v4.assurance import build_assurance
    from claimlayer.v4.decision_policy import format_assurance

    record = dict(kind="interpreted", concept="worn seal", value=False, boolean_basis="not_mentioned",
                  cited_rule=dict(quote="What nobody mentions is absent.", document_id="rules"))
    assert build_assurance([{}], [("p1", record)])["items"][0]["reason"] == "absent_by_rule"
    assurance = build_assurance([{}], [("p1", record)], challenged=[dict(unsettled("The seal looks worn."), id="p1")])
    assert assurance["items"][0]["reason"] == "unsettled" and "cited_rule" not in assurance["items"][0]
    assert "Ausente según la regla" not in format_assurance(assurance)
