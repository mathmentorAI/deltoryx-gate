"""What silence means is a decision. Gate accepts it from a written rule, never from the model."""
import pytest

from claimlayer.v4.planner import verify_claim
from test_scale import Scripted

NOTE = ("Inspection of pump 4. The casing shows orange flakes near the seal.\n"
        "The noise reading was postponed until the next visit.")
RULES = ("Anything that the record does not mention counts as absent.\n"
         "Score: 1 point for vibration, 1 point for corrosion, 1 point for noise.")
def run(facts, rules=("score",), score=1, steps=False):
    quotes = [dict(name="silence", kind="quote", document_id="rules", line_start=1, line_end=1),
              dict(name="score", kind="quote", document_id="rules", line_start=2, line_end=2),
              dict(name="again", kind="quote", document_id="rules", quote="Score: 1 point for vibration, 1 point for corrosion, 1 point for noise.")]
    facts = [dict(kind="interpreted", document_id="record", entity="pump 4", concept=f["name"], unit=None, **f) for f in facts]
    formula = " + ".join(f"choose({f['name']}, 1, 0)" for f in facts)
    used = {f.get("default_rule_id") for f in facts} | set(rules)
    claim = f"The score is {score}."
    proposal = dict(subjects=["pump 4"], assumptions=[], ambiguities=[], reinterpretation=False,
                    facts=[*facts, *(q for q in quotes if q["name"] in used)],
                    goals=[dict(original_quote=claim, kind="fact", subject="pump 4", predicate="score", concept="score", value=score, unit=None,
                                missing=[], steps=[
                        *(dict(name=f"of_{f['name']}", formula=f"choose({f['name']}, 1, 0)", unit=None, rule_sources=["score"]) for f in facts if steps),
                        dict(name="result", formula=" + ".join(f"of_{f['name']}" for f in facts) if steps else formula, unit=None,
                             rule_sources=[*rules, *(["silence"] if steps else [])])])])
    result = verify_claim({"record": NOTE, "rules": RULES}, claim, model=Scripted(proposal), max_retries=0,
                          objective=dict(question="What is the score?", value_type="number"), response_kind="answer")
    decision = result.decision.payload
    return decision["assurance"], decision["human_summary"]


def reasons(assurance):
    return {i["concept"]: (i["level"], i["reason"]) for i in assurance["items"] if i["link"] == "reading"}


SILENT = dict(name="vibration", value=False, boolean_basis="not_mentioned")
POSTPONED = dict(name="noise", value=False, boolean_basis="not_examined", quote="The noise reading was postponed until the next visit.",
                 basis_note="Nobody measured it.")


def test_silence_waits_for_a_person_unless_a_rule_says_what_it_means():
    assert reasons(run([SILENT], score=0)[0])["vibration"] == ("unconfirmed", "not_mentioned")
    assurance, summary = run([{**SILENT, "default_rule_id": "silence"}], score=0)
    assert reasons(assurance)["vibration"] == ("cited", "absent_by_rule") and assurance["level"] == "cited"
    assert "Ausente según la regla «Anything that the record does not mention counts as absent.»: vibration." in summary


@pytest.mark.parametrize("rule", ["score", "again"])
def test_the_rule_that_gives_the_points_does_not_say_what_silence_means(rule):
    assert reasons(run([{**SILENT, "default_rule_id": rule}], score=0)[0])["vibration"][0] == "unconfirmed"


def test_what_nobody_examined_is_not_silence():
    assurance, summary = run([{**SILENT, "default_rule_id": "silence"}, POSTPONED], score=0)
    assert reasons(assurance)["noise"] == ("unconfirmed", "not_examined") and assurance["level"] == "unconfirmed"
    assert "no se ha examinado" in summary


def test_it_is_the_same_rule_even_if_other_steps_cite_others():
    other = dict(SILENT, name="corrosion", default_rule_id="silence")
    found = reasons(run([{**SILENT, "default_rule_id": "score"}, other], score=0, steps=True)[0])
    assert found["vibration"][0] == "unconfirmed" and found["corrosion"] == ("cited", "absent_by_rule")
