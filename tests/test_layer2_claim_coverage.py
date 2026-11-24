"""Layer 2 (interpretation capture) engineering checks: mechanical coverage of the original claim
by goals' original_quote spans, shown by layer 6 but excluded from plan repair. Not a product evaluation:
coverage is not a semantic assessment and semantic_review stays not_assessed."""
from __future__ import annotations

from claimlayer.semantic.models import digest
from claimlayer.v4.context import build_context
from claimlayer.v4.decision_policy import ActionPolicy, decide
from claimlayer.v4.task_interpretation import capture_task, claim_coverage
from _layer_fixtures import PRODUCER, goal_row, presence, run, step

CLAIM = "restore machine README and list remaining tasks"


def test_uncovered_clause_is_reported() -> None:
    cov = claim_coverage(CLAIM, [{"original_quote": "list remaining tasks"}])
    assert cov["complete"] is False and cov["coverage_ratio"] == 0.5
    assert [s["text"] for s in cov["uncovered_spans"]] == ["restore machine README"]
    full = claim_coverage(CLAIM, [{"original_quote": "restore machine README"}, {"original_quote": "list remaining tasks"}])
    assert full["complete"] is True and full["uncovered_spans"] == []


def test_punctuation_and_stopwords_do_not_count_as_uncovered() -> None:
    assert claim_coverage("La cita fue el miércoles.", [{"original_quote": "La cita fue el miércoles"}])["complete"]
    assert claim_coverage("Uses v1.2.3 in src/a.py.", [{"original_quote": "Uses v1.2.3 in src/a.py"}])["complete"]


def test_task_spec_carries_coverage_without_semantic_review() -> None:
    ctx = build_context({"d": "x"}, CLAIM)
    task = capture_task({"goals": [{"goal_id": "g", "original_quote": "list remaining tasks", "subject": "s",
                                    "predicate": "text_present", "value": True}]}, ctx, PRODUCER)
    assert task.payload["claim_coverage"]["uncovered_spans"][0]["text"] == "restore machine README"
    assert task.payload["semantic_review"] == "not_assessed"


DOC = "\n".join(["File: tests/machine/README.md (status: modified)", "Unified diff from base to head:", "@@ -1,1 +1,3 @@",
                 " # Machine", "+- [ ] task one", "+- [ ] task two"])


def _satisfied_partial_interpretation():
    # The model quotes only 'list remaining tasks' and states a text_present goal: formally satisfied.
    ctx, task, _, v = run({"d": DOC}, CLAIM, dict(subject="tests/machine/README.md", predicate="text_present", value=True,
                                                   revision="added", original_quote="list remaining tasks"),
                          [presence("tests/machine/README.md", "added", 5, 6)],
                          [step("identity", {}, dict(subject="tests/machine/README.md", predicate="text_present",
                                                     revision="added", conditions=[]))])
    return ctx, task, v


def test_layer6_shows_uncovered_parts_next_to_a_satisfied_result() -> None:
    ctx, task, v = _satisfied_partial_interpretation()
    assert goal_row(v)["formal_comparison"] == "satisfied"
    d = decide(ctx, task, v).payload
    assert d["disposition"] == "INFORM" and d["authorized"] is False
    assert d["claim_coverage"]["uncovered_spans"] == ["restore machine README"]
    assert "restore machine README" in d["presentation"]


def test_policy_requires_full_coverage_by_default() -> None:
    ctx, task, v = _satisfied_partial_interpretation()
    op = {"operation_id": "merge", "payload": {"pr": 1}}
    pol = ActionPolicy("p", "1", "merge", digest(op["payload"]), True, ctx.content_digest, pass_min_grade="A")
    d = decide(ctx, task, v, action_policy=pol, operation=op).payload
    assert d["authorized"] is False and "CLAIM_COVERAGE_INCOMPLETE" in d["reasons"]
    lax = ActionPolicy("p", "1", "merge", digest(op["payload"]), True, ctx.content_digest, pass_min_grade="A",
                       require_full_claim_coverage=False)
    assert decide(ctx, task, v, action_policy=lax, operation=op).payload["authorized"] is True
