"""Layer 6 (decision policy) engineering check: a satisfied formal result never authorizes an
action without an explicit application policy. Not a product evaluation."""
from __future__ import annotations

from claimlayer.v4.decision_policy import decide
from _layer_fixtures import goal_row, presence, run, step

DOC = "\n".join(["File: a/x.yml (status: added)", "Unified diff from base to head:", "@@ -0,0 +1,2 @@", "+a: 1", "+b: 2"])


def test_satisfied_without_policy_only_informs() -> None:
    ctx, task, _, v = run({"d": DOC}, "a/x.yml has 2 lines",
                          dict(subject="a/x.yml", predicate="line_count", value=2, unit="count", revision="added"),
                          [presence("a/x.yml", "added", 4, 5)],
                          [step("count_lines", {"scope": "file", "line_prefix": "+"},
                                dict(subject="a/x.yml", predicate="line_count", revision="added", conditions=[]))])
    assert goal_row(v)["formal_comparison"] == "satisfied"
    d = decide(ctx, task, v).payload
    assert d["disposition"] == "INFORM" and d["authorized"] is False and d["scope"] == "report"
    assert d["escalation_category"] is None


def test_escalation_categories_distinguish_corpus_gap_planner_defect_infra_and_policy() -> None:
    from claimlayer.v4.contracts import VerificationReceipt
    from claimlayer.v4.decision_policy import ActionPolicy
    from claimlayer.semantic.models import digest

    ctx, task, _, valid_v = run(
        {"d": DOC}, "a/x.yml has 2 lines",
        dict(subject="a/x.yml", predicate="line_count", value=2, unit="count", revision="added"),
        [presence("a/x.yml", "added", 4, 5)],
        [step("count_lines", {"scope": "file", "line_prefix": "+"},
              dict(subject="a/x.yml", predicate="line_count", revision="added", conditions=[]))],
    )

    incomplete_v = VerificationReceipt.create(
        {"derivation_status": "incomplete", "goals": []},
        producer={"component": "verification"}, parents=[ctx, task],
    )
    d_inc = decide(ctx, task, incomplete_v).payload
    assert d_inc["disposition"] == "ESCALATE"
    assert d_inc["escalation_category"] == "insufficient_evidence"
    assert "INSUFFICIENT_EVIDENCE_IN_CORPUS" in d_inc["reasons"]

    invalid_v = VerificationReceipt.create(
        {"derivation_status": "invalid", "goals": []},
        producer={"component": "verification"}, parents=[ctx, task],
    )
    d_inv = decide(ctx, task, invalid_v).payload
    assert d_inv["disposition"] == "ESCALATE"
    assert d_inv["escalation_category"] == "planner_defect"
    assert "PLANNER_OR_FORMAL_DEFECT" in d_inv["reasons"]

    d_infra = decide(ctx, task, incomplete_v, infrastructure=True).payload
    assert d_infra["disposition"] == "ESCALATE"
    assert d_infra["escalation_category"] == "infrastructure_error"
    assert "PROVIDER_ERROR" in d_infra["reasons"]

    op = {"operation_id": "publish", "payload": {"ok": True}}
    good_policy = ActionPolicy("app", "1", "publish", digest(op["payload"]), True, ctx.content_digest, pass_min_grade="B")
    d_pass = decide(ctx, task, valid_v, action_policy=good_policy, operation=op).payload
    assert d_pass["disposition"] == "PASS" and d_pass["escalation_category"] is None

    strict_policy = ActionPolicy("app", "1", "publish", digest(op["payload"]), False, ctx.content_digest)
    d_pol = decide(ctx, task, valid_v, action_policy=strict_policy, operation=op).payload
    assert d_pol["disposition"] == "ESCALATE" and d_pol["escalation_category"] == "policy_requirement"

    incomplete_with_source_defect = VerificationReceipt.create(
        {"derivation_status": "incomplete", "goals": [], "source_issues": [{"code": "VALUE_NOT_IN_EVIDENCE"}]},
        producer={"component": "verification"}, parents=[ctx, task],
    )
    d_src_def = decide(ctx, task, incomplete_with_source_defect).payload
    assert d_src_def["disposition"] == "ESCALATE"
    assert d_src_def["escalation_category"] == "planner_defect"
    assert "PLANNER_OR_FORMAL_DEFECT" in d_src_def["reasons"]
