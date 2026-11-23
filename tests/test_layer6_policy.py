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
