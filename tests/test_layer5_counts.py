"""Layer 5 (verification core) engineering checks for counts and identity: the measured
proposition records what was counted, so a partial or filtered count is never compared as the
whole subject; declared definitions bind a predicate (grade B). Not a product evaluation."""
from __future__ import annotations

from claimlayer.v4.count_definitions import CountDefinition
from _layer_fixtures import codes, goal_row, presence, run, step

DOC = "\n".join(["File: a/x.yml (status: added)", "Unified diff from base to head:", "@@ -0,0 +1,4 @@",
                 "+a: 1", "+b: 2", "+c: 3", "+d: 4"])
TESTS = "\n".join(["File: tests/test_p.py (status: added)", "Unified diff from base to head:", "@@ -0,0 +1,6 @@",
                   "+import p", "+def test_a():", "+    assert p.a()", "+def test_b():", "+    assert p.b()", "+X = 1"])
LINES = dict(subject="a/x.yml", predicate="line_count", unit="count", revision="added")
OUT = dict(subject="a/x.yml", predicate="line_count", revision="added", conditions=[])


def test_partial_range_cannot_refute_the_file_total() -> None:
    _, _, _, v = run({"d": DOC}, "a/x.yml has 4 lines", {**LINES, "value": 4}, [presence("a/x.yml", "added", 4, 6)],
                     [step("count_lines", {"scope": "range", "line_prefix": "+"}, OUT)])
    g = goal_row(v)
    assert g["formal_comparison"] != "contradicted", g
    assert g["derivation_status"] == "invalid" and "FORMAL_TARGET_MISMATCH" in codes(v)
    assert g["conclusion"]["value"] == 3 and g["conclusion"]["scope"]["document_lines"] == [4, 6]


def test_file_scope_resolves_both_directions() -> None:
    for value, expected in ((4, "satisfied"), (5, "contradicted")):
        _, _, _, v = run({"d": DOC}, f"a/x.yml has {value} lines", {**LINES, "value": value},
                         [presence("a/x.yml", "added", 4, 5)], [step("count_lines", {"scope": "file", "line_prefix": "+"}, OUT)])
        g = goal_row(v)
        assert g["derivation_status"] == "valid" and g["formal_comparison"] == expected, g


def test_declared_scope_must_match_what_was_measured() -> None:
    _, _, _, v = run({"d": DOC}, "a/x.yml has 4 lines", {**LINES, "value": 4}, [presence("a/x.yml", "added", 4, 6)],
                     [step("count_lines", {"scope": "range", "line_prefix": "+"}, {**OUT, "scope": {}})])
    assert "COUNT_SCOPE_NOT_MEASURED" in codes(v)


PYTEST = CountDefinition("pytest_functions", "1.0.0", frozenset({"test", "tests"}), contains="def test_",
                         line_prefix="+", predicate="test_function_count")
TGOAL = dict(subject="tests/test_p.py", unit="count", revision="added")
TOUT = dict(subject="tests/test_p.py", revision="added", conditions=[])
TPREM = [presence("tests/test_p.py", "added", 4, 9)]


def test_declared_definition_derives_and_refutes_with_grade_b() -> None:
    for value, expected in ((2, "satisfied"), (5, "contradicted")):
        _, _, _, v = run({"d": TESTS}, f"adds {value} tests", {**TGOAL, "predicate": "test_function_count", "value": value}, TPREM,
                         [step("count_lines", {"definition": "pytest_functions", "scope": "file"}, {**TOUT, "predicate": "test_function_count"})],
                         count_definitions=[PYTEST])
        g = goal_row(v)
        assert g["derivation_status"] == "valid" and g["formal_comparison"] == expected, g
        assert g["reliability"]["grade"] == "B"


def test_irrelevant_filter_with_coincident_count_is_not_compared_as_the_attribute() -> None:
    # 'assert' occurs on exactly 2 added lines, coinciding with "2 tests": the filter enters the
    # measured scope, so a goal about test functions (or about all lines) does not match it.
    _, _, _, v = run({"d": TESTS}, "adds 2 tests", {**TGOAL, "predicate": "line_count", "value": 2}, TPREM,
                     [step("count_lines", {"contains": "assert", "scope": "file", "line_prefix": "+"}, {**TOUT, "predicate": "line_count"})])
    g = goal_row(v)
    assert g["formal_comparison"] != "satisfied" and "FORMAL_TARGET_MISMATCH" in codes(v)
    assert g["conclusion"]["scope"]["contains"] == "assert"
    # a declared definition cannot be overridden by a model filter
    _, _, _, v = run({"d": TESTS}, "adds 2 tests", {**TGOAL, "predicate": "test_function_count", "value": 2}, TPREM,
                     [step("count_lines", {"definition": "pytest_functions", "contains": "assert", "scope": "file"},
                           {**TOUT, "predicate": "test_function_count"})], count_definitions=[PYTEST])
    assert goal_row(v)["derivation_status"] == "invalid"


def test_unterminated_last_line_without_convention_is_incomplete() -> None:
    doc = DOC + "\n\\ No newline at end of file"
    _, _, _, v = run({"d": doc}, "a/x.yml has 4 lines", {**LINES, "value": 4}, [presence("a/x.yml", "added", 4, 7)],
                     [step("count_lines", {"scope": "file", "line_prefix": "+"}, OUT)])
    g = goal_row(v)
    assert g["derivation_status"] == "incomplete" and g["formal_comparison"] == "undetermined"


def test_identity_cannot_turn_presence_into_another_proposition() -> None:
    _, _, _, v = run({"d": DOC}, "x.yml was restored", dict(subject="a/x.yml", predicate="restored", value=True, revision="added"),
                     [presence("a/x.yml", "added", 4, 7)],
                     [step("identity", {}, dict(subject="a/x.yml", predicate="restored", revision="added", conditions=[]))])
    assert goal_row(v)["derivation_status"] == "invalid" and "IDENTITY_CHANGES_PROPOSITION" in codes(v)


def test_missing_premises_make_the_goal_incomplete() -> None:
    _, _, _, v = run({"d": DOC}, "x.yml lines are present", dict(subject="a/x.yml", predicate="text_present", value=True, revision="added"),
                     [presence("a/x.yml", "added", 4, 7)],
                     [step("identity", {}, dict(subject="a/x.yml", predicate="text_present", revision="added", conditions=[]))],
                     missing=[{"role": "execution", "description": "test run not in sources"}])
    assert goal_row(v)["derivation_status"] == "incomplete"


def test_base_only_and_context_evidence_by_revision_mode() -> None:
    doc = "\n".join(["File: m.py (status: modified)", "Unified diff from base to head:", "@@ -1,2 +1,2 @@", " keep()", "-old()", "+new()"])
    presence_goal = dict(subject="m.py", predicate="text_present", value=True)
    out = dict(subject="m.py", predicate="text_present", conditions=[])
    _, _, _, v = run({"d": doc}, "m.py adds old()", {**presence_goal, "revision": "added"}, [presence("m.py", "removed", 5, 5)],
                     [step("identity", {}, {**out, "revision": "added"})])
    assert goal_row(v)["derivation_status"] == "invalid"
    _, _, _, v = run({"d": doc}, "m.py removes old()", {**presence_goal, "revision": "removed"}, [presence("m.py", "removed", 5, 5)],
                     [step("identity", {}, {**out, "revision": "removed"})])
    assert goal_row(v)["derivation_status"] == "valid" and goal_row(v)["formal_comparison"] == "satisfied"
    _, _, _, v = run({"d": doc}, "m.py changes keep()", {**presence_goal, "revision": "change"}, [presence("m.py", "context", 4, 4)],
                     [step("identity", {}, {**out, "revision": "change"})])
    assert goal_row(v)["derivation_status"] == "invalid"
