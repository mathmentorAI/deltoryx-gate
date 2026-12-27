"""Layer 3 (premises / source binding) engineering checks: diff structure over the full patch,
checked against an independent reference (`git diff --numstat` and the files themselves), and
diff_presence controls. Not a product evaluation."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from claimlayer.v4.context import build_context
from claimlayer.v4.diff_evidence import count_diff_lines, normalize_path, parse_unified_diff, path_matches
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.task_interpretation import capture_task
from _layer_fixtures import PROFILE, PRODUCER, presence

BASE = {"a.txt": "".join(f"line {i}\n" for i in range(1, 31)), "b.cfg": "--remove-me\nkeep\nold tail"}
HEAD = {"a.txt": BASE["a.txt"].replace("line 5\n", "line 5\n++counter\n+++ not a header\n").replace("line 25\n", "line 25 changed\n"),
        "b.cfg": "keep\nnew tail\n++plus", "c.new": "x\ny\nz"}


def _git_patch(tmp: Path):
    for root, files in (("base", BASE), ("head", HEAD)):
        (tmp / root).mkdir()
        for name, txt in files.items():
            (tmp / root / name).write_text(txt)
    run = lambda *a: subprocess.run(["git", "diff", "--no-index", "--no-color", *a, "base", "head"], cwd=tmp,
                                    capture_output=True, text=True).stdout
    numstat = {}
    for ln in run("--numstat").splitlines():
        add, rem, path = ln.split("\t")
        numstat[path.split("/")[-1].rstrip("}").split("=> ")[-1]] = (int(add), int(rem))
    return run("-U3"), numstat


@pytest.mark.skipif(shutil.which("git") is None, reason="git binary required for the independent reference")
def test_structure_matches_git_numstat_and_files(tmp_path: Path) -> None:
    patch, numstat = _git_patch(tmp_path)
    dm = parse_unified_diff(patch)
    for f in ("a.txt", "b.cfg", "c.new"):
        add, rem = count_diff_lines(dm, path="head/" + f, side="+"), count_diff_lines(dm, path="head/" + f, side="-")
        assert (add["count_git"], rem["count_git"]) == numstat[f]
    added = [dm.lines[i].content for i in dm.file_indexes("head/a.txt", "added")]
    assert "++counter" in added and "+++ not a header" in added            # '+++…' content is an addition
    assert "--remove-me" in [dm.lines[i].content for i in dm.file_indexes("head/b.cfg", "removed")]
    c = count_diff_lines(dm, path="head/c.new", side="+")
    assert c["count_git"] == 3 and c["count_wc"] == HEAD["c.new"].count("\n") == 2


@pytest.mark.skipif(shutil.which("git") is None, reason="git binary required")
def test_truncated_hunk_is_detected(tmp_path: Path) -> None:
    patch, _ = _git_patch(tmp_path)
    lines = patch.split("\n")
    cut = max(i for i, l in enumerate(lines) if l == "+y")
    dm = parse_unified_diff("\n".join(lines[:cut + 1]))
    c = count_diff_lines(dm, path="head/c.new", side="+")
    assert c["truncated"] and c["truncation"][0]["declared_head"] == 3 and c["truncation"][0]["observed_head"] == 2


DOC_A = "\n".join(["File: src/auth.py (status: modified)", "Unified diff from base to head:", "@@ -1,4 +1,4 @@",
                   " import hashlib", "-TOKEN_TTL = 60", "+TOKEN_TTL = 3600", " def check(token):", "     return verify(token)"])
DOC_B = "\n".join(["File: src/legacy.py (status: modified)", "Unified diff from base to head:", "@@ -1,1 +1,2 @@",
                   " x = 1", "+TOKEN_TTL = 3600"])


def _bind(prem: dict):
    ctx = build_context({"a": DOC_A, "b": DOC_B}, "claim")
    task = capture_task({"goals": [{"goal_id": "g", "original_quote": "claim", "subject": "s", "predicate": "p", "value": True}]}, ctx, PRODUCER)
    return build_premises([prem], ctx, task, PROFILE, PRODUCER).payload


def test_presence_admits_the_added_line_with_text_present() -> None:
    p = _bind(presence("src/auth.py", "added", 6, 6, doc="a", text="TOKEN_TTL = 3600"))
    assert not p["rejected"]
    rec = p["admitted"][0]
    assert rec["predicate"] == "text_present" and rec["value"] is True and rec["entity"] == "src/auth.py"


@pytest.mark.parametrize("prem,code", [
    (presence("src/auth.py", "added", 5, 5, doc="a", text="TOKEN_TTL = 60"), "DIFF_PRESENCE_SIDE_MISMATCH"),   # only in base
    (presence("src/auth.py", "added", 5, 5, doc="b"), "DIFF_PRESENCE_FILE_MISMATCH"),                        # other file
    (presence("src/auth.py", "added", 4, 4, doc="a", text="import hashlib"), "DIFF_PRESENCE_SIDE_MISMATCH"),  # context line
    (presence("src/auth.py", "added", 3, 3, doc="a"), "DIFF_PRESENCE_RANGE_NOT_BODY"),                       # hunk header
    (presence("src/auth.py", "added", 6, 6, doc="a", text="TOKEN_TTL = 7200"), "DIFF_PRESENCE_TEXT_MISMATCH"),
])
def test_presence_controls_are_rejected(prem: dict, code: str) -> None:
    p = _bind(prem)
    assert not p["admitted"] and code in p["rejected"][0]["code"]


def test_dotted_paths_are_preserved() -> None:
    assert normalize_path("./.claude/x.yml") == ".claude/x.yml"
    assert not path_matches("claude/x.yml", [".claude/x.yml"])


def test_rejection_keeps_the_specific_reason_for_repair() -> None:
    ctx = build_context({"d": "Hoy es lunes y la entrega venció dos días antes."}, "La entrega venció el viernes.")
    task = capture_task({"goals": [{"goal_id": "g", "original_quote": "La entrega venció el viernes", "subject": "entrega",
                                    "predicate": "día", "value": "viernes"}]}, ctx, PRODUCER)
    p = build_premises([{"claim_id": "p2", "kind": "literal", "document_id": "d", "quote": "la entrega venció dos días antes",
                         "entity": "entrega", "event": "venció", "value": 2, "unit": "calendar_days", "direction": "before",
                         "anchor_reference": "hoy"}], ctx, task, PROFILE, PRODUCER).payload
    rej = p["rejected"][0]
    assert "DIRECTION_SIGN_MISMATCH" in rej["code"]
    assert "NEGATIVE" in rej["required_change"] and rej["findings"][0]["message"]
    assert rej["message"] != "Premise source binding rejected"


@pytest.mark.parametrize('omitted', [('file',), ('side',), ('file', 'side')])
@pytest.mark.parametrize('line,side', [(4, 'context'), (5, 'removed'), (6, 'added')])
def test_missing_presence_coordinates_are_inferred_only_from_the_cited_range(omitted, line, side):
    prem = presence('src/auth.py', side, line, line, doc='a')
    for field in omitted:
        del prem[field]
    p = _bind(prem)
    assert not p['rejected']
    record = p['admitted'][0]
    info = record['diff_presence']
    assert info['file'] == 'src/auth.py' and info['side'] == side
    assert set(info['inferred_fields']) == set(omitted)
    assert all(field['origin'] == 'diff_structure' for field in info['inferred_fields'].values())
    assert all(field not in prem for field in omitted)


@pytest.mark.parametrize('change,code', [
    ({'file': 'src/legacy.py', 'side': None}, 'DIFF_PRESENCE_FILE_MISMATCH'),
    ({'file': None, 'side': 'removed'}, 'DIFF_PRESENCE_SIDE_MISMATCH'),
    ({'file': None, 'side': 'head'}, 'DIFF_PRESENCE_INVALID_SIDE'),
    ({'line_start': 5, 'line_end': 6, 'file': None, 'side': None}, 'DIFF_PRESENCE_AMBIGUOUS_SIDE'),
    ({'line_start': 3, 'line_end': 6, 'file': None, 'side': None}, 'DIFF_PRESENCE_RANGE_NOT_BODY'),
])
def test_inference_never_overrides_conflicts_or_ambiguous_ranges(change, code):
    p = _bind({**presence('src/auth.py', 'added', 6, 6, doc='a'), **change})
    assert not p['admitted'] and code in p['rejected'][0]['code']


def test_inference_does_not_pick_one_file_from_a_multifile_range():
    from claimlayer.v4.diff_evidence import verify_diff_presence
    text = DOC_A + '\n' + DOC_B
    dm = parse_unified_diff(text)
    defects, info = verify_diff_presence({'line_start': 6, 'line_end': len(dm.lines)}, text, dm, None)
    assert defects and info['inferred_fields'] == {}


def test_core_rebinds_inferred_coordinates_and_rejects_forged_provenance():
    from claimlayer.v4.contracts import PremiseSet
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.verification_core import verify_derivation
    from _layer_fixtures import run, step
    ctx, task, prem, verification = run(
        {'a': DOC_A}, 'The added line is present',
        {'subject': 'src/auth.py', 'predicate': 'text_present', 'value': True, 'revision': 'added'},
        [{'claim_id': 'p1', 'kind': 'diff_presence', 'document_id': 'a', 'line_start': 6, 'line_end': 6}],
        [step('identity')],
    )
    assert verification.payload['derivation_status'] == 'valid'
    assert verification.payload['evidence_checks'][0]['diff_presence']['inferred_fields']['side']['value'] == 'added'
    payload = prem.payload
    payload['admitted'][0]['diff_presence']['inferred_fields']['side']['value'] = 'removed'
    forged = PremiseSet.create(payload, producer=PRODUCER, parents=[ctx, task])
    plan = capture_plan({'plans': [{'goal_id': 'g1', 'conclusion_id': 'c1', 'steps': [step('identity')]}]},
                        task, forged, PRODUCER)
    checked = verify_derivation(ctx, task, forged, plan, profile=PROFILE)
    assert checked.payload['derivation_status'] == 'invalid'
    assert any(i['code'] == 'PREMISE_ARTIFACT_MISMATCH' for i in checked.payload['issues'])


@pytest.mark.parametrize('kind', ['literal', 'interpreted', 'quote'])
@pytest.mark.parametrize('reference', [{}, {'quote': ''}])
def test_missing_source_reference_has_actionable_repair_guidance(kind, reference):
    ctx = build_context({'d': 'Actual source sentence.'}, 'claim')
    task = capture_task({'goals': [{'goal_id': 'g', 'original_quote': 'claim', 'subject': 'd',
                                    'predicate': 'p', 'value': True}]}, ctx, PRODUCER)
    prem = {'claim_id': 'p1', 'kind': kind, 'document_id': 'd', **reference}
    result = build_premises([prem], ctx, task, PROFILE, PRODUCER).payload
    assert not result['admitted']
    issue = result['rejected'][0]
    assert issue['code'] == 'MISSING_SOURCE_REFERENCE'
    assert 'BOTH line_start and line_end' in issue['required_change']
    assert 'nonempty quote copied exactly' in issue['required_change']
    assert 'missing_premises' in issue['required_change']
    assert 'do not change the frozen task' in issue['required_change']


@pytest.mark.parametrize('reference', [{'line_start': 1, 'line_end': 1}, {'quote': 'Actual source sentence.'}])
def test_both_valid_reference_forms_remain_admissible(reference):
    ctx = build_context({'d': 'Actual source sentence.'}, 'claim')
    task = capture_task({'goals': [{'goal_id': 'g', 'original_quote': 'claim', 'subject': 'd',
                                    'predicate': 'text_span', 'value': 'Actual source sentence.'}]}, ctx, PRODUCER)
    prem = {'claim_id': 'p1', 'kind': 'quote', 'document_id': 'd', **reference}
    result = build_premises([prem], ctx, task, PROFILE, PRODUCER).payload
    assert not result['rejected'] and result['admitted'][0]['evidence']['quote'] == 'Actual source sentence.'
