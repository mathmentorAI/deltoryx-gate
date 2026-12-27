"""The published MedCalc counters must match the raw results."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_medcalc_tracker.py"
FILES = ("projects", "docs", "README.md", "README.es.md")

if not SCRIPT.is_file() or not (ROOT / "projects").is_dir():
    pytest.skip("requires a full repository checkout", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("check_medcalc_tracker", SCRIPT)
tracker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tracker)


@pytest.fixture
def copy(tmp_path):
    for name in FILES:
        source = ROOT / name
        shutil.copytree(source, tmp_path / name) if source.is_dir() else shutil.copy(source, tmp_path / name)
    return tmp_path


def test_published_counters_match_raw_results():
    assert tracker.check() == []


@pytest.mark.parametrize("name", list(tracker.expected_text(tracker.compute()[0])))
def test_outdated_document_is_reported(copy, name):
    fragment = tracker.expected_text(tracker.compute(copy)[0])[name][0]
    path = copy / name
    path.write_text(path.read_text(encoding="utf-8").replace(fragment, "outdated"), encoding="utf-8")
    assert [e for e in tracker.check(copy) if e.startswith(f"{name}:")]


def test_changed_outcome_is_reported(copy):
    path = copy / "projects" / "medcalc-bench-verified" / "results" / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    row = next(r for r in rows if r.get("reference_match") is False)
    row["reference_match"] = True
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    assert any(error.startswith(f"{row['block_id']}:") for error in tracker.check(copy))
