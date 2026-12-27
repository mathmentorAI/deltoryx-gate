"""Check that the MedCalc-Bench-Verified counters match the raw results.

Reads results.jsonl, the block files and the historical baseline, recomputes every counter and
compares it with the published documents. Prints each mismatch and exits 1 if there is any.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUNING_BLOCKS = frozenset({"block_06"})  # Contains cases used to fix the engine.


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute(root: Path = ROOT) -> tuple[dict, list[str]]:
    """Return the recomputed counters and any inconsistency between the raw data files."""
    project = root / "projects" / "medcalc-bench-verified"
    index = _json(project / "blocks" / "index.json")
    lines = (project / "results" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    runs = [r for r in map(json.loads, filter(str.strip, lines)) if r["block_id"].startswith("block_")]
    historical = {str(c["row_number"]) for c in _json(project / "resolved_cases.json")["cases"]}
    errors: list[str] = []
    rows = [str(r["row_number"]) for r in runs]
    if len(rows) != len(set(rows)):
        errors.append("results.jsonl: repeated rows across blocks")
    if historical & set(rows):
        errors.append("results.jsonl: rows already present in the historical baseline")
    completed = []
    for entry in index["blocks"]:
        block_id = entry["block_id"]
        block = _json(project / entry["file"])
        block_runs = {str(r["row_number"]): r for r in runs if r["block_id"] == block_id}
        cases = {str(c["row_number"]): c for c in block["cases"]}
        if entry["status"] != block["status"]:
            errors.append(f"{block_id}: status differs between index.json and its block file")
        if set(map(str, entry["row_numbers"])) != set(cases):
            errors.append(f"{block_id}: rows differ between index.json and its block file")
        if entry["status"] != "completed":
            continue
        completed.append(block_id)
        if set(block_runs) != set(cases):
            errors.append(f"{block_id}: completed, but its rows do not match results.jsonl")
            continue
        if any(cases[row].get("reference_match") != run.get("reference_match") for row, run in block_runs.items()):
            errors.append(f"{block_id}: outcomes differ between its block file and results.jsonl")
        passed = sum(r.get("reference_match") is True for r in block_runs.values())
        if entry.get("passed") != passed:
            errors.append(f"{block_id}: index.json says {entry.get('passed')} passed, results.jsonl has {passed}")
    held_out = [r for r in runs if r["block_id"] not in TUNING_BLOCKS]
    counts = {
        "total": index["total_benchmark_rows"],
        "resolved": len(historical | set(rows)),
        "completed_blocks": len(completed),
        "pending_blocks": len(index["blocks"]) - len(completed),
        "mcp": len(runs),
        "mcp_passed": sum(r.get("reference_match") is True for r in runs),
        "mcp_answered": sum(r["disposition"] == "INFORM" for r in runs),
        "held_out": len(held_out),
        "held_out_passed": sum(r.get("reference_match") is True for r in held_out),
        "held_out_answered": sum(r["disposition"] == "INFORM" for r in held_out),
    }
    counts["pending"] = counts["total"] - counts["resolved"]
    for key, name in (("resolved", "resolved_rows_count"), ("pending", "pending_rows_count")):
        if index[name] != counts[key]:
            errors.append(f"index.json: {name} is {index[name]}, expected {counts[key]}")
    return counts, errors


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}"


def expected_text(c: dict) -> dict[str, list[str]]:
    """Return the fragments that each published document must contain."""
    total = f"{c['total']:,}"
    held, passed, answered = c["held_out"], c["held_out_passed"], c["held_out_answered"]
    withheld = held - answered
    resolved = f"`{c['resolved']} / {total}` (`{_pct(c['resolved'], c['total'])}%`)"

    def es(value: str) -> str:
        return value.replace(".", ",")

    return {
        "projects/medcalc-bench-verified/resolved_cases.md": [
            f"**Casos únicos resueltos:** {resolved}",
            f"**Casos pendientes:** `{c['pending']}` en `{c['pending_blocks']}` bloques",
        ],
        "projects/medcalc-bench-verified/README.md": [
            f"| **Casos únicos resueltos** | {resolved} |",
            f"| **Casos pendientes** | `{c['pending']} / {total}` (`{_pct(c['pending'], c['total'])}%`) |",
            f"`{c['completed_blocks']}` completados",
            f"`{c['pending_blocks']}` pendientes",
        ],
        "docs/medcalc-bench-evaluation.md": [
            f"**`{c['mcp_passed']} / {c['mcp']}` (`{_pct(c['mcp_passed'], c['mcp'])}%`)**",
            f"**`{c['mcp_passed']} / {c['mcp_answered']}` (`{_pct(c['mcp_passed'], c['mcp_answered'])}%`)**",
            f"**{held} held-out cases not used for engine tuning**",
        ],
        "README.md": [
            f"On {held} cases not used to tune the engine, the system matched the benchmark in "
            f"`{passed}` (`{_pct(passed, held)}%`).",
            f"`{passed} / {answered}` (`{_pct(passed, answered)}%`); the other `{withheld}` were escalated",
            f"`{c['resolved']} / {total}` cases complete",
        ],
        "README.es.md": [
            f"En {held} casos no usados para ajustar el motor, el sistema acertó "
            f"`{passed}` (`{es(_pct(passed, held))} %`).",
            f"`{passed} / {answered}` (`{es(_pct(passed, answered))} %`); los otros `{withheld}` se escalaron",
            f"`{c['resolved']} / {total.replace(',', '.')}` casos completados",
        ],
    }


def check(root: Path = ROOT) -> list[str]:
    counts, errors = compute(root)
    for name, fragments in expected_text(counts).items():
        text = (root / name).read_text(encoding="utf-8")
        errors.extend(f"{name}: missing or outdated: {fragment}" for fragment in fragments if fragment not in text)
    return errors


if __name__ == "__main__":
    problems = check()
    print("\n".join(problems) if problems else "MedCalc tracker counters are consistent.")
    sys.exit(bool(problems))
