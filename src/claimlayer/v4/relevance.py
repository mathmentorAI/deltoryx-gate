"""Which doubts can change the answer.

A doubt is a yes/no reading that no source settles, or another value that the sources give for a datum. Gate repeats its
own verification with the other value. If the answer stays the same, nobody has to decide which value is right. A
calculation says so, not the model.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import product
from typing import Any

from .premise_builder import bind_premise
from .precision import rational
from .semantic_identity import same_value

# Above this number of combinations Gate does not check them all, so it asks.
LIMIT = 256


def other_record(row: Mapping[str, Any], raw: Mapping[str, Any], record: Mapping[str, Any], docs: Mapping[str, Any],
                 registry: Any) -> dict[str, Any] | None:
    """The same datum with the value that another passage gives, after the same source checks. None if that is not possible."""
    value = row.get("value")
    if isinstance(record.get("value"), bool):
        return {**record, "value": value} if isinstance(value, bool) else None
    # A scale governs a place in the source, and the other passage is another place.
    if value is None or isinstance(value, bool) or record.get("kind") != "literal" or record.get("scale"):
        return None
    try:
        rational(value)
        moved = {k: v for k, v in raw.items() if k not in ("line_start", "line_end", "measurement_group", "shared_unit_span", "unit_quote")}
        return bind_premise({**moved, "value": value, "unit": row.get("unit"), "document_id": row["document_id"],
                             "revision": None, "quote": row["quote"]}, docs, registry)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return None


def outcome(checked: Mapping[str, Any]) -> tuple:
    """What the reader gets: whether the answer agrees, or else which result Gate reaches."""
    out = []
    for goal in checked["goals"]:
        agrees = (goal.get("formal_comparison") == "satisfied"
                  or (goal.get("precision") or {}).get("relation") == "compatible_if_rounded")
        conclusion = goal.get("conclusion") or {}
        out.append((goal["derivation_status"], agrees, None if agrees else (str(conclusion.get("value")), conclusion.get("unit"))))
    return tuple(out)


def without_effect(checked: Mapping[str, Any], doubts: Sequence[tuple[str, Mapping[str, Any]]],
                   repeat: Callable[[dict[str, Any]], Mapping[str, Any]]) -> set[int]:
    """Positions of the doubts that leave the answer as it is, each one alone and all of them at once."""
    base = outcome(checked)
    if any(status != "valid" for status, *_ in base):
        return set()
    still = [n for n, (pid, record) in enumerate(doubts) if outcome(repeat({pid: record})) == base]
    options: dict[str, list[Any]] = {}
    for n in still:
        options.setdefault(doubts[n][0], [None]).append(doubts[n][1])
    size = 1
    for values in options.values():
        size *= len(values)
    if size > LIMIT:
        return set()
    for values in product(*options.values()):
        changes = {pid: record for pid, record in zip(options, values) if record is not None}
        # Two doubts can be harmless alone and change the answer together.
        if len(changes) > 1 and outcome(repeat(changes)) != base:
            return set()
    return set(still)


def mark_effects(checked: dict[str, Any], proposed: Sequence[Mapping[str, Any]], docs: Mapping[str, Any], registry: Any,
                 repeat: Callable[[dict[str, Any]], Mapping[str, Any]]) -> None:
    """Write in the verification which readings and which other values do not change the answer."""
    records = {str(r["claim_id"]): r for r in checked.get("evidence_checks") or ()}
    raws = {str(r.get("claim_id")): r for r in proposed if isinstance(r, Mapping)}
    used = {str(pid) for goal in checked["goals"] for key in ("operand_leaves", "applicability_leaves")
            for pid in (goal.get("proof") or {}).get(key) or ()}
    doubts: list[tuple[str, Mapping[str, Any]]] = []
    owners: list[Mapping[str, Any] | str] = []
    for pid in sorted(used & set(records)):
        record = records[pid]
        if record.get("kind") == "interpreted" and isinstance(record.get("value"), bool) and record.get("boolean_basis") != "stated":
            doubts.append((pid, {**record, "value": not record["value"]}))
            owners.append(pid)
    for row in checked.get("challenged") or ():
        # The source is not clear about a reading that the model takes as stated.
        record = records.get(row["id"]) if row["status"] == "unsettled" and row["id"] in used else None
        if record and record.get("kind") == "interpreted" and isinstance(record.get("value"), bool):
            doubts.append((row["id"], {**record, "value": not record["value"]}))
            owners.append(row)
    rows = [(row["id"], row) for row in checked.get("challenged") or () if row["status"] == "other_value"]
    rows += [(row["other_value_of"], row) for row in checked.get("unused") or () if row["other_value_of"]]
    for pid, row in rows:
        other = other_record(row, raws.get(pid, {}), records[pid], docs, registry) if pid in used and pid in records else None
        if other is None:
            continue
        if same_value(other, records[pid], registry):
            row["effect"] = "same_value"
            continue
        doubts.append((pid, other))
        owners.append(row)
    checked["readings_without_effect"] = []
    for n in sorted(without_effect(checked, doubts, repeat)):
        if isinstance(owners[n], str):
            checked["readings_without_effect"].append(owners[n])
        else:
            owners[n]["effect"] = "same_answer"
