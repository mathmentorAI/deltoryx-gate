"""What can be claimed about a result, derived from the whole chain that supports it.

A result is a chain: source text, readings taken from it, rules turned into formulas,
the calculation and the comparison with the submitted answer. Each item in the chain has
one support level, and a single rule sets the overall level: the weakest item decides.

Levels, strongest first:
- demonstrated: Gate checked it mechanically.
- cited: the model declares it and points to text that Gate found in the source.
- inferred: the model declares it as its own deduction or assumption, or cites nothing for it.
- unconfirmed: the model found no mention of it. Only a person who knows the documents can confirm that.
- open: nothing settles it.

New kinds of defect belong to a link. They never add a verdict of their own.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

LEVELS: tuple[str, ...] = ("demonstrated", "cited", "inferred", "unconfirmed", "open")
SETTLED: tuple[str, ...] = ("demonstrated", "cited")
LINKS: tuple[str, ...] = ("source", "reading", "rule", "completeness", "calculation", "comparison")
# Part of every chain that no current check examines. Reported, never assumed fulfilled.
NOT_EXAMINED: tuple[str, ...] = ("completeness",)


# The suffix of a question about a whole sum, not about one datum.
PARTS = ":parts"


def weakest_level(levels: Sequence[str]) -> str:
    return max(levels, key=LEVELS.index) if levels else "open"


def _item(link: str, level: str, reason: str, **fields: Any) -> dict[str, Any]:
    return {"link": link, "level": level, "reason": reason, **{k: v for k, v in fields.items() if v is not None}}


def reading_item(premise_id: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Support of one reading: checked in the text, read from a real quote, settled by a written rule, or deduced by the model.

    Gate records when the value itself is not in the quote. That alone does not make it a deduction:
    a quote can state a fact in other words, and the schema asks for a declared basis only on yes/no facts.
    """
    evidence = record.get("evidence") if isinstance(record.get("evidence"), Mapping) else {}
    checks = set(record.get("checks_passed") or ())
    value, basis = record.get("value"), record.get("boolean_basis")
    rule = record.get("cited_rule")
    if basis == "not_mentioned":
        # Silence has no meaning of its own. A written rule gives it one. Otherwise only a person can.
        level, reason = ("cited", "absent_by_rule") if rule else ("unconfirmed", "not_mentioned")
    elif basis == "not_examined":
        level, reason = "unconfirmed", "not_examined"
    elif record.get("kind") == "interpreted" and isinstance(value, bool):
        level, reason = ("cited", "stated") if basis == "stated" else ("inferred", basis or "undeclared")
    elif checks & {"owner_unclear", "subjects_undeclared", "event_unclear"}:
        level = "inferred"
        reason = "event_unclear" if not checks & {"owner_unclear", "subjects_undeclared"} else "owner_unclear"
    elif "sign_unclear" in checks:
        level, reason = "inferred", "sign_unclear"
    elif record.get("unit_provenance") == "inferred":
        level, reason = "inferred", "unit_inferred"
    elif record.get("scale"):
        level, reason = "cited", "scale_read_by_model"
    elif record.get("unit_provenance") == "quoted":
        level, reason = "cited", "unit_read_by_model"
    elif "sign_read_by_model" in checks:
        level, reason = "cited", "sign_read_by_model"
    elif record.get("kind") == "literal":
        level, reason = (("cited", "unit_shared") if record.get("unit_provenance") == "shared"
                         else ("cited", "owner_read_by_model") if "owner_declared_by_model" in checks
                         else ("demonstrated", "value_in_source"))
    elif "value_correspondence" in checks:
        level, reason = "cited", "value_in_source"
    else:
        level, reason = "cited", "value_not_in_quote"
    return _item("reading", level, reason, claim_id=premise_id,
                 concept=str(record.get("concept") or record.get("predicate") or ""),
                 value=value, unit=record.get("unit"), scale=record.get("scale"), unit_quote=record.get("unit_quote"),
                 entity=str(record.get("entity") or "") or None if reason == "owner_unclear" else None,
                 event=str(record.get("event") or "") or None if reason == "event_unclear" else None,
                 cited_rule=rule if reason == "absent_by_rule" else None,
                 document_id=evidence.get("document_id"),
                 quote=str(evidence.get("quote") or "") or None,
                 note=str(record.get("basis_note") or "") or None)


def rule_item(edge: Mapping[str, Any]) -> dict[str, Any]:
    """Support of one step: a catalogue operation, a formula citing a rule, or a formula citing none."""
    operation = str(edge.get("operation") or "")
    if not operation.startswith("formula_"):
        level, reason = "demonstrated", "catalog_operation"
    elif edge.get("rule_sources"):
        level, reason = "cited", "formula_from_cited_rule"
    else:
        level, reason = "inferred", "formula_without_rule"
    return _item("rule", level, reason, step_id=edge.get("step_id"), operation=operation)


def _asserted_and_derived(goal: Mapping[str, Any]) -> dict[str, Any]:
    target, conclusion = goal.get("target") or {}, goal.get("conclusion") or {}
    return dict(asserted=target.get("value"), asserted_unit=target.get("unit"),
                derived=conclusion.get("value"), derived_unit=conclusion.get("unit"))


def comparison_item(goal: Mapping[str, Any], chain_level: str) -> dict[str, Any]:
    """A disagreement settles the matter only when everything else in the chain is demonstrated."""
    outcome, relation = goal.get("formal_comparison"), (goal.get("precision") or {}).get("relation")
    fields = dict(goal_id=goal.get("goal_id"), **_asserted_and_derived(goal))
    if goal.get("different_currency"):
        # Only an exchange rate could relate the two amounts, so they neither agree nor contradict each other.
        return _item("comparison", "open", "different_currency", **fields)
    if outcome == "satisfied":
        return _item("comparison", "demonstrated", "equal", **fields)
    if outcome == "contradicted" and relation == "compatible_if_rounded":
        return _item("comparison", "cited", "equal_when_rounded", **fields)
    if outcome == "contradicted":
        return (_item("comparison", "demonstrated", "contradicted", **fields) if chain_level == "demonstrated"
                else _item("comparison", "open", "disagreement", **fields))
    return _item("comparison", "open", "not_compared", **fields)


def _harmless(row: Mapping[str, Any], without_effect: Sequence[str]) -> bool:
    return row.get("effect") == "same_answer" or row["id"] in without_effect


def _unsettle(items: list[dict[str, Any]], row: Mapping[str, Any], *, whole: bool, harmless: bool) -> None:
    """Ask about a datum that the sources leave open. One datum is one question, whoever raises it."""
    if harmless or whole and any(i["level"] not in SETTLED for i in items):
        return
    if whole:
        items.append(_item("completeness", "open", "incomplete", claim_id=row["id"], document_id=row["document_id"],
                           quote=row["quote"], note=row["reason"]))
        return
    for n, item in enumerate(items):
        if item["link"] == "reading" and item.get("claim_id") == row["id"] and item["reason"] != "other_value":
            if item["level"] in SETTLED:
                # The passage speaks about the datum, so the rule about what nobody mentions no longer settles it.
                items[n] = {**{k: v for k, v in item.items() if k != "cited_rule"}, "level": "inferred", "reason": "unsettled",
                            "document_id": row["document_id"], "quote": row["quote"], "note": row["reason"]}
            else:
                items[n] = {**item, "note": row["reason"]}


def build_assurance(goals: Sequence[Mapping[str, Any]], leaves: Sequence[tuple[str, Mapping[str, Any]]],
                    *, challenged: Sequence[Mapping[str, Any]] = (),
                    unused: Sequence[Mapping[str, Any]] = (), without_effect: Sequence[str] = (),
                    objections: Sequence[Mapping[str, Any]] = (), unmet: Sequence[Mapping[str, Any]] = (),
                    is_question: bool = False) -> dict[str, Any]:
    """Return every supporting item with its level, and the level of the whole chain."""
    items = [reading_item(pid, record) for pid, record in leaves]
    # Gate repeated the calculation with the opposite reading and the answer is the same, so it does not depend on this one.
    items = [{**i, "level": "demonstrated", "reason": "same_answer", "doubt": i["reason"]}
             if i["level"] not in SETTLED and i["claim_id"] in without_effect else i for i in items]
    seen: set[str] = set()
    told: set[str] = set()
    for goal in goals:
        for edge in (goal.get("proof") or {}).get("backward_edges") or ():
            if str(edge.get("step_id")) not in seen:
                seen.add(str(edge.get("step_id")))
                items.append(rule_item(edge))
        # The model can declare an assumption for one step or for the whole proposal. The reader depends on both.
        declared = [*(goal.get("assumptions") or ()), *((goal.get("proof") or {}).get("declared_assumptions") or ())]
        for text in dict.fromkeys(t for t in declared if isinstance(t, str) and t not in told):
            told.add(text)
            # Machine codes have the form name:detail or a single token. Prose is the model's own assumption.
            if any(c.isspace() for c in text) and ":" not in text.split()[0]:
                items.append(_item("rule", "inferred", "declared_assumption", note=text))
        target = goal.get("target") or {}
        scale = target.get("scale") or {}
        if scale.get("supposed") or goal.get("undone_scale") or target.get("unit_supposed"):
            shown = target if target.get("value") is not None else goal.get("conclusion") or {}
            left_out = goal.get("undone_scale") or (scale if scale.get("quote") else None)
            reason = "scale_undeclared" if scale.get("supposed") or goal.get("undone_scale") else "unit_undeclared"
            items.append(_item("reading", "inferred", reason, goal_id=goal.get("goal_id"),
                               concept=str(target.get("concept") or target.get("predicate") or ""),
                               value=shown.get("value"), unit=shown.get("unit"), left_out=left_out))
        if target.get("unit_left_out"):
            items.append(_item("reading", "inferred", "unit_left_out", goal_id=goal.get("goal_id"),
                               concept=str(target.get("concept") or target.get("predicate") or ""),
                               value=target.get("value")))
    known = {pid: record for pid, record in leaves}
    # A passage that matters and has no rule leaves the chain open, whatever the passage is about.
    # The same passage, already a question about the datum that it leaves open, is that question and not a second doubt.
    asked = [row for row in challenged if row["status"] == "unsettled" and row["id"] in known and not _harmless(row, without_effect)]
    items.extend(_item("completeness", "open", "rule_missing", document_id=row["document_id"],
                       quote=row["quote"], note=row["reason"]) for row in unused if row["status"] == "rule_missing"
                 and not any(row["document_id"] == q["document_id"] and row["quote"] in q["quote"] for q in asked))
    # The model did not resolve an objection of its review, or the review names a datum that the derivation does not have.
    # The calculation stands and is shown, but nobody can confirm these away.
    items.extend(_item("completeness", "open", "objection", document_id=row["document_id"], quote=row["quote"],
                       note=row["description"]) for row in objections)
    items.extend(_item("completeness", "open", "input_missing", document_id=row.get("document_id"), quote=row.get("quote"),
                       concept=row.get("concept"), note=row.get("description")) for row in unmet)
    # Something in the sources or in the known method would give a supporting item another value.
    names = {goal.get("goal_id"): goal.get("target") or {} for goal in goals}
    # Two values for one datum is a fact about the sources. Which one applies is the model's choice, however sure it is.
    others = [dict(id=row["other_value_of"], status="other_value", document_id=row["document_id"], quote=row["quote"],
                   reason=row["reason"], effect=row.get("effect"), value=row.get("value"), unit=row.get("unit"))
              for row in unused if row["other_value_of"]]
    choices: list[Mapping[str, Any]] = []
    # Any other answer about the parts is an answer about the result.
    challenged = [row if row["status"] == "incomplete" else {**row, "id": row["id"].removesuffix(PARTS)} for row in challenged]
    for row in sorted([*challenged, *others], key=lambda row: row["id"] in names):
        if row.get("effect") == "same_value":
            continue
        if row["status"] == "unsettled":
            _unsettle(items, row, whole=row["id"] in names, harmless=_harmless(row, without_effect))
            if row in asked:
                choices.append(row)
            continue
        if row["status"] == "other_value":
            # One passage is one choice for a datum. The result changes with that datum and is not a second choice.
            if any(row["document_id"] == c["document_id"] and (row["quote"] in c["quote"] or c["quote"] in row["quote"])
                   and (row["id"] == c["id"] or row["id"] in names) for c in choices):
                continue
            if row["id"] in known or row["id"] in names:
                choices.append(row)
        # The review sees every admitted fact. Only those that support a goal belong to the chain.
        subject = known.get(row["id"]) or names.get(row["id"])
        if subject is None and row["status"] == "other_value":
            continue
        subject = subject or {}
        if row["id"].endswith(PARTS) and row["status"] == "incomplete":
            items.append(_item("completeness", "open", "parts_missing", claim_id=row["id"], document_id=row["document_id"],
                               quote=row["quote"], note=row["reason"]))
            continue
        fields = dict(claim_id=row["id"], document_id=row["document_id"], quote=row["quote"], note=row["reason"],
                      concept=str(subject.get("concept") or subject.get("predicate") or "") or None,
                      value=subject.get("value"), unit=subject.get("unit"))
        if row.get("effect") == "same_answer":
            items.append(_item("reading", "demonstrated", "same_answer", other=row.get("value"), other_unit=row.get("unit"), **fields))
            continue
        items.append(_item("reading", "inferred", "other_value", **fields) if row["status"] == "other_value"
                     else _item("completeness", "open", row["status"], **fields))
    items.append(_item("calculation", "demonstrated", "recomputed") if goals
                 else _item("calculation", "open", "nothing_derived"))
    chain = weakest_level([i["level"] for i in items])
    if not is_question:
        items.extend(comparison_item(goal, chain) for goal in goals)
    return _summarize(items, unused=[dict(row) for row in unused
                                     if row["status"] == "no_effect" and row["other_value_of"] not in {**known, **names}],
                      not_examined=list(NOT_EXAMINED))


def _summarize(items: Sequence[Mapping[str, Any]], **fields: Any) -> dict[str, Any]:
    level = weakest_level([i["level"] for i in items])
    return dict(level=level, decided_by=[i for i in items if i["level"] == level] if level != "demonstrated" else [],
                # Everything the reader still depends on, weakest first.
                pending=sorted(({**i, "position": n} for n, i in enumerate(items) if i["level"] not in SETTLED),
                               key=lambda i: -LEVELS.index(i["level"])),
                contradicted=any(i["reason"] == "contradicted" for i in items), items=list(items), **fields)


def with_source_origin(assurance: Mapping[str, Any], origins: Mapping[str, str]) -> dict[str, Any]:
    """Add the source link when the caller knows whether Gate read the files itself.

    A demonstrated contradiction stays one: it is a statement about the supplied text, whatever its origin.
    """
    extra = [_item("source", "demonstrated" if origin == "file" else "cited",
                   "read_from_file" if origin == "file" else "text_supplied", document_id=name)
             for name, origin in sorted(origins.items())]
    return {**assurance, **_summarize(extra + list(assurance["items"]))}


def confirmable(item: Mapping[str, Any]) -> bool:
    """A person can settle a reading or an assumption. Nobody can confirm a missing rule or a disagreement away."""
    return item["level"] in ("inferred", "unconfirmed") and (
        item["link"] == "reading" or item["reason"] == "declared_assumption")


def with_confirmation(assurance: Mapping[str, Any], positions: Sequence[int]) -> dict[str, Any]:
    """Settle the items a person has confirmed, one by one. Every other item keeps its level."""
    chosen = set(positions)
    items = [{**item, "level": "cited", "reason": "confirmed_by_person"} if n in chosen and confirmable(item) else item
             for n, item in enumerate(assurance["items"])]
    return {**assurance, **_summarize(items)}

__all__ = ["confirmable", "LEVELS", "SETTLED", "LINKS", "NOT_EXAMINED", "build_assurance", "comparison_item", "reading_item",
           "rule_item", "weakest_level", "with_confirmation", "with_source_origin"]
