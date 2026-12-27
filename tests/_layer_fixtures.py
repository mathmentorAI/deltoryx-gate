"""Shared helpers for engineering checks of the six layers (NOT product evaluation: no model is
executed or simulated; structured artifacts are written directly to test layer contracts)."""
from __future__ import annotations

from typing import Any

from claimlayer.v4.context import build_context
from claimlayer.v4.count_definitions import count_definition_registry
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation

PRODUCER = {"component": "engineering_fixture", "version": "1"}
PROFILE = DomainProfile(profile_id="engineering")


def run(sources: dict, claim: str, goal: dict, premises: list, steps: list, *, conclusion: str | None = "c1",
        count_definitions: Any = None, missing: list | None = None):
    ctx = build_context(sources, claim)
    task = capture_task({"goals": [{"goal_id": "g1", "original_quote": claim, **goal}]}, ctx, PRODUCER)
    prem = build_premises(premises, ctx, task, PROFILE, PRODUCER)
    plan = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": conclusion, "steps": steps,
                                    "missing_premises": missing or []}]}, task, prem, PRODUCER)
    ver = verify_derivation(ctx, task, prem, plan, profile=PROFILE, count_definitions=count_definition_registry(count_definitions))
    return ctx, task, prem, ver


def goal_row(ver) -> dict:
    return ver.payload["goals"][0]


def codes(ver) -> set[str]:
    g = goal_row(ver)
    return {str(i.get("code")) for i in [*g["issues"], *ver.payload.get("issues", []), *ver.payload.get("source_issues", [])]}


def presence(file: str, side: str, a: int, b: int, doc: str = "d", **kw) -> dict:
    return {"claim_id": kw.pop("claim_id", "p1"), "kind": "diff_presence", "document_id": doc, "file": file,
            "side": side, "line_start": a, "line_end": b, **kw}


def step(op: str, params: dict | None = None, output: dict | None = None, premises: list | None = None, cid: str = "c1") -> dict:
    s = {"step_id": "s_" + cid, "operation": op, "premises": premises or ["p1"], "conclusion_id": cid, "parameters": params or {}}
    if output is not None:
        s["output"] = output
    return s
