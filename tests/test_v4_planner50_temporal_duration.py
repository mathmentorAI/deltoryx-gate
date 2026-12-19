"""Tests for gate-layers-planner-50: temporal_duration default output inheritance, step premise ordering, and calendar_days precision."""

from __future__ import annotations

from _layer_fixtures import PRODUCER
from claimlayer.v4.context import build_context
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


def _run_temporal(claim_text: str, note: str, rule: str, premises_raw: list[dict], goal_raw: dict, step_raw: dict):
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    ctx = build_context({"patient_note": note, "clinical_protocol": rule}, claim_text)
    task = capture_task({"goals": [goal_raw]}, ctx, PRODUCER, unit_registry=PHYSICAL_UNITS)
    prems = build_premises(premises_raw, ctx, task, profile, PRODUCER)
    plan = capture_plan(
        {
            "plans": [
                {
                    "goal_id": "g1",
                    "conclusion_id": "c1",
                    "steps": [step_raw],
                }
            ],
            "proposed_operations": [],
        },
        task,
        prems,
        PRODUCER,
    )
    return verify_derivation(ctx, task, prems, plan, profile=profile).payload


def test_temporal_duration_inherits_goal_output_and_preserves_premise_order() -> None:
    # Deliberately name today_date='p1' and lmp_date='p3' (mirroring ega_1082) so sorted(anc_ids) would invert them!
    note = "The patient's last menstrual period was on 02/14/2024. Today's date is 05/23/2024."
    rule = "Estimated gestational age is the exact number of calendar_days between LMP date and today's date."
    claim = "Under the clinical protocol, the patient's Estimated Gestational Age is 100 calendar_days."
    premises_raw = [
        {
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "Today's date is 05/23/2024.",
            "entity": "patient",
            "predicate": "current_date",
            "concept": "current_date",
            "value": "2024-05-23",
            "unit": None,
        },
        {
            "claim_id": "p2",
            "kind": "quote",
            "document_id": "clinical_protocol",
            "line_start": 1,
            "line_end": 1,
        },
        {
            "claim_id": "p3",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "The patient's last menstrual period was on 02/14/2024.",
            "entity": "patient",
            "predicate": "lmp_date",
            "concept": "lmp_date",
            "value": "2024-02-14",
            "unit": None,
        },
    ]
    goal_raw = {
        "goal_id": "g1",
        "original_quote": claim,
        "subject": "patient",
        "predicate": "estimated_gestational_age",
        "concept": "estimated gestational age",
        "value": 100,
        "unit": "calendar_days",
        "revision": "source",
        "scope": {},
        "conditions": [],
    }
    step_raw = {
        "step_id": "s1",
        "operation": "temporal_duration",
        "premises": ["p3", "p1"],
        "conclusion_id": "c1",
        "rule_sources": ["p2"],
        "parameters": {"target_unit": "calendar_days"},
        "applicability": [],
    }
    vp = _run_temporal(claim, note, rule, premises_raw, goal_raw, step_raw)
    assert vp["derivation_status"] == "valid"
    g = vp["goals"][0]
    assert g["issues"] == []
    assert g["conclusion"]["value"] == 99
    assert g["conclusion"]["unit"] == "calendar_days"
    assert g["reliability"]["grade"] == "A"
    assert g["formal_comparison"] == "contradicted"


def test_temporal_duration_reversed_dates_still_refuted() -> None:
    note = "The patient's last menstrual period was on 02/14/2024. Today's date is 05/23/2024."
    rule = "Estimated gestational age is the exact number of calendar_days between LMP date and today's date."
    claim = "Under the clinical protocol, the patient's Estimated Gestational Age is 99 calendar_days."
    premises_raw = [
        {
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "Today's date is 05/23/2024.",
            "entity": "patient",
            "predicate": "current_date",
            "concept": "current_date",
            "value": "2024-05-23",
            "unit": None,
        },
        {
            "claim_id": "p2",
            "kind": "quote",
            "document_id": "clinical_protocol",
            "line_start": 1,
            "line_end": 1,
        },
        {
            "claim_id": "p3",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "The patient's last menstrual period was on 02/14/2024.",
            "entity": "patient",
            "predicate": "lmp_date",
            "concept": "lmp_date",
            "value": "2024-02-14",
            "unit": None,
        },
    ]
    goal_raw = {
        "goal_id": "g1",
        "original_quote": claim,
        "subject": "patient",
        "predicate": "estimated_gestational_age",
        "concept": "estimated gestational age",
        "value": 99,
        "unit": "calendar_days",
        "revision": "source",
        "scope": {},
        "conditions": [],
    }
    step_raw = {
        "step_id": "s1",
        "operation": "temporal_duration",
        "premises": ["p1", "p3"],  # Intentionally reversed
        "conclusion_id": "c1",
        "rule_sources": ["p2"],
        "parameters": {"target_unit": "calendar_days"},
        "applicability": [],
    }
    vp = _run_temporal(claim, note, rule, premises_raw, goal_raw, step_raw)
    assert vp["derivation_status"] == "invalid"
    assert any("START_DATE_AFTER_REFERENCE_DATE" in f"{i.get('code')} {i.get('message')}" for i in vp["goals"][0]["issues"])


def test_temporal_age_completed_years_still_works() -> None:
    note = "Patient birth date is 06/15/1990. Today's date is 05/23/2024."
    rule = "Age is completed years between birth date and today's date."
    claim = "The patient's age is 33 years."
    premises_raw = [
        {
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "Patient birth date is 06/15/1990.",
            "entity": "patient",
            "predicate": "birth_date",
            "concept": "birth_date",
            "value": "1990-06-15",
            "unit": None,
        },
        {
            "claim_id": "p2",
            "kind": "quote",
            "document_id": "clinical_protocol",
            "line_start": 1,
            "line_end": 1,
        },
        {
            "claim_id": "p3",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "Today's date is 05/23/2024.",
            "entity": "patient",
            "predicate": "current_date",
            "concept": "current_date",
            "value": "2024-05-23",
            "unit": None,
        },
    ]
    goal_raw = {
        "goal_id": "g1",
        "original_quote": claim,
        "subject": "patient",
        "predicate": "patient_age",
        "concept": "age",
        "value": 33,
        "unit": "years",
        "revision": "source",
        "scope": {},
        "conditions": [],
    }
    step_raw = {
        "step_id": "s1",
        "operation": "temporal_age",
        "premises": ["p1", "p3"],
        "conclusion_id": "c1",
        "rule_sources": ["p2"],
        "parameters": {},
        "applicability": [],
    }
    vp = _run_temporal(claim, note, rule, premises_raw, goal_raw, step_raw)
    assert vp["derivation_status"] == "valid"
    g = vp["goals"][0]
    assert g["conclusion"]["value"] == 33
    assert g["conclusion"]["unit"] == "years"
    assert g["formal_comparison"] == "satisfied"


def test_temporal_duration_canonical_parameter_equivalence() -> None:
    from claimlayer.v4.equivalence import equivalent

    note = "The patient's last menstrual period was on 02/14/2024. Today's date is 05/23/2024."
    rule = "Estimated gestational age is the exact number of calendar_days between LMP date and today's date."
    claim = "Under the clinical protocol, the patient's Estimated Gestational Age is 99 calendar_days."
    premises_raw = [
        {
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "Today's date is 05/23/2024.",
            "entity": "patient",
            "predicate": "current_date",
            "concept": "current_date",
            "value": "2024-05-23",
            "unit": None,
        },
        {
            "claim_id": "p2",
            "kind": "quote",
            "document_id": "clinical_protocol",
            "line_start": 1,
            "line_end": 1,
        },
        {
            "claim_id": "p3",
            "kind": "literal",
            "document_id": "patient_note",
            "quote": "The patient's last menstrual period was on 02/14/2024.",
            "entity": "patient",
            "predicate": "lmp_date",
            "concept": "lmp_date",
            "value": "2024-02-14",
            "unit": None,
        },
    ]

    def _cert_for(params: dict, goal_unit: str = "calendar_days", goal_val: int = 99, claim_str: str = claim) -> dict:
        from claimlayer.v4.equivalence import certify

        goal_raw = {
            "goal_id": "g1",
            "original_quote": claim_str,
            "subject": "patient",
            "predicate": "estimated_gestational_age",
            "concept": "estimated gestational age",
            "value": goal_val,
            "unit": goal_unit,
            "revision": "source",
            "scope": {},
            "conditions": [],
        }
        step_raw = {
            "step_id": "s1",
            "operation": "temporal_duration",
            "premises": ["p3", "p1"],
            "conclusion_id": "c1",
            "rule_sources": ["p2"],
            "parameters": params,
            "applicability": [],
        }
        vp = _run_temporal(claim_str, note, rule, premises_raw, goal_raw, step_raw)
        assert vp["derivation_status"] == "valid"
        plan = {"goals": [{"goal_id": "g1", "steps": [step_raw]}], "proposed_operations": []}
        certify(vp, plan, PHYSICAL_UNITS)
        return vp["goals"][0]["operation_certificate"]

    c_empty = _cert_for({})
    c_unit = _cert_for({"unit": "calendar_days"})
    c_target = _cert_for({"target_unit": "calendar_days"})
    c_months = _cert_for(
        {"duration_unit": "months"},
        goal_unit="months",
        goal_val=3,
        claim_str="Under the clinical protocol, the patient's Estimated Gestational Age is 3 months.",
    )

    assert equivalent(c_empty, c_unit) is True
    assert equivalent(c_empty, c_target) is True
    assert equivalent(c_unit, c_target) is True
    assert equivalent(c_empty, c_months) is False
