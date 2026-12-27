"""Layer 5 & Layer 6 checks for [0, 1] confidence intervals and human-escalation thresholds."""
from __future__ import annotations

import pytest

from claimlayer.semantic.models import digest
from claimlayer.v4.confidence import (
    GRADE_LOWER_WEIGHTS,
    compute_verification_confidence,
    goal_confidence_interval,
    wilson_interval,
)
from claimlayer.v4.context import build_context
from claimlayer.v4.contracts import VerificationReceipt
from claimlayer.v4.decision_policy import ActionPolicy, decide
from claimlayer.v4.domain_profile import DomainProfile, EmpiricalCalibration
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.verification_core import verify_derivation
from _layer_fixtures import PRODUCER, goal_row, presence, run, step

DOC = "\n".join(["File: a/x.yml (status: added)", "Unified diff from base to head:", "@@ -0,0 +1,2 @@", "+a: 1", "+b: 2"])


def _goal_stub(status: str, comparison: str, grade: str | None, *, support=1.0, conflict=0.0, verif_cov=1.0):
    return {
        "goal_id": "g1",
        "derivation_status": status,
        "formal_comparison": comparison,
        "reliability": {"grade": grade} if grade is not None else None,
        "formal_checks": {
            "evidence_support_index": support,
            "conflict_index": conflict,
            "verification_coverage": verif_cov,
        },
    }


def test_goal_confidence_intervals_by_reliability_grade_and_status():
    a = goal_confidence_interval(_goal_stub("valid", "satisfied", "A"))
    assert (a["lower"], a["upper"], a["width"]) == (1.0, 1.0, 0.0)

    b = goal_confidence_interval(_goal_stub("valid", "satisfied", "B"))
    assert (b["lower"], b["upper"], b["width"]) == (0.9, 1.0, 0.1)

    c = goal_confidence_interval(_goal_stub("valid", "satisfied", "C"))
    assert (c["lower"], c["upper"], c["width"]) == (0.75, 1.0, 0.25)

    e = goal_confidence_interval(_goal_stub("valid", "satisfied", "E"))
    assert (e["lower"], e["upper"], e["width"]) == (0.35, 1.0, 0.65)

    refuted_a = goal_confidence_interval(_goal_stub("valid", "contradicted", "A"))
    assert (refuted_a["lower"], refuted_a["upper"], refuted_a["width"]) == (0.0, 0.0, 0.0)

    refuted_e = goal_confidence_interval(_goal_stub("valid", "contradicted", "E"))
    assert (refuted_e["lower"], refuted_e["upper"], refuted_e["width"]) == (0.0, 0.65, 0.65)

    inc = goal_confidence_interval(_goal_stub("incomplete", "undetermined", None))
    assert (inc["lower"], inc["upper"], inc["width"]) == (0.0, 1.0, 1.0)


def test_partial_claim_coverage_widens_interval_and_triggers_threshold():
    ctx = build_context({"d": "a\nb\nc"}, "first part and uncovered second part")
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "first part", "subject": "d",
                    "predicate": "text_span", "value": "a\nb\nc"}]},
        ctx,
        PRODUCER,
    )
    premises = build_premises(
        [{"claim_id": "p1", "kind": "quote", "document_id": "d", "line_start": 1, "line_end": 3}],
        ctx, task, DomainProfile(profile_id="test"), PRODUCER,
    )
    plan = capture_plan(
        {"plans": [{"goal_id": "g1", "conclusion_id": "c1",
                    "steps": [step("identity", {}, {"subject": "d", "predicate": "text_span"}, premises=["p1"])]}]},
        task, premises, PRODUCER,
    )
    v = verify_derivation(ctx, task, premises, plan, profile=DomainProfile(profile_id="test"))
    ci = v.payload["confidence_interval"]
    cov_ratio = task.payload["claim_coverage"]["coverage_ratio"]
    assert cov_ratio < 0.6
    assert ci["lower"] == round(cov_ratio, 6)
    assert ci["upper"] == 1.0
    assert ci["width"] == round(1.0 - cov_ratio, 6)

    dec_default = decide(ctx, task, v).payload
    assert dec_default["disposition"] == "INFORM"

    dec_thresh = decide(ctx, task, v, min_confidence_lower=0.80, max_uncertainty_width=0.25).payload
    assert dec_thresh["disposition"] == "ESCALATE"
    assert dec_thresh["escalation_category"] == "confidence_threshold"
    assert "CONFIDENCE_LOWER_BELOW_THRESHOLD" in dec_thresh["reasons"]
    assert "UNCERTAINTY_WIDTH_ABOVE_THRESHOLD" in dec_thresh["reasons"]


def test_formal_refutation_grade_a_informs_under_report_threshold_and_blocks_under_action_policy():
    ctx, task, _, v = run(
        {"d": DOC}, "a/x.yml has 99 lines",
        dict(subject="a/x.yml", predicate="line_count", value=99, unit="count", revision="added"),
        [presence("a/x.yml", "added", 4, 5)],
        [step("count_lines", {"scope": "file", "line_prefix": "+"},
              dict(subject="a/x.yml", predicate="line_count", revision="added", conditions=[]))],
    )
    assert goal_row(v)["formal_comparison"] == "contradicted"
    ci = v.payload["confidence_interval"]
    assert (ci["lower"], ci["upper"], ci["width"]) == (0.0, 0.0, 0.0)

    # In report mode, directional refutation certainty is 1 - upper = 1.0 >= 0.80 -> INFORM
    dec_report = decide(ctx, task, v, min_confidence_lower=0.80, max_uncertainty_width=0.25).payload
    assert dec_report["disposition"] == "INFORM"
    assert dec_report["escalation_category"] is None

    # Under ActionPolicy, satisfied goals + lower >= 0.80 are required -> ESCALATE
    op = {"operation_id": "publish", "payload": {"ok": True}}
    policy = ActionPolicy("app", "1", "publish", digest(op["payload"]), True, ctx.content_digest,
                          min_confidence_lower=0.80, max_uncertainty_width=0.25)
    dec_action = decide(ctx, task, v, action_policy=policy, operation=op).payload
    assert dec_action["disposition"] == "ESCALATE"
    assert dec_action["escalation_category"] == "policy_requirement"
    assert "ACTION_REQUIRES_ALL_GOALS_SATISFIED" in dec_action["reasons"]


def test_empirical_wilson_calibration_overrides_active_threshold():
    lo, hi = wilson_interval(85, 100)
    assert 0.75 < lo < 0.80 and 0.90 < hi < 0.95

    cal = EmpiricalCalibration(
        wilson_bins=((0.9, 1.0, 85, 100),),
        calibration_dataset_id="bench-v1",
    )
    ci, emp_ci, cal_prob, cal_status = compute_verification_confidence(
        [_goal_stub("valid", "satisfied", "A")],
        claim_coverage={"coverage_ratio": 1.0},
        calibration=cal,
    )
    assert ci["lower"] == 1.0 and ci["upper"] == 1.0
    assert cal_status == "calibrated"
    assert cal_prob == 0.85
    assert emp_ci["method"] == "wilson_95"
    assert emp_ci["lower"] == lo and emp_ci["upper"] == hi

    ctx = build_context({"d": "text"}, "claim")
    task = capture_task({"goals": [{"goal_id": "g1", "original_quote": "claim", "subject": "s", "predicate": "p", "value": 1}]}, ctx, PRODUCER)
    v = VerificationReceipt.create(
        {"derivation_status": "valid", "goals": [{"goal_id": "g1", "formal_comparison": "satisfied", "reliability": {"grade": "A"}}],
         "confidence_interval": ci, "empirical_confidence_interval": emp_ci},
        producer=PRODUCER, parents=[ctx, task],
    )
    # Formal bound lower=1.0 would pass, but empirical Wilson lower (~0.767) is below 0.80 -> ESCALATE
    op = {"operation_id": "publish", "payload": {"ok": True}}
    policy = ActionPolicy("app", "1", "publish", digest(op["payload"]), True, ctx.content_digest,
                          pass_min_grade="A", min_confidence_lower=0.80)
    dec = decide(ctx, task, v, action_policy=policy, operation=op).payload
    assert dec["disposition"] == "ESCALATE"
    assert dec["escalation_category"] == "confidence_threshold"
    assert dec["reasons"] == ["CONFIDENCE_LOWER_BELOW_THRESHOLD"]


def test_threshold_and_wilson_validation():
    with pytest.raises(ValueError, match="min_confidence_lower"):
        ActionPolicy("app", "1", "op", digest({}), True, "ctx", min_confidence_lower=1.2)
    with pytest.raises(ValueError, match="max_uncertainty_width"):
        ActionPolicy("app", "1", "op", digest({}), True, "ctx", max_uncertainty_width=-0.1)
    with pytest.raises(ValueError, match="Wilson calibration counts"):
        EmpiricalCalibration(wilson_bins=((0.0, 1.0, 10, 5),))


def test_api_reads_escalation_thresholds_from_environment(monkeypatch):
    # The HTTP service is not distributed here, so this check runs only where it is installed.
    api_main = pytest.importorskip("api.main", reason="requires the HTTP service")

    monkeypatch.setenv("NVIDIA_API_KEY", "primary-key-placeholder")
    monkeypatch.setenv("DELTORYX_MIN_CONFIDENCE_LOWER", "0.80")
    monkeypatch.setenv("DELTORYX_MAX_UNCERTAINTY_WIDTH", "0.25")
    cfg = api_main._default_claim_planner_factory()
    assert cfg["min_confidence_lower"] == 0.80
    assert cfg["max_uncertainty_width"] == 0.25


def test_string_conditions_and_realtime_proposed_operation():
    from claimlayer.v4.operations import DEFAULT_OPERATION_CATALOG

    assert "universal_instantiation" not in {op["name"] for op in DEFAULT_OPERATION_CATALOG.describe_for_planner()}

    src = {"doc_1": "Todos los objetos de la habitación de Luis estaban pintados de color verde."}
    cond_claim = "Todos los objetos de la habitación de Luis estaban pintados de color verde, así que, de haber una lámpara en la habitación de Luis, sería de color verde."
    ctx = build_context(src, cond_claim)
    cond_text = "de haber una lámpara en la habitación de Luis"
    proposed_op = {
        "name": "apply_universal_color",
        "description": "Assign universal room color when membership category is objeto.",
        "inputs": ["rule_color", "category"],
        "expression": {
            "op": "if",
            "args": [
                {"op": "eq", "args": [{"input": "category"}, {"const": "objeto"}]},
                {"input": "rule_color"},
                {"const": None},
            ],
        },
        "output_type": "string",
        "output_unit": None,
    }
    task_cond = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": cond_claim, "kind": "fact", "subject": "lámpara de la habitación de Luis",
                    "predicate": "color", "value": "verde", "unit": None, "polarity": 1, "revision": "source",
                    "scope": {}, "conditions": [cond_text]}]},
        ctx, PRODUCER,
    )
    prems_interp = build_premises(
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "doc_1", "line_start": 1, "line_end": 1,
             "entity": "objetos de la habitación de Luis", "event": "estaban pintados de color", "predicate": "color",
             "value": "verde", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
            {"claim_id": "p2", "kind": "interpreted", "document_id": "doc_1", "line_start": 1, "line_end": 1,
             "entity": "lámpara", "event": "es", "predicate": "is_a",
             "value": "objeto", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": [cond_text]},
            {"claim_id": "p_rule", "kind": "quote", "document_id": "doc_1", "line_start": 1, "line_end": 1},
        ],
        ctx, task_cond, DomainProfile(profile_id="test"), PRODUCER,
    )
    plan_cond = capture_plan(
        {
            "proposed_operations": [proposed_op],
            "plans": [{
                "goal_id": "g1",
                "conclusion_id": "c1",
                "steps": [{
                    "step_id": "s1",
                    "operation": "apply_universal_color",
                    "premises": ["p1", "p2"],
                    "rule_sources": ["p_rule"],
                    "applicability": [],
                    "conclusion_id": "c1",
                    "parameters": {},
                    "output": {"subject": "lámpara de la habitación de Luis", "predicate": "color", "revision": "source",
                               "scope": {}, "conditions": [cond_text]},
                    "assumptions": [],
                }],
                "missing_premises": [],
            }],
        },
        task_cond, prems_interp, PRODUCER,
    )
    v_interp = verify_derivation(ctx, task_cond, prems_interp, plan_cond, profile=DomainProfile(profile_id="test"))
    assert v_interp.payload["derivation_status"] == "valid"
    assert v_interp.payload["goals"][0]["formal_comparison"] == "satisfied"
    assert v_interp.payload["goals"][0]["reliability"]["grade"] == "E"
    assert v_interp.payload["confidence_interval"]["lower"] == 0.35
    assert v_interp.payload["confidence_interval"]["upper"] == 1.0

    # With min_confidence_lower=0.80, grade E conditional proof escalates cleanly.
    dec_escalate = decide(ctx, task_cond, v_interp, min_confidence_lower=0.80).payload
    assert dec_escalate["disposition"] == "ESCALATE"
    assert dec_escalate["escalation_category"] == "confidence_threshold"

    # Without a threshold, INFORM reports the conditional valid result.
    dec_inform = decide(ctx, task_cond, v_interp).payload
    assert dec_inform["disposition"] == "INFORM"

    # Unconditional claim must NOT silently match a conditional output.
    uncond_claim = "La lámpara de la habitación de Luis es de color verde."
    ctx_u = build_context(src, uncond_claim)
    task_uncond = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": uncond_claim, "kind": "fact", "subject": "lámpara de la habitación de Luis",
                    "predicate": "color", "value": "verde", "unit": None, "polarity": 1, "revision": "source",
                    "scope": {}, "conditions": []}]},
        ctx_u, PRODUCER,
    )
    prems_u = build_premises(
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "doc_1", "line_start": 1, "line_end": 1,
             "entity": "objetos de la habitación de Luis", "event": "estaban pintados de color", "predicate": "color",
             "value": "verde", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
            {"claim_id": "p2", "kind": "interpreted", "document_id": "doc_1", "line_start": 1, "line_end": 1,
             "entity": "lámpara", "event": "es", "predicate": "is_a",
             "value": "objeto", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": [cond_text]},
            {"claim_id": "p_rule", "kind": "quote", "document_id": "doc_1", "line_start": 1, "line_end": 1},
        ],
        ctx_u, task_uncond, DomainProfile(profile_id="test"), PRODUCER,
    )
    plan_u = capture_plan(
        {
            "proposed_operations": [proposed_op],
            "plans": [{
                "goal_id": "g1",
                "conclusion_id": "c1",
                "steps": [{
                    "step_id": "s1",
                    "operation": "apply_universal_color",
                    "premises": ["p1", "p2"],
                    "rule_sources": ["p_rule"],
                    "applicability": [],
                    "conclusion_id": "c1",
                    "parameters": {},
                    "output": {"subject": "lámpara de la habitación de Luis", "predicate": "color", "revision": "source",
                               "scope": {}, "conditions": [cond_text]},
                    "assumptions": [],
                }],
                "missing_premises": [],
            }],
        },
        task_uncond, prems_u, PRODUCER,
    )
    v_mismatch = verify_derivation(ctx_u, task_uncond, prems_u, plan_u, profile=DomainProfile(profile_id="test"))
    assert v_mismatch.payload["derivation_status"] == "invalid"
    assert v_mismatch.payload["goals"][0]["issues"][0]["code"] == "FORMAL_TARGET_MISMATCH"

    # Explicit literal rule + literal membership with real-time proposed operation gives grade C [0.75, 1.0].
    src_lit = {"doc_1": "Todos los objetos de la habitación de Luis son de color verde. La lámpara es un objeto."}
    ctx_lit = build_context(src_lit, cond_claim)
    task_lit = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": cond_claim, "kind": "fact", "subject": "lámpara",
                    "predicate": "color", "value": "verde", "unit": None, "polarity": 1, "revision": "source",
                    "scope": {}, "conditions": []}]},
        ctx_lit, PRODUCER,
    )
    prems_lit = build_premises(
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "doc_1",
             "quote": "Todos los objetos de la habitación de Luis son de color verde.",
             "entity": "objetos de la habitación de Luis", "event": "son de color", "predicate": "color",
             "value": "verde", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
            {"claim_id": "p2", "kind": "literal", "document_id": "doc_1",
             "quote": "La lámpara es un objeto.",
             "entity": "lámpara", "event": "es", "predicate": "is_a",
             "value": "objeto", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
            {"claim_id": "p_rule", "kind": "quote", "document_id": "doc_1",
             "quote": "Todos los objetos de la habitación de Luis son de color verde."},
        ],
        ctx_lit, task_lit, DomainProfile(profile_id="test"), PRODUCER,
    )
    plan_lit = capture_plan(
        {
            "proposed_operations": [proposed_op],
            "plans": [{
                "goal_id": "g1",
                "conclusion_id": "c1",
                "steps": [{
                    "step_id": "s1",
                    "operation": "apply_universal_color",
                    "premises": ["p1", "p2"],
                    "rule_sources": ["p_rule"],
                    "applicability": [],
                    "conclusion_id": "c1",
                    "parameters": {},
                    "output": {"subject": "lámpara", "predicate": "color", "revision": "source", "scope": {}, "conditions": []},
                    "assumptions": [],
                }],
                "missing_premises": [],
            }],
        },
        task_lit, prems_lit, PRODUCER,
    )
    v_lit = verify_derivation(ctx_lit, task_lit, prems_lit, plan_lit, profile=DomainProfile(profile_id="test"))
    assert v_lit.payload["derivation_status"] == "valid"
    assert v_lit.payload["goals"][0]["reliability"]["grade"] == "C"
    assert v_lit.payload["confidence_interval"]["lower"] == 0.75
    assert v_lit.payload["confidence_interval"]["upper"] == 1.0

    # When membership guard fails (category = "persona" != "objeto"), expression yields null -> incomplete [0.0, 1.0].
    src_fail = {"doc_1": "Todos los objetos de la habitación de Luis son de color verde. Luis es una persona."}
    ctx_fail = build_context(src_fail, cond_claim)
    task_fail = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": cond_claim, "kind": "fact", "subject": "Luis",
                    "predicate": "color", "value": "verde", "unit": None, "polarity": 1, "revision": "source",
                    "scope": {}, "conditions": []}]},
        ctx_fail, PRODUCER,
    )
    prems_fail = build_premises(
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "doc_1",
             "quote": "Todos los objetos de la habitación de Luis son de color verde.",
             "entity": "objetos de la habitación de Luis", "event": "son de color", "predicate": "color",
             "value": "verde", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
            {"claim_id": "p2", "kind": "literal", "document_id": "doc_1",
             "quote": "Luis es una persona.",
             "entity": "Luis", "event": "es", "predicate": "is_a",
             "value": "persona", "unit": None, "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
            {"claim_id": "p_rule", "kind": "quote", "document_id": "doc_1",
             "quote": "Todos los objetos de la habitación de Luis son de color verde."},
        ],
        ctx_fail, task_fail, DomainProfile(profile_id="test"), PRODUCER,
    )
    plan_fail = capture_plan(
        {
            "proposed_operations": [proposed_op],
            "plans": [{
                "goal_id": "g1",
                "conclusion_id": "c1",
                "steps": [{
                    "step_id": "s1",
                    "operation": "apply_universal_color",
                    "premises": ["p1", "p2"],
                    "rule_sources": ["p_rule"],
                    "applicability": [],
                    "conclusion_id": "c1",
                    "parameters": {},
                    "output": {"subject": "Luis", "predicate": "color", "revision": "source", "scope": {}, "conditions": []},
                    "assumptions": [],
                }],
                "missing_premises": [],
            }],
        },
        task_fail, prems_fail, PRODUCER,
    )
    v_fail = verify_derivation(ctx_fail, task_fail, prems_fail, plan_fail, profile=DomainProfile(profile_id="test"))
    assert v_fail.payload["derivation_status"] == "incomplete"
    assert v_fail.payload["goals"][0]["formal_comparison"] == "undetermined"
    assert v_fail.payload["confidence_interval"]["lower"] == 0.0
    assert v_fail.payload["confidence_interval"]["upper"] == 1.0


def test_shadowed_operation_emits_required_change():
    claim = "a/x.yml has 2 added lines"
    ctx = build_context({"d": DOC}, claim)
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": claim, "subject": "a/x.yml", "predicate": "line_count", "value": 2, "unit": "count"}]},
        ctx, PRODUCER,
    )
    prems = build_premises(
        [{"claim_id": "p1", "kind": "quote", "document_id": "d", "line_start": 4, "line_end": 5, "entity": "a/x.yml", "predicate": "text_span"}],
        ctx, task, DomainProfile(profile_id="test"), PRODUCER,
    )
    plan = capture_plan(
        {
            "proposed_operations": [{"name": "sub", "description": "dup", "inputs": ["a", "b"], "expression": {"sub": ["a", "b"]}, "output_type": "number", "output_unit": None}],
            "plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [{"step_id": "s1", "operation": "count_lines", "premises": ["p1"], "conclusion_id": "c1", "parameters": {}, "output": {"subject": "a/x.yml", "predicate": "line_count", "revision": "source", "scope": {}, "conditions": []}, "assumptions": []}], "missing_premises": []}],
        },
        task, prems, PRODUCER,
    )
    v = verify_derivation(ctx, task, prems, plan, profile=DomainProfile(profile_id="test"))
    assert v.payload["derivation_status"] == "invalid"
    shadow_issues = [i for i in v.payload["issues"] if i["code"] == "PROPOSED_OPERATION_SHADOWS_EXISTING"]
    assert len(shadow_issues) == 1
    assert "proposed_operations to []" in shadow_issues[0]["required_change"]
