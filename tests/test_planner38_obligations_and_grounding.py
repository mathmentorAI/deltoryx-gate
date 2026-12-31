"""Engineering checks for Planner 38 branch proof equivalence, multi-conversion scale tracing, and multi-value grounding."""
from __future__ import annotations

import pytest
from _layer_fixtures import PRODUCER
from claimlayer.semantic.models import SourceDocument
from claimlayer.v4.branch_proof import (
    corroboration,
    normalize_guard_condition,
    reduce_implied_guards,
)
from claimlayer.v4.continuity import bind_objective
from claimlayer.v4.context import build_context
from claimlayer.v4.contracts import DecisionReceipt, GateResult, VerificationReceipt
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.equivalence import certify, equivalent, registry_citation
from claimlayer.v4.plan_synthesis import capture_plan
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.quantities import cited_ratios
from claimlayer.v4.task_interpretation import capture_task
from claimlayer.v4.verification_core import verify_derivation
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


def _verify_bmi_branch(expression: dict, *, op_name: str, extra_rule_quote: str, claim_text: str):
    """Run full verify_derivation for two BMI branching formulations on the same clinical inputs."""
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    docs = {
        "rule_doc": (
            "Rule: if BMI >= 25 kg/m2 then adjusted weight = weight + 10 kg; "
            "if BMI < 18.5 kg/m2 then adjusted weight = weight; "
            f"otherwise weight + 5 kg. {extra_rule_quote}"
        ),
        "note": "Patient BMI is 27 kg/m2 and weight is 80 kg.",
    }
    ctx = build_context(docs, claim_text)
    ctx = bind_objective(ctx, {"question": "Adjusted weight?", "value_type": "number"}, "answer", None, "unit_fp")
    task = capture_task(
        {
            "goals": [
                {
                    "goal_id": "g1",
                    "original_quote": claim_text,
                    "subject": "patient",
                    "predicate": "adjusted_weight",
                    "value": 90,
                    "unit": "kg",
                }
            ]
        },
        ctx,
        PRODUCER,
        unit_registry=PHYSICAL_UNITS,
    )
    prem = build_premises(
        [
            {
                "claim_id": "p_bmi",
                "kind": "literal",
                "document_id": "note",
                "quote": "BMI is 27 kg/m2",
                "entity": "patient",
                "event": "BMI",
                "concept": "bmi",
                "predicate": "bmi",
                "value": 27,
                "unit": "kg/m2",
            },
            {
                "claim_id": "p_wt",
                "kind": "literal",
                "document_id": "note",
                "quote": "weight is 80 kg",
                "entity": "patient",
                "event": "weight",
                "concept": "weight",
                "predicate": "weight",
                "value": 80,
                "unit": "kg",
            },
            {
                "claim_id": "p_rule",
                "kind": "quote",
                "document_id": "rule_doc",
                "quote": docs["rule_doc"],
            },
        ],
        ctx,
        task,
        profile,
        PRODUCER,
    )
    plan = capture_plan(
        {
            "proposed_operations": [
                {
                    "name": op_name,
                    "inputs": ["bmi", "w"],
                    "output_type": "number",
                    "output_unit": "kg",
                    "expression": expression,
                }
            ],
            "plans": [
                {
                    "goal_id": "g1",
                    "conclusion_id": "c1",
                    "missing_premises": [],
                    "steps": [
                        {
                            "step_id": "s1",
                            "operation": op_name,
                            "premises": ["p_bmi", "p_wt"],
                            "rule_sources": ["p_rule"],
                            "applicability": [],
                            "conclusion_id": "c1",
                            "parameters": {},
                            "output": {
                                "subject": "patient",
                                "predicate": "adjusted_weight",
                                "revision": "source",
                                "scope": {},
                                "conditions": [],
                            },
                        }
                    ],
                }
            ],
        },
        task,
        prem,
        PRODUCER,
    )
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    vp = ver.payload
    certify(vp, plan.payload, PHYSICAL_UNITS)
    return vp


def test_complementary_branch_guards_and_redundant_bounds_normalize_to_same_signature() -> None:
    """BMI >= 25 vs not (BMI < 18.5) and not (BMI < 25.0) produce identical guards and equivalent=True."""
    expr_a = {
        "op": "if",
        "args": [
            {"op": "ge", "args": [{"input": "bmi"}, {"const": 25, "unit": "kg/m2"}]},
            {"op": "add", "args": [{"input": "w"}, {"const": 10, "unit": "kg"}]},
            {"op": "add", "args": [{"input": "w"}, {"const": 5, "unit": "kg"}]},
        ],
    }
    expr_b = {
        "op": "if",
        "args": [
            {"op": "lt", "args": [{"input": "bmi"}, {"const": 18.5, "unit": "kg/m2"}]},
            {"input": "w"},
            {
                "op": "if",
                "args": [
                    {"op": "lt", "args": [{"input": "bmi"}, {"const": 25.0, "unit": "kg/m2"}]},
                    {"op": "add", "args": [{"input": "w"}, {"const": 5, "unit": "kg"}]},
                    {"op": "add", "args": [{"input": "w"}, {"const": 10, "unit": "kg"}]},
                ],
            },
        ],
    }

    ver_a = _verify_bmi_branch(
        expr_a,
        op_name="adj_a",
        extra_rule_quote="Tier check.",
        claim_text="Adjusted weight is 90 kg.",
    )
    ver_b = _verify_bmi_branch(
        expr_b,
        op_name="adj_b",
        extra_rule_quote="Tier check.",
        claim_text="Adjusted weight is 90 kg.",
    )
    row_a = ver_a["goals"][0]
    row_b = ver_b["goals"][0]
    assert row_a["derivation_status"] == "valid"
    assert row_b["derivation_status"] == "valid"

    cert_a = row_a["operation_certificate"]
    cert_b = row_b["operation_certificate"]
    assert cert_a["form"]["guards"] == cert_b["form"]["guards"]
    assert equivalent(cert_a, cert_b) is True
    # Original branch decision traces remain intact even when implied guards reduce
    assert len(cert_a["form"]["decisions"]) == 1 if "decisions" in cert_a["form"] else len(cert_a["decisions"]) == 1
    assert len(cert_b["form"]["decisions"]) == 2 if "decisions" in cert_b["form"] else len(cert_b["decisions"]) == 2


def test_unit_converted_guards_strict_boundary_and_nonzero_preservation() -> None:
    """Unit-converted equivalent bounds match, strict vs non-strict differ, and nonzero denominator guards are never dropped."""
    def _verify_height_branch(op_name: str, cmp_op: str, threshold_val: float, threshold_unit: str):
        profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
        docs = {"d": "Rule: if height >= 160 cm then height else 0 cm. Height is 170 cm."}
        ctx = build_context(docs, "Selected height is 170 cm.")
        ctx = bind_objective(ctx, {"question": "Selected height?", "value_type": "number"}, "answer", None, "unit_fp")
        task = capture_task(
            {"goals": [{"goal_id": "g1", "original_quote": "Selected height is 170 cm.", "subject": "p", "predicate": "sel_h", "value": 170, "unit": "cm"}]},
            ctx,
            PRODUCER,
            unit_registry=PHYSICAL_UNITS,
        )
        prem = build_premises(
            [
                {"claim_id": "p_h", "kind": "literal", "document_id": "d", "quote": "Height is 170 cm.", "entity": "p", "event": "Height", "concept": "height", "predicate": "height", "value": 170, "unit": "cm"},
                {"claim_id": "p_rule", "kind": "quote", "document_id": "d", "quote": "if height >= 160 cm then height else 0 cm."},
            ],
            ctx,
            task,
            profile,
            PRODUCER,
        )
        if cmp_op == "neg_lt":
            expr = {"op": "if", "args": [{"op": "lt", "args": [{"input": "h"}, {"const": threshold_val, "unit": threshold_unit}]}, {"const": 0, "unit": "cm"}, {"input": "h"}]}
        else:
            expr = {"op": "if", "args": [{"op": cmp_op, "args": [{"input": "h"}, {"const": threshold_val, "unit": threshold_unit}]}, {"input": "h"}, {"const": 0, "unit": "cm"}]}
        plan = capture_plan(
            {
                "proposed_operations": [{"name": op_name, "inputs": ["h"], "output_type": "number", "output_unit": "cm", "expression": expr}],
                "plans": [{"goal_id": "g1", "conclusion_id": "c1", "missing_premises": [], "steps": [{"step_id": "s1", "operation": op_name, "premises": ["p_h"], "rule_sources": ["p_rule"], "applicability": [], "conclusion_id": "c1", "parameters": {}, "output": {"subject": "p", "predicate": "sel_h", "revision": "source", "scope": {}, "conditions": []}}]}],
            },
            task,
            prem,
            PRODUCER,
        )
        ver = verify_derivation(ctx, task, prem, plan, profile=profile)
        vp = ver.payload
        certify(vp, plan.payload, PHYSICAL_UNITS)
        return vp["goals"][0]["operation_certificate"]

    cert_cm = _verify_height_branch("h_cm", "ge", 160, "cm")
    cert_m = _verify_height_branch("h_m", "neg_lt", 1.6, "m")
    cert_gt = _verify_height_branch("h_gt", "gt", 160, "cm")

    assert cert_cm["form"]["guards"] == cert_m["form"]["guards"]
    assert equivalent(cert_cm, cert_m) is True
    assert equivalent(cert_cm, cert_gt) is False

    # Denominator nonzero guard must never be pruned alongside inequality guards
    g_ge = ("dynamic", "ge_key")
    g_nz = ("dynamic", "nonzero:sem_h")
    spec = {
        "operand_key": "sem_h",
        "dimension": "length",
        "operator": "ge",
        "threshold": "160",
        "guard_key": "ge_key",
    }
    reduced = reduce_implied_guards([g_ge, g_nz], {"ge_key": spec})
    assert reduced == sorted(["ge_key", "nonzero:sem_h"])

    # normalize_guard_condition skips incompatible dimension without guessing
    _, mismatch_spec = normalize_guard_condition(
        {"op": "ge", "args": [{"input": "h"}, {"const": 10, "unit": "kg"}]},
        True,
        lambda node: str(node),
        PHYSICAL_UNITS,
        bindings={"h": [(tuple(), "170"), "cm"]},
    )
    assert mismatch_spec is None


def test_multi_conversion_passage_discharges_each_scale_step_and_rejects_mixed_prose() -> None:
    """A single conversion table quote emits separate sub-span citations per unit conversion while mixed prose is rejected."""
    pure_table = "1 in = 2.54 cm\n1 in = 0.0254 m\n1 ft = 12 in\n100 cm = 1 m"
    ratios = cited_ratios(pure_table, PHYSICAL_UNITS, standalone=True)
    assert len(ratios) == 4
    assert ratios[0][3] == "1 in = 2.54 cm"
    assert pure_table[ratios[0][2][0] : ratios[0][2][1]] == "1 in = 2.54 cm"
    assert ratios[3][3] == "100 cm = 1 m"
    assert pure_table[ratios[3][2][0] : ratios[3][2][1]] == "100 cm = 1 m"

    # Mixed passage with non-conversion text or applicability condition MUST be rejected
    mixed = "1 in = 2.54 cm\nApply only to adults"
    with pytest.raises(ValueError):
        cited_ratios(mixed, PHYSICAL_UNITS, standalone=True)
    assert registry_citation(
        {"evidence": {"document_id": "ref", "revision": "r1", "start": 0, "end": len(mixed), "quote": mixed}},
        [{"operation": "unit_conversion", "applicability": [], "details": {"source_unit": "in", "target_unit": "cm"}}],
        PHYSICAL_UNITS,
    ) is None

    # Verify full verify_derivation + bind_objective tracks multiple distinct conversions from one quote
    docs_text = f"Reference table:\n{pure_table}\nPatient height is 70 in."
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    ctx = build_context({"ref": docs_text}, "Height in m is 1.778 m.")
    ctx = bind_objective(ctx, {"question": "Height in m?", "value_type": "number"}, "answer", None, "unit_fp")
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "Height in m is 1.778 m.", "subject": "patient", "predicate": "height_m", "concept": "height", "value": 1.778, "unit": "m"}]},
        ctx,
        PRODUCER,
        unit_registry=PHYSICAL_UNITS,
    )
    prem = build_premises(
        [
            {"claim_id": "p_h", "kind": "literal", "document_id": "ref", "quote": "Patient height is 70 in.", "entity": "patient", "event": "height", "concept": "height", "predicate": "height", "value": 70, "unit": "in"},
            {"claim_id": "p_tab", "kind": "quote", "document_id": "ref", "quote": pure_table},
        ],
        ctx,
        task,
        profile,
        PRODUCER,
    )
    plan = capture_plan(
        {
            "plans": [
                {
                    "goal_id": "g1",
                    "conclusion_id": "c2",
                    "missing_premises": [],
                    "steps": [
                        {
                            "step_id": "s1",
                            "operation": "unit_conversion",
                            "premises": ["p_h"],
                            "rule_sources": ["p_tab"],
                            "applicability": [],
                            "conclusion_id": "c1",
                            "parameters": {"source_unit": "in", "target_unit": "cm"},
                            "output": {"subject": "patient", "predicate": "height_cm", "revision": "source", "scope": {}, "conditions": []},
                        },
                        {
                            "step_id": "s2",
                            "operation": "unit_conversion",
                            "premises": ["c1"],
                            "rule_sources": ["p_tab"],
                            "applicability": [],
                            "conclusion_id": "c2",
                            "parameters": {"source_unit": "cm", "target_unit": "m"},
                            "output": {"subject": "patient", "predicate": "height_m", "revision": "source", "scope": {}, "conditions": []},
                        },
                    ],
                }
            ]
        },
        task,
        prem,
        PRODUCER,
    )
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    vp = ver.payload
    certify(vp, plan.payload, PHYSICAL_UNITS)
    row = vp["goals"][0]
    assert row["derivation_status"] == "valid"
    cert = row["operation_certificate"]
    reg = cert["registered_scales"]["p_tab"]
    assert "conversions" in reg and len(reg["conversions"]) == 2
    assert [(c["source"], c["target"]) for c in reg["conversions"]] == [("in", "cm"), ("cm", "m")]
    assert reg["conversions"][0]["evidence"]["quote"] == "1 in = 2.54 cm"
    assert reg["conversions"][1]["evidence"]["quote"] == "100 cm = 1 m"

    # bind_objective expands registered multi-conversions into distinct 'scale' obligations
    prev_ctx = ctx
    prev_ver = VerificationReceipt.create(
        dict(
            derivation_status="valid",
            semantic_review="no_objection",
            goals=[
                dict(
                    goal_id="g1",
                    derivation_status="valid",
                    target=task.payload["goals"][0],
                    conclusion=row["conclusion"],
                    operation_certificate=cert,
                    proof=row["proof"],
                )
            ],
            evidence_checks=prem.payload["admitted"],
        ),
        producer=PRODUCER,
        parents=[prev_ctx],
    )
    prev_dec = DecisionReceipt.create(dict(disposition="INFORM", authorized=False), producer=PRODUCER, parents=[prev_ctx, prev_ver])
    prev_res = GateResult(prev_ctx, task, prem, plan, prev_ver, prev_dec, {})
    next_ctx = bind_objective(ctx, {"question": "Height in m?", "value_type": "number"}, "answer", prev_res, "unit_fp")
    scales = [item for item in next_ctx.payload["continuity"]["prior"] if item["kind"] == "scale"]
    assert len(scales) == 2
    assert [s["evidence"]["quote"] for s in scales] == ["1 in = 2.54 cm", "100 cm = 1 m"]


def test_multivalue_clause_grounding_and_competing_entity_rejection() -> None:
    """Coordinated values in one sentence inherit the sole document subject while competing entities with equal values are rejected."""
    doc_single_subject = {
        "note": SourceDocument(
            document_id="note",
            text="Batch Q contains two lengths of 11.2 m and 13.4 m. The recorded mean length is 12 m.",
        )
    }
    for claim_id, quote, event, value in [
        ("p1", "Batch Q contains two lengths of 11.2 m and 13.4 m.", "lengths", 11.2),
        ("p2", "Batch Q contains two lengths of 11.2 m and 13.4 m.", "lengths", 13.4),
        ("p3", "The recorded mean length is 12 m.", "recorded mean length", 12),
    ]:
        res = verify_premise_grounding(
            {
                "claim_id": claim_id,
                "document_id": "note",
                "kind": "literal",
                "quote": quote,
                "entity": "Batch Q",
                "event": event,
                "predicate": "length",
                "value": value,
                "unit": "m",
            },
            doc_single_subject,
            unit_registry=PHYSICAL_UNITS,
        )
        assert res.grounded is True, (claim_id, res.defects)

    # Competing entities carrying identical numeric values must reject cross-entity swap
    doc_competing = {
        "note": SourceDocument(document_id="note", text="Batch Q has 10 m and Batch R has 10 m.")
    }
    bad_swap = verify_premise_grounding(
        {
            "claim_id": "p_swap",
            "document_id": "note",
            "kind": "literal",
            "quote": "Batch Q has 10 m",
            "entity": "Batch R",
            "subjects": ["Batch Q", "Batch R"],
            "event": "has",
            "predicate": "length",
            "value": 10,
            "unit": "m",
        },
        doc_competing,
        unit_registry=PHYSICAL_UNITS,
    )
    assert bad_swap.grounded is False
    assert any(d.code == "ENTITY_VALUE_CLAUSE_MISMATCH" for d in bad_swap.defects)


def test_contextual_rounding_interval_corroboration_positive_and_boundary() -> None:
    """Corroboration fires only when the source rounding interval lies strictly inside the selected branch side."""
    def _run_corroboration(source_val: float, computed_val: float):
        facts = {
            "p_raw": {
                "claim_id": "p_raw",
                "kind": "literal",
                "value_fixed_by_source": True,
                "polarity": 1,
                "value": source_val,
                "unit": "m",
                "semantic_id": "sem_raw",
                "entity": "Batch P",
                "scope": {},
                "conditions": [],
                "revision_mode": "source",
                "event": None,
                "anchor_reference": None,
                "direction": None,
                "unit_provenance": "explicit",
                "evidence": {"document_id": "batch_doc", "quote": f"Mean reported: {source_val} m"},
            }
        }
        producer_step = {
            "step_id": "s_calc",
            "recomputed_value": computed_val,
            "recomputed_unit": "m",
            "details": {},
            "output": {"subject": "Batch P", "scope": {}, "conditions": [], "revision": "source"},
        }
        guards = [{"fact_id": "p_raw", "operator": "ge", "value": 12, "unit": "m", "rule_sources": []}]
        return corroboration(
            test={"op": "ge", "args": [{"input": "computed_mean"}, {"const": 12, "unit": "m"}]},
            truth=True,
            refs={"computed_mean": "c_calc"},
            producers={"c_calc": (producer_step, "p_raw")},
            facts=facts,
            guards=guards,
            registry=PHYSICAL_UNITS,
        )

    # Positive case: integer 13 m has rounding interval [12.5, 13.5], strictly >= 12 m -> corroborates computed 13.0 m
    res_pos = _run_corroboration(13, 13.0)
    assert res_pos is not None
    assert res_pos["source_id"] == "p_raw"
    assert res_pos["operator"] == "ge"

    # Boundary case: integer 12 m has rounding interval [11.5, 12.5], touching/crossing >= 12 m -> refuses corroboration
    res_boundary = _run_corroboration(12, 12.3)
    assert res_boundary is None



def test_repair_feedback_preserves_untrusted_draft_and_symbol_map_without_weakening_veto() -> None:
    """Flagged semantic reviews stay unpromoted (validated=None) while giving symbolic reverse mappings and prior draft."""
    from claimlayer.v4.orchestration import ClaimVerifier
    from claimlayer.v4.repair import validation_state

    docs = {
        "note": "Patient weight is 48 kg and factor is 2. Patient sex is female.",
        "rule": "Rule: coefficient 1.0 when female; result = weight * factor.",
    }
    seen_feedbacks: list[dict] = []

    class ReviewThenRepairModel:
        identity = {"provider": "test", "model": "mock-planner"}

        def __init__(self) -> None:
            self.synth_calls = 0

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                # Sorted facts: base_fact->p1, factor_fact->p2, rule_quote->p3, sex_fact->p4
                issues = (
                    [
                        {
                            "kind": "missing_selector",
                            "field": "s1_1",
                            "document_id": "rule",
                            "quote": "Rule: coefficient 1.0 when female; result = weight * factor.",
                            "description": "Step s1_1 relies on female rule without linking p4 selector.",
                        }
                    ]
                    if self.synth_calls == 1
                    else []
                )
                return {"output": {"issues": issues}, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}

            self.synth_calls += 1
            if payload.get("repair_feedback") is not None:
                seen_feedbacks.append(payload["repair_feedback"])

            # On attempt 1 omit sex_fact so Layer 5 is valid and semantic_review catches missing_selector;
            # on attempt 2 supply sex_fact + applicability so both Layer 5 and semantic_review pass.
            facts = [
                {
                    "name": "base_fact", "kind": "literal", "document_id": "note",
                    "quote": "Patient weight is 48 kg", "entity": "Patient", "event": "weight",
                    "concept": "weight", "predicate": "weight", "value": 48, "unit": "kg",
                },
                {
                    "name": "factor_fact", "kind": "literal", "document_id": "note",
                    "quote": "factor is 2.", "entity": "Patient", "event": "factor",
                    "concept": "factor", "predicate": "factor", "value": 2, "unit": None,
                },
                {
                    "name": "rule_quote", "kind": "quote", "document_id": "rule",
                    "quote": "Rule: coefficient 1.0 when female; result = weight * factor.",
                },
            ]
            app = []
            if self.synth_calls > 1:
                facts.append(
                    {
                        "name": "sex_fact", "kind": "literal", "document_id": "note",
                        "quote": "Patient sex is female.", "entity": "Patient", "event": "sex",
                        "concept": "sex", "predicate": "sex", "value": "female", "unit": None,
                    }
                )
                app = [{"fact": "sex_fact", "operator": "eq", "value": "female", "unit": None}]
            return {
                "output": {
                    "facts": facts,
                    "goals": [
                        {
                            "original_quote": "Result is 96 kg.",
                            "kind": "fact",
                            "subject": "Patient",
                            "predicate": "res",
                            "concept": "res",
                            "value": 96,
                            "unit": "kg",
                            "polarity": 1,
                            "revision": "source",
                            "scope": {},
                            "conditions": [],
                            "direct": None,
                            "steps": [
                                {
                                    "name": "calc_res",
                                    "formula": "base_fact * factor_fact",
                                    "unit": "kg",
                                    "rule_sources": ["rule_quote"],
                                    "applicability": app,
                                }
                            ],
                            "missing": [],
                        }
                    ],
                    "assumptions": [],
                    "ambiguities": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    res = ClaimVerifier(model=ReviewThenRepairModel(), max_retries=1, unit_profile="physical", structured_output=False).verify(
        docs, "Result is 96 kg."
    )
    assert res.verification.payload["derivation_status"] == "valid"
    att1 = res.trace["attempts"][0]
    assert att1["status"] == "rejected"
    assert validation_state(att1)["validated"] is None

    assert len(seen_feedbacks) == 1
    fb = seen_feedbacks[0]
    assert "previous_proposal" in fb
    assert "previous_proposal_note" in fb
    assert fb["symbols"]["goals"]["g1"]["steps"]["calc_res"] == "s1_1"
    review_issue = next(i for i in fb["issues"] if i.get("code") == "SEMANTIC_REVIEW_CONCERN")
    assert review_issue["affected_symbol"] == "calc_res"
    assert review_issue["referenced_symbols"] == {"s1_1": "calc_res"}


def test_previous_proposal_omitted_on_repeated_defect_and_fresh_escalation() -> None:
    """Surgical previous_proposal is withheld when forcing a clean rebuild (repeated_defect or fresh_escalation)."""
    from claimlayer.v4.orchestration import ClaimVerifier

    docs = {"note": "Patient age is 48 years."}
    seen: list[tuple[str, dict]] = []

    class RepeatBadModel:
        identity = {"provider": "test", "model": "fast"}

        def complete(self, system, payload, *, response_format=None):
            if payload.get("repair_feedback") is not None:
                seen.append(("fast", payload["repair_feedback"]))
            return {
                "output": {
                    "facts": [{"name": "a", "kind": "literal", "document_id": "note", "quote": "Patient age is 48 years", "entity": "p", "concept": "age", "value": 99, "unit": "years"}],
                    "goals": [{"original_quote": "Age is 48 years.", "subject": "p", "predicate": "age", "concept": "age", "value": 48, "unit": "years", "direct": "a", "steps": [], "missing": []}],
                    "assumptions": [],
                    "ambiguities": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }

    class RescueFreshModel:
        identity = {"provider": "test", "model": "repair"}

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            if payload.get("repair_feedback") is not None:
                seen.append(("fresh_repair", payload["repair_feedback"]))
            return {
                "output": {
                    "facts": [{"name": "a", "kind": "literal", "document_id": "note", "quote": "Patient age is 48 years", "entity": "p", "event": "age", "concept": "age", "value": 48, "unit": "years"}],
                    "goals": [{"original_quote": "Age is 48 years.", "subject": "p", "predicate": "age", "concept": "age", "event": "age", "value": 48, "unit": "years", "requested_unit": "years", "direct": "a", "steps": [], "missing": []}],
                    "assumptions": [],
                    "ambiguities": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }

    # 1. Repeated identical defect on retry -> attempt 3 omits previous_proposal
    ClaimVerifier(model=RepeatBadModel(), max_retries=2, unit_profile="physical", structured_output=False).verify(docs, "Age is 48 years.")
    assert "previous_proposal" in seen[0][1]
    assert "previous_proposal" not in seen[1][1]

    seen.clear()

    # 2. Fresh task escalation -> omits previous_proposal
    res_fresh = ClaimVerifier(
        model=RepeatBadModel(),
        repair_model=RescueFreshModel(),
        allow_fresh_task_on_escalation=True,
        max_retries=1,
        unit_profile="physical",
        structured_output=False,
    ).verify(docs, "Age is 48 years.")
    assert res_fresh.verification.payload["derivation_status"] == "valid"
    assert "previous_proposal" not in seen[0][1]


def test_actionable_diagnostics_for_constant_guarded_formula_and_disconnected_sinks() -> None:
    """compile_named surfaces explicit choose(...) repair guidance instead of cryptic generic errors."""
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.intermediate import compile_named

    context = {
        "original_claim": "Value is 200 EUR.",
        "sources": [{"document": {"document_id": "d", "text": "Mean is 13 m. Rule: >= 12 m -> 200 EUR."}, "revision": "r1"}],
    }

    # Case A: constant formula carrying applicability guard
    with pytest.raises(ContractError) as exc_const:
        compile_named(
            {
                "facts": [
                    {"name": "mean_len", "kind": "literal", "document_id": "d", "quote": "Mean is 13 m.", "entity": "B", "concept": "len", "value": 13, "unit": "m"},
                    {"name": "r", "kind": "quote", "document_id": "d", "quote": "Rule: >= 12 m -> 200 EUR."},
                ],
                "goals": [
                    {
                        "subject": "B",
                        "predicate": "val",
                        "concept": "val",
                        "value": 200,
                        "unit": "EUR",
                        "steps": [
                            {
                                "name": "allowance",
                                "formula": "qty(200, 'EUR')",
                                "unit": "EUR",
                                "rule_sources": ["r"],
                                "applicability": [{"fact": "mean_len", "operator": "ge", "value": 12, "unit": "m"}],
                            }
                        ],
                    }
                ],
            },
            context,
        )
    assert "choose(condition, yes, no)" in str(exc_const.value)

    # Case B: disconnected final sinks ['bmi', 'crcl']
    with pytest.raises(ContractError) as exc_sinks:
        compile_named(
            {
                "facts": [
                    {"name": "w", "kind": "literal", "document_id": "d", "quote": "Mean is 13 m.", "entity": "B", "concept": "w", "value": 13, "unit": "m"},
                    {"name": "r", "kind": "quote", "document_id": "d", "quote": "Rule: >= 12 m -> 200 EUR."},
                ],
                "goals": [
                    {
                        "subject": "B",
                        "predicate": "val",
                        "concept": "val",
                        "value": 200,
                        "unit": "EUR",
                        "steps": [
                            {"name": "bmi", "formula": "w + qty(1, 'm')", "unit": "m", "rule_sources": ["r"]},
                            {"name": "crcl", "formula": "w * qty(2, '1')", "unit": "m", "rule_sources": ["r"]},
                        ],
                    }
                ],
            },
            context,
        )
    msg = str(exc_sinks.value)
    assert "['bmi', 'crcl']" in msg
    assert "choose(...)" in msg



def test_unused_source_observation_guard_and_paired_alias_exemption() -> None:
    """Layer 5 rejects unused selector observations on valid proofs while allowing paired same-concept or incomplete facts."""
    from claimlayer.v4.orchestration import ClaimVerifier

    docs = {
        "note": "Patient weight is 48 kg and factor is 2. Patient sex is man.",
        "rule": "Rule: coefficient 1.0 when male; result = weight * factor.",
    }
    seen_issues: list[list[dict]] = []

    class OrphanThenPairedModel:
        identity = {"provider": "test", "model": "mock"}

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}
            self.calls += 1
            if payload.get("repair_feedback") is not None:
                fb = payload["repair_feedback"]
                seen_issues.append(fb.get("issues", []) if isinstance(fb, dict) else fb)

            facts = [
                {
                    "name": "base_fact", "kind": "literal", "document_id": "note",
                    "quote": "Patient weight is 48 kg", "entity": "Patient", "event": "weight",
                    "concept": "weight", "predicate": "weight", "value": 48, "unit": "kg",
                },
                {
                    "name": "factor_fact", "kind": "literal", "document_id": "note",
                    "quote": "factor is 2.", "entity": "Patient", "event": "factor",
                    "concept": "factor", "predicate": "factor", "value": 2, "unit": None,
                },
                {
                    "name": "rule_quote", "kind": "quote", "document_id": "rule",
                    "quote": "Rule: coefficient 1.0 when male; result = weight * factor.",
                },
                {
                    "name": "sex_lit", "kind": "literal", "document_id": "note",
                    "quote": "Patient sex is man.", "entity": "Patient", "event": "sex",
                    "concept": "biological sex", "predicate": "sex_lit", "value": "man", "unit": None,
                },
            ]
            app = []
            if self.calls > 1:
                facts.append(
                    {
                        "name": "sex_interp", "kind": "interpreted", "document_id": "note",
                        "quote": "Patient sex is man.", "entity": "Patient", "event": "sex",
                        "concept": "biological sex", "predicate": "sex_interp", "value": "male", "unit": None,
                    }
                )
                app = [{"fact": "sex_interp", "operator": "eq", "value": "male", "unit": None}]

            return {
                "output": {
                    "facts": facts,
                    "goals": [
                        {
                            "original_quote": "Result is 96 kg.",
                            "kind": "fact",
                            "subject": "Patient",
                            "predicate": "res",
                            "concept": "res",
                            "value": 96,
                            "unit": "kg",
                            "polarity": 1,
                            "revision": "source",
                            "scope": {},
                            "conditions": [],
                            "direct": None,
                            "steps": [
                                {
                                    "name": "calc_res",
                                    "formula": "base_fact * factor_fact",
                                    "unit": "kg",
                                    "rule_sources": ["rule_quote"],
                                    "applicability": app,
                                }
                            ],
                            "missing": [],
                        }
                    ],
                    "assumptions": [],
                    "ambiguities": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    res = ClaimVerifier(model=OrphanThenPairedModel(), max_retries=1, unit_profile="physical", structured_output=False).verify(
        docs, "Result is 96 kg."
    )
    assert res.verification.payload["derivation_status"] == "valid"
    assert len(seen_issues) == 1
    unused = [i for i in seen_issues[0] if i.get("code") == "UNUSED_SOURCE_OBSERVATION"]
    assert len(unused) == 1
    assert unused[0]["referenced_symbols"] == {"p4": "sex_lit"}

    # Incomplete derivation leaving extracted facts unused must remain incomplete (never invalidated)
    class IncompleteUnusedModel:
        identity = {"provider": "test", "model": "mock"}

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}
            return {
                "output": {
                    "facts": [
                        {
                            "name": "base_fact", "kind": "literal", "document_id": "note",
                            "quote": "Patient weight is 48 kg", "entity": "Patient", "event": "weight",
                            "concept": "weight", "predicate": "weight", "value": 48, "unit": "kg",
                        }
                    ],
                    "goals": [
                        {
                            "original_quote": "Result is 96 kg.",
                            "kind": "fact",
                            "subject": "Patient",
                            "predicate": "res",
                            "concept": "res",
                            "value": 96,
                            "unit": "kg",
                            "polarity": 1,
                            "revision": "source",
                            "scope": {},
                            "conditions": [],
                            "direct": None,
                            "steps": [],
                            "missing": ["missing multiplier"],
                        }
                    ],
                    "assumptions": [],
                    "ambiguities": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }

    res_inc = ClaimVerifier(model=IncompleteUnusedModel(), max_retries=0, unit_profile="physical", structured_output=False).verify(
        docs, "Result is 96 kg."
    )
    assert res_inc.verification.payload["derivation_status"] == "incomplete"
    assert not any(i.get("code") == "UNUSED_SOURCE_OBSERVATION" for i in res_inc.verification.payload["issues"])



def test_min_max_and_conditional_extremum_idioms_normalize_to_equivalent_guards() -> None:
    """Two-operand min/max and equivalent choose(a < b, a, b) idioms produce equal certificates while keeping discontinuous cutoffs distinct."""
    from claimlayer.v4.equivalence import certify, equivalent
    from claimlayer.v4.obligations import REVIEW_PROMPT

    assert "response_kind is abstention" in REVIEW_PROMPT and "is_present" in REVIEW_PROMPT

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    docs = {"d": "Rule: selected weight uses min/max. IBW is 48 kg and actual weight is 58 kg. Cut is 50."}

    def _cert_for(expr: dict, val: float, op_name: str, *, unit: str | None = "kg"):
        ctx = build_context(docs, f"Result is {val} {unit or ''}".strip() + ".")
        ctx = bind_objective(ctx, {"question": "Selected?", "value_type": "number"}, "answer", None, "unit_fp")
        task = capture_task(
            {"goals": [{"goal_id": "g1", "original_quote": f"Result is {val} {unit or ''}".strip() + ".", "subject": "p", "predicate": "sel", "value": val, "unit": unit}]},
            ctx,
            PRODUCER,
            unit_registry=PHYSICAL_UNITS,
        )
        prem = build_premises(
            [
                {"claim_id": "p_ibw", "kind": "literal", "document_id": "d", "quote": "IBW is 48 kg", "entity": "p", "event": "IBW", "concept": "ibw", "predicate": "ibw", "value": 48, "unit": "kg"},
                {"claim_id": "p_wt", "kind": "literal", "document_id": "d", "quote": "actual weight is 58 kg", "entity": "p", "event": "weight", "concept": "wt", "predicate": "wt", "value": 58, "unit": "kg"},
                {"claim_id": "p_rule", "kind": "quote", "document_id": "d", "quote": "Rule: selected weight uses min/max."},
            ],
            ctx,
            task,
            profile,
            PRODUCER,
        )
        plan = capture_plan(
            {
                "proposed_operations": [{"name": op_name, "inputs": ["a", "b"], "output_type": "number", "output_unit": unit, "expression": expr}],
                "plans": [{"goal_id": "g1", "conclusion_id": "c1", "missing_premises": [], "steps": [{"step_id": "s1", "operation": op_name, "premises": ["p_ibw", "p_wt"], "rule_sources": ["p_rule"], "applicability": [], "conclusion_id": "c1", "parameters": {}, "output": {"subject": "p", "predicate": "sel", "revision": "source", "scope": {}, "conditions": []}}]}],
            },
            task,
            prem,
            PRODUCER,
        )
        vp = verify_derivation(ctx, task, prem, plan, profile=profile).payload
        certify(vp, plan.payload, PHYSICAL_UNITS)
        return vp["goals"][0]["operation_certificate"]

    # 1. All 2-operand min variants must be mutually equivalent
    c_min = _cert_for({"op": "min", "args": [{"input": "a"}, {"input": "b"}]}, 48, "op_min")
    c_if_lt = _cert_for({"op": "if", "args": [{"op": "lt", "args": [{"input": "a"}, {"input": "b"}]}, {"input": "a"}, {"input": "b"}]}, 48, "op_if_lt")
    c_if_le = _cert_for({"op": "if", "args": [{"op": "le", "args": [{"input": "a"}, {"input": "b"}]}, {"input": "a"}, {"input": "b"}]}, 48, "op_if_le")
    c_if_gt_sw = _cert_for({"op": "if", "args": [{"op": "gt", "args": [{"input": "b"}, {"input": "a"}]}, {"input": "a"}, {"input": "b"}]}, 48, "op_if_gt_sw")
    assert equivalent(c_min, c_if_lt) is True
    assert equivalent(c_min, c_if_le) is True
    assert equivalent(c_min, c_if_gt_sw) is True

    # 2. All 2-operand max variants must be mutually equivalent
    c_max = _cert_for({"op": "max", "args": [{"input": "a"}, {"input": "b"}]}, 58, "op_max")
    c_max_gt = _cert_for({"op": "if", "args": [{"op": "gt", "args": [{"input": "a"}, {"input": "b"}]}, {"input": "a"}, {"input": "b"}]}, 58, "op_max_gt")
    c_max_ge = _cert_for({"op": "if", "args": [{"op": "ge", "args": [{"input": "a"}, {"input": "b"}]}, {"input": "a"}, {"input": "b"}]}, 58, "op_max_ge")
    assert equivalent(c_max, c_max_gt) is True
    assert equivalent(c_max, c_max_ge) is True
    assert equivalent(c_min, c_max) is False

    # 3. Discontinuous step function: strict < vs <= stay NOT equivalent, symmetric a < b vs b > a match
    c_disc_lt = _cert_for({"op": "if", "args": [{"op": "lt", "args": [{"input": "a"}, {"input": "b"}]}, {"const": 100}, {"const": 200}]}, 100, "op_d_lt", unit=None)
    c_disc_le = _cert_for({"op": "if", "args": [{"op": "le", "args": [{"input": "a"}, {"input": "b"}]}, {"const": 100}, {"const": 200}]}, 100, "op_d_le", unit=None)
    c_disc_gt_sym = _cert_for({"op": "if", "args": [{"op": "gt", "args": [{"input": "b"}, {"input": "a"}]}, {"const": 100}, {"const": 200}]}, 100, "op_d_gt", unit=None)
    assert equivalent(c_disc_lt, c_disc_le) is False
    assert equivalent(c_disc_lt, c_disc_gt_sym) is True


def test_dimensionless_and_guarded_constant_helper_steps_compile_and_verify() -> None:
    """Consumed dimensionless/guarded constant helpers propagate rules and applicability through Layer 5 and give specific formula errors."""
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.intermediate import compile_named, formula_tree

    # 1. formula_tree scalar/null handling and step-scoped diagnostics
    with pytest.raises(ContractError):
        formula_tree("qty(1.0, null)", allow_quantity=True)
    expr, args = formula_tree("x * qty(1.0, null)")
    assert args == ["x"]
    assert expr["args"][1] == {"const": 1.0}
    with pytest.raises(ContractError) as exc_qty:
        formula_tree("qty(1.0, '')", step_name="coef")
    assert str(exc_qty.value).startswith("coef: Invalid qty(...)")
    with pytest.raises(ContractError) as exc_fn:
        formula_tree("foo(x)", step_name="s1")
    assert str(exc_fn.value).startswith("s1: Unsupported function 'foo'")

    docs = {
        "note": "Patient weight is 48 kg. Patient sex is man.",
        "rule": "Rule: male coefficient = 1.0; CrCl = weight * gender_coeff.",
    }
    ctx = build_context(docs, "Result is 48 kg.")
    ctx = bind_objective(ctx, {"question": "Result?", "value_type": "number"}, "answer", None, "unit_fp")
    sources = ctx.payload["sources"]

    # 2. Guarded dimensionless constant ('1.0' and 'qty(1.0, null)') propagates rules & applicability cleanly
    for const_formula in ("1.0", "qty(1.0, null)"):
        compiled, trace = compile_named(
            {
                "facts": [
                    {"name": "patient_weight_kg", "kind": "literal", "document_id": "note", "quote": "Patient weight is 48 kg.", "entity": "patient", "event": "", "concept": "weight", "value": 48, "unit": "kg"},
                    {"name": "patient_sex", "kind": "literal", "document_id": "note", "quote": "Patient sex is man.", "entity": "patient", "event": "", "concept": "gender", "value": "man", "unit": None},
                    {"name": "rule_male", "kind": "quote", "document_id": "rule", "quote": "male coefficient = 1.0"},
                    {"name": "rule_crcl", "kind": "quote", "document_id": "rule", "quote": "CrCl = weight * gender_coeff."},
                ],
                "goals": [
                    {
                        "subject": "patient",
                        "predicate": "crcl",
                        "concept": "crcl",
                        "value": 48,
                        "unit": "kg",
                        "steps": [
                            {
                                "name": "gender_coeff",
                                "formula": const_formula,
                                "unit": None,
                                "rule_sources": ["rule_male"],
                                "applicability": [{"fact": "patient_sex", "operator": "eq", "value": "man", "unit": None}],
                            },
                            {
                                "name": "crcl",
                                "formula": "patient_weight_kg * gender_coeff",
                                "unit": "kg",
                                "rule_sources": ["rule_crcl"],
                            },
                        ],
                    }
                ],
            },
            {"sources": sources, "original_claim": "Result is 48 kg."},
        )
        assert "gender_coeff" in trace["goals"]["g1"]["bound_quantities"]
        step = compiled["plans"][0]["steps"][0]
        assert len(step["applicability"]) == 1
        assert set(step["rule_sources"]) == {"p3", "p4"}

        task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=PHYSICAL_UNITS)
        prem = build_premises(compiled["premises"], ctx, task, DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS), PRODUCER)
        plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
        vp = verify_derivation(ctx, task, prem, plan, profile=DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)).payload
        assert vp["derivation_status"] == "valid"
        assert vp["goals"][0]["formal_comparison"] == "satisfied"
        assert vp["goals"][0]["proof"]["applicability_leaves"] == [trace["facts"]["patient_sex"]]
        assert not any(i.get("code") == "UNUSED_SOURCE_OBSERVATION" for i in vp["issues"])

    # 3. Guarded constant inlined inside choose(...) branch must fail loudly
    with pytest.raises(ContractError) as exc_branch:
        compile_named(
            {
                "facts": [
                    {"name": "patient_weight_kg", "kind": "literal", "document_id": "note", "quote": "Patient weight is 48 kg.", "entity": "patient", "event": "", "concept": "weight", "value": 48, "unit": "kg"},
                    {"name": "patient_sex", "kind": "literal", "document_id": "note", "quote": "Patient sex is man.", "entity": "patient", "event": "", "concept": "gender", "value": "man", "unit": None},
                    {"name": "rule_male", "kind": "quote", "document_id": "rule", "quote": "male coefficient = 1.0"},
                    {"name": "rule_crcl", "kind": "quote", "document_id": "rule", "quote": "CrCl = weight * gender_coeff."},
                ],
                "goals": [
                    {
                        "subject": "patient",
                        "predicate": "crcl",
                        "concept": "crcl",
                        "value": 48,
                        "unit": "kg",
                        "steps": [
                            {
                                "name": "gender_coeff",
                                "formula": "qty(1.0, null)",
                                "unit": None,
                                "rule_sources": ["rule_male"],
                                "applicability": [{"fact": "patient_sex", "operator": "eq", "value": "man", "unit": None}],
                            },
                            {
                                "name": "crcl",
                                "formula": "choose(patient_weight_kg > qty(40, 'kg'), patient_weight_kg * gender_coeff, patient_weight_kg)",
                                "unit": "kg",
                                "rule_sources": ["rule_crcl"],
                            },
                        ],
                    }
                ],
            },
            {"sources": sources, "original_claim": "Result is 48 kg."},
        )
    assert "guarded constant cannot be inlined into a choose(...) branch" in str(exc_branch.value)


def test_untaken_choose_branch_prunes_dead_guards_and_rule_obligations() -> None:
    """Untaken choose(...) arms never leak dead guards or dead rules/inputs into certificates or cross-turn obligations."""
    from claimlayer.v4.intermediate import compile_named

    docs = {
        "note": "Patient BMI is 18.0 kg/m2, height is 64 in, actual weight is 48 kg.",
        "rule": (
            "Rule BMI: bmi = weight / (height * height).\n"
            "Rule IBW: IBW = 50 kg + 2.3 kg * ((height - 60 in) / 1 in).\n"
            "Rule SEL: If bmi < 18.5 kg/m2 then actual weight else min(IBW, actual_weight)."
        ),
    }
    base_ctx = build_context(docs, "Selected weight is 48 kg.")
    base_ctx = bind_objective(base_ctx, {"question": "Selected weight?", "value_type": "number"}, "answer", None, "unit_fp")
    sources = base_ctx.payload["sources"]
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)

    common_facts = [
        {"name": "patient_bmi", "kind": "literal", "document_id": "note", "quote": "BMI is 18.0 kg/m2", "entity": "patient", "event": "", "concept": "bmi", "value": 18.0, "unit": "kg/m2"},
        {"name": "patient_weight", "kind": "literal", "document_id": "note", "quote": "actual weight is 48 kg", "entity": "patient", "event": "", "concept": "weight", "value": 48, "unit": "kg"},
        {"name": "rule_sel", "kind": "quote", "document_id": "rule", "quote": "Rule SEL: If bmi < 18.5 kg/m2 then actual weight else min(IBW, actual_weight)."},
    ]

    def _compile_and_certify(facts, steps, claim_val=48):
        compiled, trace = compile_named(
            {
                "facts": facts,
                "goals": [
                    {
                        "subject": "patient",
                        "predicate": "selected_weight",
                        "concept": "selected_weight",
                        "value": claim_val,
                        "unit": "kg",
                        "steps": steps,
                    }
                ],
            },
            {"sources": sources, "original_claim": "Selected weight is 48 kg."},
        )
        task = capture_task(compiled["task"], base_ctx, PRODUCER, unit_registry=PHYSICAL_UNITS)
        prem = build_premises(compiled["premises"], base_ctx, task, profile, PRODUCER)
        plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
        vp = verify_derivation(base_ctx, task, prem, plan, profile=profile).payload
        certify(vp, plan.payload, PHYSICAL_UNITS)
        return compiled, trace, task, prem, plan, vp

    # Plan A eagerly computes untaken ibw (citing rule_ibw and patient_height) and abw_normal = min(ibw, patient_weight)
    facts_a = common_facts + [
        {"name": "patient_height", "kind": "literal", "document_id": "note", "quote": "height is 64 in", "entity": "patient", "event": "", "concept": "height", "value": 64, "unit": "in"},
        {"name": "rule_ibw", "kind": "quote", "document_id": "rule", "quote": "Rule IBW: IBW = 50 kg + 2.3 kg * ((height - 60 in) / 1 in)."},
    ]
    steps_a = [
        {"name": "ibw", "formula": "qty(50, 'kg') + qty(2.3, 'kg') * ((patient_height - qty(60, 'in')) / qty(1, 'in'))", "unit": "kg", "rule_sources": ["rule_ibw"]},
        {"name": "abw_normal", "formula": "min(ibw, patient_weight)", "unit": "kg", "rule_sources": ["rule_sel"]},
        {"name": "selected_wt", "formula": "choose(patient_bmi < qty(18.5, 'kg/m2'), patient_weight, abw_normal)", "unit": "kg", "rule_sources": ["rule_sel"]},
    ]
    _, trace_a, task_a, prem_a, plan_a, vp_a = _compile_and_certify(facts_a, steps_a)

    # Plan B evaluates only the active underweight arm without ibw / min
    steps_b = [
        {"name": "selected_wt", "formula": "choose(patient_bmi < qty(18.5, 'kg/m2'), patient_weight, patient_weight)", "unit": "kg", "rule_sources": ["rule_sel"]},
    ]
    _, _, _, _, _, vp_b = _compile_and_certify(common_facts, steps_b)

    row_a, row_b = vp_a["goals"][0], vp_b["goals"][0]
    assert row_a["derivation_status"] == "valid"
    assert row_b["derivation_status"] == "valid"
    cert_a, cert_b = row_a["operation_certificate"], row_b["operation_certificate"]
    assert cert_a["form"] == cert_b["form"]
    assert equivalent(cert_a, cert_b) is True

    # rule_ibw and patient_height belong only to the untaken branch -> pruned from active_leaves and prior obligations
    rule_ibw_id = trace_a["facts"]["rule_ibw"]
    height_id = trace_a["facts"]["patient_height"]
    assert rule_ibw_id not in cert_a["active_leaves"]["rule_leaves"]
    assert height_id not in cert_a["active_leaves"]["operand_leaves"]

    prev_ver = VerificationReceipt.create(
        dict(
            derivation_status="valid",
            semantic_review="no_objection",
            goals=[dict(goal_id="g1", derivation_status="valid", target=task_a.payload["goals"][0], conclusion=row_a["conclusion"], operation_certificate=cert_a, proof=row_a["proof"])],
            evidence_checks=prem_a.payload["admitted"],
        ),
        producer=PRODUCER,
        parents=[base_ctx],
    )
    prev_dec = DecisionReceipt.create(dict(disposition="INFORM", authorized=False), producer=PRODUCER, parents=[base_ctx, prev_ver])
    prev_res = GateResult(base_ctx, task_a, prem_a, plan_a, prev_ver, prev_dec, {})
    next_ctx = bind_objective(base_ctx, {"question": "Selected weight?", "value_type": "number"}, "answer", prev_res, "unit_fp")
    prior = next_ctx.payload["continuity"]["prior"]
    prior_rules = [item["rule_excerpt"] for item in prior if item["kind"] == "rule"]
    assert prior_rules == ["Rule SEL: If bmi < 18.5 kg/m2 then actual weight else min(IBW, actual_weight)."]
    assert all(item.get("field") != "patient_height" for item in prior if item["kind"] == "input")

    # Negative soundness: different branch cutoff or taking the opposite branch MUST remain non-equivalent
    steps_c = [
        {"name": "selected_wt", "formula": "choose(patient_bmi < qty(19.0, 'kg/m2'), patient_weight, patient_weight)", "unit": "kg", "rule_sources": ["rule_sel"]},
    ]
    _, _, _, _, _, vp_c = _compile_and_certify(common_facts, steps_c)
    assert equivalent(cert_a, vp_c["goals"][0]["operation_certificate"]) is False


def test_validation_state_handles_bound_quantity_helper_steps() -> None:
    """validation_state must not KeyError on constant helper steps inlined into compiled steps via bound_quantities."""
    from copy import deepcopy
    from claimlayer.v4.intermediate import compile_named
    from claimlayer.v4.repair import validation_state

    docs = {
        "note": "Patient baseline points is 50. Patient immunocompromised status is No.",
        "rule": "Rule: If no immunocompromise then +0 points; score = baseline + pts_history.",
    }
    ctx = build_context(docs, "Score is 50.")
    ctx = bind_objective(ctx, {"question": "Score?", "value_type": "number"}, "answer", None, "unit_fp")
    raw_proposal = {
        "facts": [
            {"name": "patient_base", "kind": "literal", "document_id": "note", "quote": "Patient baseline points is 50.", "entity": "patient", "event": "", "concept": "baseline", "value": 50, "unit": None},
            {"name": "immuno", "kind": "literal", "document_id": "note", "quote": "Patient immunocompromised status is No.", "entity": "patient", "event": "", "concept": "immuno", "value": "No", "unit": None},
            {"name": "rule_hist", "kind": "quote", "document_id": "rule", "quote": "If no immunocompromise then +0 points"},
            {"name": "rule_sum", "kind": "quote", "document_id": "rule", "quote": "score = baseline + pts_history"},
        ],
        "goals": [
            {
                "subject": "patient",
                "predicate": "score",
                "concept": "score",
                "value": 50,
                "unit": None,
                "steps": [
                    {
                        "name": "pts_history",
                        "formula": "0",
                        "unit": None,
                        "rule_sources": ["rule_hist"],
                        "applicability": [{"fact": "immuno", "operator": "eq", "value": "No", "unit": None}],
                    },
                    {
                        "name": "total_score",
                        "formula": "patient_base + pts_history",
                        "unit": None,
                        "rule_sources": ["rule_sum"],
                    },
                ],
            }
        ],
    }
    compiled, trace = compile_named(raw_proposal, {"sources": ctx.payload["sources"], "original_claim": "Score is 50."})
    assert "pts_history" not in trace["goals"]["g1"]["steps"]
    assert trace["goals"]["g1"]["bound_quantities"] == {"pts_history": ["total_score"]}

    task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=PHYSICAL_UNITS)
    prem = build_premises(compiled["premises"], ctx, task, DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS), PRODUCER)
    plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
    vp = verify_derivation(ctx, task, prem, plan, profile=DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)).payload
    assert vp["derivation_status"] == "valid"

    event = {
        "raw_proposal": deepcopy(raw_proposal),
        "compilation": trace,
        "verification": {"payload": {**vp, "semantic_review": "no_objection"}},
        "artifacts": {
            "task": task.to_dict(),
            "premises": {"payload": {"admitted": deepcopy(prem.payload["admitted"])}},
        },
    }
    state = validation_state(event)
    req_g1 = state["validated"]["required"]["g1"]
    assert ["rule_sources", "rule_hist"] in req_g1
    assert ["rule_sources", "rule_sum"] in req_g1
    assert ["applicability", {"fact": "immuno", "operator": "eq", "value": "No", "unit": None}] in req_g1
    assert len(req_g1) == len({repr(x) for x in req_g1})


def _run_named_plan(docs: dict[str, str], claim_text: str, question: str, raw_proposal: dict):
    from claimlayer.v4.intermediate import compile_named

    ctx = build_context(docs, claim_text)
    ctx = bind_objective(ctx, {"question": question, "value_type": "number"}, "answer", None, "unit_fp")
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    compiled, trace = compile_named(raw_proposal, {"sources": ctx.payload["sources"], "original_claim": claim_text})
    task = capture_task(compiled["task"], ctx, PRODUCER, unit_registry=PHYSICAL_UNITS)
    prem = build_premises(compiled["premises"], ctx, task, profile, PRODUCER)
    plan = capture_plan({"proposed_operations": compiled["proposed_operations"], "plans": compiled["plans"]}, task, prem, PRODUCER)
    vp = verify_derivation(ctx, task, prem, plan, profile=profile).payload
    certify(vp, plan.payload, PHYSICAL_UNITS)
    return compiled, trace, task, prem, plan, vp


def test_score_points_dimensionless_equivalence_and_physical_strictness() -> None:
    """score_points labels (points/criteria) are compatible and equivalent with scalar None, while physical units stay strict."""
    from claimlayer.v4.quantities import equal_quantities
    from claimlayer.v4.reconstruction import ExpressionError, evaluate_expression
    from claimlayer.v4.semantic_identity import same_value

    assert equal_quantities({"value": 1.5, "unit": "points"}, {"value": 1.5, "unit": None}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 1, "unit": "criteria"}, {"value": 1, "unit": None}, PHYSICAL_UNITS) is True
    assert same_value({"value": 2, "unit": "pts"}, {"value": 2, "unit": None}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 3, "unit": "m"}, {"value": 3, "unit": None}, PHYSICAL_UNITS) is False
    assert equal_quantities({"value": 10, "unit": "mEq/L"}, {"value": 10, "unit": "mmol/L"}, PHYSICAL_UNITS) is False

    val, unit = evaluate_expression(
        {"op": "add", "args": [{"input": "a"}, {"const": 0}]},
        {"a": 1.5},
        units_env={"a": "points"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
        exact=True,
    )
    assert val == 1.5 and unit == "points"
    with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
        evaluate_expression(
            {"op": "add", "args": [{"input": "a"}, {"const": 0}]},
            {"a": 3},
            units_env={"a": "m"},
            unit_registry=PHYSICAL_UNITS,
            return_unit=True,
            exact=True,
        )

    docs = {
        "note": "Patient symptom score is 1.5 points.",
        "rule": "Total score = symptom score + 0.",
    }
    base_facts = [
        {"name": "sym", "kind": "literal", "document_id": "note", "quote": "symptom score is 1.5 points", "entity": "patient", "event": "", "concept": "sym", "value": 1.5, "unit": "points"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "Total score = symptom score + 0."},
    ]
    _, _, _, _, _, vp_a = _run_named_plan(
        docs,
        "Total is 1.5 points.",
        "Score?",
        {
            "facts": base_facts,
            "goals": [{"subject": "patient", "predicate": "score", "concept": "score", "value": 1.5, "unit": "points", "steps": [{"name": "total", "formula": "sym + 0", "unit": "points", "rule_sources": ["r1"]}]}],
        },
    )
    _, _, _, _, _, vp_b = _run_named_plan(
        docs,
        "Total is 1.5.",
        "Score?",
        {
            "facts": base_facts,
            "goals": [{"subject": "patient", "predicate": "score", "concept": "score", "value": 1.5, "unit": None, "steps": [{"name": "total", "formula": "sym + 0", "unit": None, "rule_sources": ["r1"]}]}],
        },
    )
    cert_a = vp_a["goals"][0]["operation_certificate"]
    cert_b = vp_b["goals"][0]["operation_certificate"]
    assert cert_a["form"] == cert_b["form"]
    assert equivalent(cert_a, cert_b) is True


def test_demorgan_conjunction_flattening_and_eq_guard_unification() -> None:
    """False disjunctions flatten via De Morgan to match nested branches, while true disjunctions stay unflattened; static/dynamic eq guards unify."""
    docs = {
        "note": "Patient temperature is 37 °C. Patient has CKD: Yes.",
        "rule": "SIRS temp criterion = 1 if T > 38 °C or T < 36 °C else 0. CKD points = 2 if CKD else 0.",
    }
    facts = [
        {"name": "temp", "kind": "literal", "document_id": "note", "quote": "Patient temperature is 37 °C.", "entity": "patient", "event": "", "concept": "temperature", "value": 37, "unit": "degC"},
        {"name": "ckd", "kind": "literal", "document_id": "note", "quote": "Patient has CKD: Yes.", "entity": "patient", "event": "", "concept": "ckd", "value": "Yes", "unit": None},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "SIRS temp criterion = 1 if T > 38 °C or T < 36 °C else 0."},
        {"name": "r2", "kind": "quote", "document_id": "rule", "quote": "CKD points = 2 if CKD else 0."},
    ]
    _, _, _, _, _, vp_or_false = _run_named_plan(
        docs,
        "Temp score is 0.",
        "Temp score?",
        {"facts": [facts[0], facts[2]],
         "goals": [{"subject": "patient", "predicate": "t_score", "concept": "t_score", "value": 0, "unit": None, "steps": [
             {"name": "s", "formula": "choose(either(temp > qty(38, 'degC'), temp < qty(36, 'degC')), 1, 0)", "unit": None, "rule_sources": ["r1"]}
         ]}]},
    )
    _, _, _, _, _, vp_nested = _run_named_plan(
        docs,
        "Temp score is 0.",
        "Temp score?",
        {"facts": [facts[0], facts[2]],
         "goals": [{"subject": "patient", "predicate": "t_score", "concept": "t_score", "value": 0, "unit": None, "steps": [
             {"name": "s", "formula": "choose(temp > qty(38, 'degC'), 1, choose(temp < qty(36, 'degC'), 1, 0))", "unit": None, "rule_sources": ["r1"]}
         ]}]},
    )
    _, _, _, _, _, vp_diff_cut = _run_named_plan(
        docs,
        "Temp score is 0.",
        "Temp score?",
        {"facts": [facts[0], facts[2]],
         "goals": [{"subject": "patient", "predicate": "t_score", "concept": "t_score", "value": 0, "unit": None, "steps": [
             {"name": "s", "formula": "choose(temp > qty(38.5, 'degC'), 1, choose(temp < qty(36, 'degC'), 1, 0))", "unit": None, "rule_sources": ["r1"]}
         ]}]},
    )
    c_or = vp_or_false["goals"][0]["operation_certificate"]
    c_nest = vp_nested["goals"][0]["operation_certificate"]
    c_diff = vp_diff_cut["goals"][0]["operation_certificate"]
    assert c_or["form"] == c_nest["form"]
    assert equivalent(c_or, c_nest) is True
    assert equivalent(c_or, c_diff) is False

    # When `either(...)` is True, it is a disjunction and MUST NOT match single-branch `temp > 38`.
    docs_hi = {
        "note": "Patient temperature is 39 °C.",
        "rule": "SIRS temp criterion = 1 if T > 38 °C or T < 36 °C else 0.",
    }
    facts_hi = [
        {"name": "temp", "kind": "literal", "document_id": "note", "quote": "Patient temperature is 39 °C.", "entity": "patient", "event": "", "concept": "temperature", "value": 39, "unit": "degC"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "SIRS temp criterion = 1 if T > 38 °C or T < 36 °C else 0."},
    ]
    _, _, _, _, _, vp_disj = _run_named_plan(
        docs_hi,
        "Temp score is 1.",
        "Temp score?",
        {"facts": facts_hi, "goals": [{"subject": "patient", "predicate": "t_score", "concept": "t_score", "value": 1, "unit": None, "steps": [{"name": "s", "formula": "choose(either(temp > qty(38, 'degC'), temp < qty(36, 'degC')), 1, 0)", "unit": None, "rule_sources": ["r1"]}]}]},
    )
    _, _, _, _, _, vp_single = _run_named_plan(
        docs_hi,
        "Temp score is 1.",
        "Temp score?",
        {"facts": facts_hi, "goals": [{"subject": "patient", "predicate": "t_score", "concept": "t_score", "value": 1, "unit": None, "steps": [{"name": "s", "formula": "choose(temp > qty(38, 'degC'), 1, 0)", "unit": None, "rule_sources": ["r1"]}]}]},
    )
    assert equivalent(vp_disj["goals"][0]["operation_certificate"], vp_single["goals"][0]["operation_certificate"]) is False

    # Static applicability eq guard and dynamic choose(ckd == 'Yes', ...) unify to the same guard key.
    _, _, _, _, _, vp_static = _run_named_plan(
        docs,
        "CKD score is 2.",
        "CKD score?",
        {
            "facts": [facts[1], facts[3]],
            "goals": [{"subject": "patient", "predicate": "c_score", "concept": "c_score", "value": 2, "unit": None, "steps": [
                {"name": "pts", "formula": "2", "unit": None, "rule_sources": ["r2"], "applicability": [{"fact": "ckd", "operator": "eq", "value": "Yes", "unit": None}]},
                {"name": "tot", "formula": "pts + 0", "unit": None, "rule_sources": ["r2"]},
            ]}],
        },
    )
    _, _, _, _, _, vp_dyn = _run_named_plan(
        docs,
        "CKD score is 2.",
        "CKD score?",
        {
            "facts": [facts[1], facts[3]],
            "goals": [{"subject": "patient", "predicate": "c_score", "concept": "c_score", "value": 2, "unit": None, "steps": [
                {"name": "tot", "formula": "choose(ckd == 'Yes', 2, 0)", "unit": None, "rule_sources": ["r2"]},
            ]}],
        },
    )
    assert vp_static["goals"][0]["operation_certificate"]["form"] == vp_dyn["goals"][0]["operation_certificate"]["form"]
    assert equivalent(vp_static["goals"][0]["operation_certificate"], vp_dyn["goals"][0]["operation_certificate"]) is True


def test_physical_units_si_extensions_and_standard_units_unchanged() -> None:
    """New SI physical/clinical units work with exact scaling while STANDARD_UNITS stays frozen and bare C/F are absent."""
    from claimlayer.v4.premise_grounding import _quantity_spans
    from claimlayer.v4.quantities import equal_quantities, scale
    from claimlayer.v4.vocabulary import STANDARD_UNITS, UnmappedProposal

    for removed in ("uL", "umol/L", "1/uL", "10^3/uL", "degC", "degF", "breaths/min", "mcg/kg/min", "minutes", "pH"):
        with pytest.raises(UnmappedProposal):
            STANDARD_UNITS.lookup(removed)

    assert equal_quantities({"value": 9400, "unit": "/mm³"}, {"value": 9.4, "unit": "10^3/uL"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 9.4, "unit": "10^3/uL"}, {"value": 9.4, "unit": "10^9/L"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 150000, "unit": "/uL"}, {"value": 150, "unit": "x10^3/uL"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 1000, "unit": "umol/L"}, {"value": 1, "unit": "mmol/L"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 37, "unit": "°C"}, {"value": 37, "unit": "℃"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 98.6, "unit": "°F"}, {"value": 98.6, "unit": "℉"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 18, "unit": "breaths/min"}, {"value": 18, "unit": "resp/min"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 5, "unit": "mcg/kg/min"}, {"value": 0.005, "unit": "mg/kg/min"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 1.2, "unit": "mg/dL"}, {"value": 1.2, "unit": "mg/100 mL"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 5, "unit": "min"}, {"value": 300, "unit": "s"}, PHYSICAL_UNITS) is True

    with pytest.raises(ValueError, match="Incompatible measurement dimensions"):
        scale("umol/L", "mg/dL", PHYSICAL_UNITS)

    spans = _quantity_spans("Vitamin C 500 mg daily at 37 ℃", PHYSICAL_UNITS)
    units_found = [s[3] for s in spans]
    assert "degC" in units_found and "mg" in units_found and len(units_found) == 2


def test_guarded_constant_rubric_sums_compile_and_certify_equivalent() -> None:
    """Guarded constant rubric helper steps may sum into Σ w_i and match choose(...) identically regardless of order."""
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.intermediate import compile_named

    docs = {
        "note": "Patient age is 75 years. Patient CKD: Yes.",
        "rule": "CCI: +3 points if age >= 70 years; +2 points if CKD. Total = sum of criterion points.",
    }
    facts = [
        {"name": "age", "kind": "literal", "document_id": "note", "quote": "Patient age is 75 years.", "entity": "patient", "event": "", "concept": "age", "value": 75, "unit": "years"},
        {"name": "ckd", "kind": "literal", "document_id": "note", "quote": "Patient CKD: Yes.", "entity": "patient", "event": "", "concept": "ckd", "value": "Yes", "unit": None},
        {"name": "r_age", "kind": "quote", "document_id": "rule", "quote": "+3 points if age >= 70 years"},
        {"name": "r_ckd", "kind": "quote", "document_id": "rule", "quote": "+2 points if CKD"},
        {"name": "r_sum", "kind": "quote", "document_id": "rule", "quote": "Total = sum of criterion points."},
    ]
    _, _, _, _, _, vp_a = _run_named_plan(
        docs,
        "CCI is 5 points.",
        "CCI?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": 5, "unit": "points", "steps": [
                {"name": "pts_age", "formula": "qty(3, 'points')", "unit": "points", "rule_sources": ["r_age"], "applicability": [{"fact": "age", "operator": "ge", "value": 70, "unit": "years"}]},
                {"name": "pts_ckd", "formula": "qty(2, 'points')", "unit": "points", "rule_sources": ["r_ckd"], "applicability": [{"fact": "ckd", "operator": "eq", "value": "Yes", "unit": None}]},
                {"name": "total", "formula": "pts_age + pts_ckd", "unit": "points", "rule_sources": ["r_sum"]},
            ]}],
        },
    )
    _, _, _, _, _, vp_b = _run_named_plan(
        docs,
        "CCI is 5.",
        "CCI?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": 5, "unit": None, "steps": [
                {"name": "total", "formula": "choose(age >= qty(70, 'years'), 3, 0) + choose(ckd == 'Yes', 2, 0)", "unit": None, "rule_sources": ["r_age", "r_ckd", "r_sum"]},
            ]}],
        },
    )
    _, _, _, _, _, vp_c = _run_named_plan(
        docs,
        "CCI is 5 points.",
        "CCI?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": 5, "unit": "points", "steps": [
                {"name": "pts_ckd", "formula": "qty(2, 'points')", "unit": "points", "rule_sources": ["r_ckd"], "applicability": [{"fact": "ckd", "operator": "eq", "value": "Yes", "unit": None}]},
                {"name": "pts_age", "formula": "qty(3, 'points')", "unit": "points", "rule_sources": ["r_age"], "applicability": [{"fact": "age", "operator": "ge", "value": 70, "unit": "years"}]},
                {"name": "total", "formula": "pts_ckd + pts_age", "unit": "points", "rule_sources": ["r_sum"]},
            ]}],
        },
    )
    cert_a = vp_a["goals"][0]["operation_certificate"]
    cert_b = vp_b["goals"][0]["operation_certificate"]
    cert_c = vp_c["goals"][0]["operation_certificate"]
    assert cert_a["form"] == cert_b["form"] == cert_c["form"]
    assert equivalent(cert_a, cert_b) is True
    assert equivalent(cert_a, cert_c) is True

    ctx = build_context(docs, "CCI is 5 points.")
    sources = ctx.payload["sources"]
    # Negative check 1: unconditional constant sum STILL fails.
    with pytest.raises(ContractError, match="needs a source-dependent input"):
        compile_named(
            {
                "facts": [facts[4]],
                "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": 5, "unit": None, "steps": [
                    {"name": "a", "formula": "3", "unit": None, "rule_sources": ["r_sum"]},
                    {"name": "b", "formula": "2", "unit": None, "rule_sources": ["r_sum"]},
                    {"name": "tot", "formula": "a + b", "unit": None, "rule_sources": ["r_sum"]},
                ]}],
            },
            {"sources": sources, "original_claim": "CCI is 5."},
        )
    # Negative check 2: standalone guarded constant STILL fails.
    with pytest.raises(ContractError, match="choose\\(condition, yes, no\\)"):
        compile_named(
            {
                "facts": [facts[0], facts[2]],
                "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": 3, "unit": None, "steps": [
                    {"name": "pts_age", "formula": "3", "unit": None, "rule_sources": ["r_age"], "applicability": [{"fact": "age", "operator": "ge", "value": 70, "unit": "years"}]},
                ]}],
            },
            {"sources": sources, "original_claim": "CCI is 3."},
        )


def test_applicability_and_choose_mixed_step_equivalence() -> None:
    """Mixed operand + static-applicability selector steps match an all-choose formulation (hard_202 Child-Pugh pattern)."""
    docs = {
        "note": "Patient bilirubin is 4.3 mg/dL. Patient ascites status is Absent.",
        "rule": "Child-Pugh: +3 if bili > 3 mg/dL else +1; +1 if ascites Absent else +2. Total = sum.",
    }
    facts = [
        {"name": "bili", "kind": "literal", "document_id": "note", "quote": "Patient bilirubin is 4.3 mg/dL.", "entity": "patient", "event": "", "concept": "bilirubin", "value": 4.3, "unit": "mg/dL"},
        {"name": "ascites", "kind": "literal", "document_id": "note", "quote": "Patient ascites status is Absent.", "entity": "patient", "event": "", "concept": "ascites", "value": "Absent", "unit": None},
        {"name": "r_bili", "kind": "quote", "document_id": "rule", "quote": "+3 if bili > 3 mg/dL else +1"},
        {"name": "r_asc", "kind": "quote", "document_id": "rule", "quote": "+1 if ascites Absent else +2"},
        {"name": "r_sum", "kind": "quote", "document_id": "rule", "quote": "Total = sum."},
    ]
    _, _, _, _, _, vp_a = _run_named_plan(
        docs,
        "Score is 4 points.",
        "Score?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "cp", "concept": "cp", "value": 4, "unit": "points", "steps": [
                {"name": "bili_pts", "formula": "choose(bili > qty(3, 'mg/dL'), qty(3, 'points'), qty(1, 'points'))", "unit": "points", "rule_sources": ["r_bili"]},
                {"name": "asc_pts", "formula": "qty(1, 'points')", "unit": "points", "rule_sources": ["r_asc"], "applicability": [{"fact": "ascites", "operator": "eq", "value": "Absent", "unit": None}]},
                {"name": "total", "formula": "bili_pts + asc_pts", "unit": "points", "rule_sources": ["r_sum"]},
            ]}],
        },
    )
    _, _, _, _, _, vp_b = _run_named_plan(
        docs,
        "Score is 4.",
        "Score?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "cp", "concept": "cp", "value": 4, "unit": None, "steps": [
                {"name": "bili_pts", "formula": "choose(bili > qty(3, 'mg/dL'), 3, 1)", "unit": None, "rule_sources": ["r_bili"]},
                {"name": "asc_pts", "formula": "choose(ascites == 'Absent', 1, 2)", "unit": None, "rule_sources": ["r_asc"]},
                {"name": "total", "formula": "bili_pts + asc_pts", "unit": None, "rule_sources": ["r_sum"]},
            ]}],
        },
    )
    cert_a = vp_a["goals"][0]["operation_certificate"]
    cert_b = vp_b["goals"][0]["operation_certificate"]
    assert cert_a["form"] == cert_b["form"]
    assert equivalent(cert_a, cert_b) is True


def test_ratio_and_multiplier_exact_product_scaling_and_additive_strictness() -> None:
    """product_scale scales ratios (percent/fraction) and multipliers exactly (grade C) while additive units stay strict."""
    from fractions import Fraction
    from claimlayer.v4.intermediate import formula_tree
    from claimlayer.v4.quantities import additive_scales, product_scale
    from claimlayer.v4.reconstruction import ExpressionError, evaluate_expression

    expr_div, _ = formula_tree("pao2 / fio2")
    assert product_scale(expr_div, {"pao2": "mmHg", "fio2": "percent"}, "mmHg", PHYSICAL_UNITS) == 100
    assert product_scale(expr_div, {"pao2": "mmHg", "fio2": "fraction"}, "mmHg", PHYSICAL_UNITS) == 1

    expr_mul, _ = formula_tree("amount * rate")
    assert product_scale(expr_mul, {"amount": "USD", "rate": "percent"}, "USD", PHYSICAL_UNITS) == Fraction(1, 100)

    with pytest.raises(ValueError, match="Incompatible measurement dimensions"):
        additive_scales(["mmHg", "percent"], PHYSICAL_UNITS)
    with pytest.raises(ExpressionError, match="UNIT_MISMATCH_IN_PROPOSED_EXPRESSION"):
        evaluate_expression(
            {"op": "add", "args": [{"input": "a"}, {"input": "b"}]},
            {"a": 100, "b": 40},
            units_env={"a": "mmHg", "b": "percent"},
            unit_registry=PHYSICAL_UNITS,
            return_unit=True,
            exact=True,
        )

    pf_docs = {
        "note": "Patient PaO2 is 80 mmHg. Patient FiO2 is 40 %. Patient FiO2 fraction is 0.4 fraction.",
        "rule": "PF ratio = PaO2 / FiO2.",
    }
    _, _, _, _, _, vp_pct = _run_named_plan(
        pf_docs,
        "PF ratio is 200 mmHg.",
        "PF ratio?",
        {
            "facts": [
                {"name": "pao2", "kind": "literal", "document_id": "note", "quote": "Patient PaO2 is 80 mmHg.", "entity": "patient", "event": "", "concept": "pao2", "value": 80, "unit": "mmHg"},
                {"name": "fio2", "kind": "literal", "document_id": "note", "quote": "Patient FiO2 is 40 %.", "entity": "patient", "event": "", "concept": "fio2", "value": 40, "unit": "percent"},
                {"name": "r_pf", "kind": "quote", "document_id": "rule", "quote": "PF ratio = PaO2 / FiO2."},
            ],
            "goals": [{"subject": "patient", "predicate": "pf", "concept": "pf", "value": 200, "unit": "mmHg", "steps": [
                {"name": "pf", "formula": "pao2 / fio2", "unit": "mmHg", "rule_sources": ["r_pf"]},
            ]}],
        },
    )
    _, _, _, _, _, vp_frac = _run_named_plan(
        pf_docs,
        "PF ratio is 200 mmHg.",
        "PF ratio?",
        {
            "facts": [
                {"name": "pao2", "kind": "literal", "document_id": "note", "quote": "Patient PaO2 is 80 mmHg.", "entity": "patient", "event": "", "concept": "pao2", "value": 80, "unit": "mmHg"},
                {"name": "fio2", "kind": "literal", "document_id": "note", "quote": "Patient FiO2 fraction is 0.4 fraction.", "entity": "patient", "event": "", "concept": "fio2", "value": 0.4, "unit": "fraction"},
                {"name": "r_pf", "kind": "quote", "document_id": "rule", "quote": "PF ratio = PaO2 / FiO2."},
            ],
            "goals": [{"subject": "patient", "predicate": "pf", "concept": "pf", "value": 200, "unit": "mmHg", "steps": [
                {"name": "pf", "formula": "pao2 / fio2", "unit": "mmHg", "rule_sources": ["r_pf"]},
            ]}],
        },
    )
    g_pct = vp_pct["goals"][0]
    g_frac = vp_frac["goals"][0]
    assert g_pct["derivation_status"] == "valid" and g_pct["reliability"]["grade"] == "C"
    assert g_pct["verified_steps"][0]["details"]["unit_interpreted"] is False
    assert g_frac["derivation_status"] == "valid" and g_frac["reliability"]["grade"] == "C"
    assert g_pct["operation_certificate"]["form"] == g_frac["operation_certificate"]["form"]
    assert equivalent(g_pct["operation_certificate"], g_frac["operation_certificate"]) is True


def test_formula_tree_boolean_and_flat_cases_ergonomics() -> None:
    """and/or/not, chained comparisons, conditional expressions, and cases(...) compile and certify identically to choose/both/either."""
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.intermediate import formula_tree

    expr_chain, args_chain = formula_tree("qty(50, 'years') <= age <= qty(59, 'years')")
    assert args_chain == ["age"]
    assert expr_chain["op"] == "and"

    with pytest.raises(ContractError, match="cases\\(\\.\\.\\.\\)"):
        formula_tree("cases(x > 1, 2)")

    docs = {
        "note": "Patient age is 55 years. Patient SBP is 120 mmHg. Patient DBP is 75 mmHg. Patient MAP is 115 mmHg.",
        "rule": "Rule: +1 if 50 <= age <= 59; +1 if SBP < 90 or DBP <= 60; +4 if MAP >= 160, +3 if >= 130, +2 if >= 110 else 0.",
    }
    facts = [
        {"name": "age", "kind": "literal", "document_id": "note", "quote": "Patient age is 55 years.", "entity": "patient", "event": "", "concept": "age", "value": 55, "unit": "years"},
        {"name": "sbp", "kind": "literal", "document_id": "note", "quote": "Patient SBP is 120 mmHg.", "entity": "patient", "event": "", "concept": "sbp", "value": 120, "unit": "mmHg"},
        {"name": "dbp", "kind": "literal", "document_id": "note", "quote": "Patient DBP is 75 mmHg.", "entity": "patient", "event": "", "concept": "dbp", "value": 75, "unit": "mmHg"},
        {"name": "map_v", "kind": "literal", "document_id": "note", "quote": "Patient MAP is 115 mmHg.", "entity": "patient", "event": "", "concept": "map", "value": 115, "unit": "mmHg"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "Rule: +1 if 50 <= age <= 59; +1 if SBP < 90 or DBP <= 60; +4 if MAP >= 160, +3 if >= 130, +2 if >= 110 else 0."},
    ]
    _, _, _, _, _, vp_erg = _run_named_plan(
        docs,
        "Score is 3.",
        "Score?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "sc", "concept": "sc", "value": 3, "unit": None, "steps": [
                {"name": "p_age", "formula": "1 if qty(50, 'years') <= age <= qty(59, 'years') else 0", "unit": None, "rule_sources": ["r1"]},
                {"name": "p_bp", "formula": "0 if not (sbp < qty(90, 'mmHg') or dbp <= qty(60, 'mmHg')) else 1", "unit": None, "rule_sources": ["r1"]},
                {"name": "p_map", "formula": "cases(map_v >= qty(160, 'mmHg'), 4, map_v >= qty(130, 'mmHg'), 3, map_v >= qty(110, 'mmHg'), 2, 0)", "unit": None, "rule_sources": ["r1"]},
                {"name": "tot", "formula": "p_age + p_bp + p_map", "unit": None, "rule_sources": ["r1"]},
            ]}],
        },
    )
    _, _, _, _, _, vp_canon = _run_named_plan(
        docs,
        "Score is 3.",
        "Score?",
        {
            "facts": facts,
            "goals": [{"subject": "patient", "predicate": "sc", "concept": "sc", "value": 3, "unit": None, "steps": [
                {"name": "p_age", "formula": "choose(both(age >= qty(50, 'years'), age <= qty(59, 'years')), 1, 0)", "unit": None, "rule_sources": ["r1"]},
                {"name": "p_bp", "formula": "choose(either(sbp < qty(90, 'mmHg'), dbp <= qty(60, 'mmHg')), 1, 0)", "unit": None, "rule_sources": ["r1"]},
                {"name": "p_map", "formula": "choose(map_v >= qty(160, 'mmHg'), 4, choose(map_v >= qty(130, 'mmHg'), 3, choose(map_v >= qty(110, 'mmHg'), 2, 0)))", "unit": None, "rule_sources": ["r1"]},
                {"name": "tot", "formula": "p_age + p_bp + p_map", "unit": None, "rule_sources": ["r1"]},
            ]}],
        },
    )
    c1 = vp_erg["goals"][0]["operation_certificate"]
    c2 = vp_canon["goals"][0]["operation_certificate"]
    assert c1["form"] == c2["form"]
    assert equivalent(c1, c2) is True


def test_unified_physical_frequency_unit_grounding_and_standard_frozen() -> None:
    """PHYSICAL_UNITS unifies /min, bpm, and breaths/min as frequency 1/min while STANDARD_UNITS stays frozen."""
    from claimlayer.v4.quantities import equal_quantities
    from claimlayer.v4.vocabulary import STANDARD_UNITS, UnmappedProposal

    for lbl in ("1/min", "bpm", "breaths/min"):
        with pytest.raises(UnmappedProposal):
            STANDARD_UNITS.lookup(lbl)

    assert equal_quantities({"value": 18, "unit": "/min"}, {"value": 18, "unit": "breaths/min"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 18, "unit": "resp/min"}, {"value": 18, "unit": "1/min"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 82, "unit": "/min"}, {"value": 82, "unit": "bpm"}, PHYSICAL_UNITS) is True

    docs = {
        "note": "Patient pulse is 82/min. Patient respirations are 18/min.",
        "rule": "Rule: sum = pulse + respirations.",
    }
    _, _, _, prem, _, vp = _run_named_plan(
        docs,
        "Sum is 100/min.",
        "Sum?",
        {
            "facts": [
                {"name": "hr", "kind": "literal", "document_id": "note", "quote": "Patient pulse is 82/min.", "entity": "patient", "event": "", "concept": "pulse", "value": 82, "unit": "bpm"},
                {"name": "rr", "kind": "literal", "document_id": "note", "quote": "Patient respirations are 18/min.", "entity": "patient", "event": "", "concept": "respirations", "value": 18, "unit": "breaths/min"},
                {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "Rule: sum = pulse + respirations."},
            ],
            "goals": [{"subject": "patient", "predicate": "freq_sum", "concept": "freq_sum", "value": 100, "unit": "1/min", "steps": [
                {"name": "tot", "formula": "hr + rr", "unit": "1/min", "rule_sources": ["r1"]},
            ]}],
        },
    )
    assert vp["derivation_status"] == "valid"
    units_admitted = {p["predicate"]: p["unit"] for p in prem.payload["admitted"] if p["kind"] == "literal"}
    assert units_admitted["hr"] == "1/min" and units_admitted["rr"] == "1/min"


def test_continuity_progress_rechecks_selectors_across_applicability_and_choose() -> None:
    """continuity.progress accepts selectors switching between operand_leaves and applicability_leaves when forms are equivalent."""
    from claimlayer.v4.continuity import progress
    from claimlayer.v4.intermediate import compile_named

    docs = {
        "note": "Patient age is 75 years. Patient CKD: Yes.",
        "rule": "CCI: +3 points if age >= 70 years; +2 points if CKD. Total = sum of points.",
    }
    facts = [
        {"name": "age", "kind": "literal", "document_id": "note", "quote": "Patient age is 75 years.", "entity": "patient", "event": "", "concept": "age", "value": 75, "unit": "years"},
        {"name": "ckd", "kind": "literal", "document_id": "note", "quote": "Patient CKD: Yes.", "entity": "patient", "event": "", "concept": "ckd", "value": "Yes", "unit": None},
        {"name": "r_age", "kind": "quote", "document_id": "rule", "quote": "+3 points if age >= 70 years"},
        {"name": "r_ckd", "kind": "quote", "document_id": "rule", "quote": "+2 points if CKD"},
        {"name": "r_sum", "kind": "quote", "document_id": "rule", "quote": "Total = sum of points."},
    ]
    raw_turn1 = {
        "facts": facts,
        "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": None, "unit": "points", "steps": [
            {"name": "pts_age", "formula": "qty(3, 'points')", "unit": "points", "rule_sources": ["r_age"], "applicability": [{"fact": "age", "operator": "ge", "value": 70, "unit": "years"}]},
            {"name": "pts_ckd", "formula": "qty(2, 'points')", "unit": "points", "rule_sources": ["r_ckd"], "applicability": [{"fact": "ckd", "operator": "eq", "value": "Yes", "unit": None}]},
            {"name": "total", "formula": "pts_age + pts_ckd", "unit": "points", "rule_sources": ["r_sum"]},
        ]}],
    }
    raw_turn2 = {
        "facts": facts,
        "goals": [{"subject": "patient", "predicate": "cci", "concept": "cci", "value": None, "unit": None, "steps": [
            {"name": "total", "formula": "choose(age >= qty(70, 'years'), 3, 0) + choose(ckd == 'Yes', 2, 0)", "unit": None, "rule_sources": ["r_age", "r_ckd", "r_sum"]},
        ]}],
    }

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    ctx1 = bind_objective(build_context(docs, "CCI?"), {"question": "CCI?", "value_type": "number"}, "question", None, "unit_fp")
    c1, tr1 = compile_named(raw_turn1, {"sources": ctx1.payload["sources"], "original_claim": "CCI?"})
    t1 = capture_task(c1["task"], ctx1, PRODUCER, unit_registry=PHYSICAL_UNITS)
    p1 = build_premises(c1["premises"], ctx1, t1, profile, PRODUCER)
    pl1 = capture_plan({"proposed_operations": c1["proposed_operations"], "plans": c1["plans"]}, t1, p1, PRODUCER)
    vp1 = verify_derivation(ctx1, t1, p1, pl1, profile=profile).payload
    certify(vp1, pl1.payload, PHYSICAL_UNITS)
    # Turn 1 puts selectors in BOTH operand_leaves and applicability_leaves
    g1_proof = vp1["goals"][0]["proof"]
    assert set(g1_proof["operand_leaves"]) == {tr1["facts"]["age"], tr1["facts"]["ckd"]}
    assert set(g1_proof["applicability_leaves"]) == {tr1["facts"]["age"], tr1["facts"]["ckd"]}

    ver1 = VerificationReceipt.create(dict(vp1, semantic_review="no_objection"), producer=PRODUCER, parents=[ctx1])
    dec1 = DecisionReceipt.create(dict(disposition="INFORM", authorized=False), producer=PRODUCER, parents=[ctx1, ver1])
    res1 = GateResult(ctx1, t1, p1, pl1, ver1, dec1, {})

    ctx2 = bind_objective(ctx1, {"question": "CCI?", "value_type": "number"}, "question", res1, "unit_fp")
    c2, tr2 = compile_named(raw_turn2, {"sources": ctx2.payload["sources"], "original_claim": "CCI?"})
    t2 = capture_task(c2["task"], ctx2, PRODUCER, unit_registry=PHYSICAL_UNITS)
    p2 = build_premises(c2["premises"], ctx2, t2, profile, PRODUCER)
    pl2 = capture_plan({"proposed_operations": c2["proposed_operations"], "plans": c2["plans"]}, t2, p2, PRODUCER)
    vp2 = verify_derivation(ctx2, t2, p2, pl2, profile=profile).payload
    certify(vp2, pl2.payload, PHYSICAL_UNITS)
    # Turn 2 uses choose(...) -> applicability_leaves is empty, operand_leaves has both
    assert vp2["goals"][0]["proof"]["applicability_leaves"] == []

    state2 = ctx2.payload["continuity"]
    # Build complete links from Turn 1 prior obligations to Turn 2 IDs by matching concept/quote/result
    by_concept = {f["concept"]: f["claim_id"] for f in p2.payload["admitted"] if f["kind"] == "literal"}
    by_quote = {f["evidence"]["quote"]: f["claim_id"] for f in p2.payload["admitted"] if f["kind"] == "quote"}
    links = []
    for item in state2["prior"]:
        if item.get("category") == "operational":
            continue
        if item["kind"] == "result":
            links.append({"obligation_id": item["obligation_id"], "current_id": "g1"})
        elif item["kind"] == "input":
            links.append({"obligation_id": item["obligation_id"], "current_id": by_concept[item["concept"]]})
        elif item["kind"] == "rule":
            links.append({"obligation_id": item["obligation_id"], "current_id": by_quote[item["rule_excerpt"]]})

    prog = progress(state2, vp2, {"answer_goals": ["g1"], "links": links}, PHYSICAL_UNITS)
    assert prog["status"] == "fulfilled"
    assert all(c["status"] == "rechecked" for c in prog["checks"])

    # Negative check: dropping an active leaf keeps that input obligation 'open'
    broken_vp2 = dict(vp2, goals=[{**vp2["goals"][0], "proof": {**vp2["goals"][0]["proof"], "operand_leaves": [tr2["facts"]["age"]]}}])
    prog_broken = progress(state2, broken_vp2, {"answer_goals": ["g1"], "links": links}, PHYSICAL_UNITS)
    assert prog_broken["status"] == "open"
    assert any(c["status"] == "open" and c["kind"] == "input" for c in prog_broken["checks"])


def test_clause_scoped_periodic_rate_grounding_and_rejection() -> None:
    """Periodic-rate units ground exact numerator+period prose in the same clause while rejecting mismatched intervals/scales."""
    from claimlayer.v4.contracts import ContractError

    positive_cases = [
        ("Patient had daily urine output of 1500 mL.", 1500, "mL/day"),
        ("Patient had approximately 800\u202fmL of urine output in the last 24\u202fhours.", 800, "mL/day"),
        ("Patient annual income is 50000 USD.", 50000, "USD_per_year"),
        ("Patient hourly drainage is 50 mL.", 50, "mL/hr"),
    ]
    for sentence, val, unit_lbl in positive_cases:
        docs = {"note": sentence, "rule": "Rule: target = val."}
        _, _, _, _, _, vp = _run_named_plan(
            docs,
            f"Target is {val}.",
            "Target?",
            {
                "facts": [
                    {"name": "v", "kind": "literal", "document_id": "note", "quote": sentence, "entity": "patient", "event": "", "concept": "rate", "value": val, "unit": unit_lbl},
                    {"name": "r", "kind": "quote", "document_id": "rule", "quote": "Rule: target = val."},
                ],
                "goals": [{"subject": "patient", "predicate": "target", "concept": "target", "value": val, "unit": unit_lbl, "steps": [
                    {"name": "tot", "formula": "v + qty(0, '" + unit_lbl + "')", "unit": unit_lbl, "rule_sources": ["r"]},
                ]}],
            },
        )
        assert vp["derivation_status"] == "valid", f"Failed positive rate case: {sentence} ({unit_lbl})"

    negative_cases = [
        ("Patient had 800 mL of urine output in the last 12 hours.", 800, "mL/day"),
        ("Patient had daily urine output of 1500 L.", 1500, "mL/day"),
        ("Patient had urine output of 800 mL.", 800, "mL/day"),
    ]
    for sentence, val, unit_lbl in negative_cases:
        docs = {"note": sentence, "rule": "Rule: target = val."}
        _, _, _, prem, _, vp = _run_named_plan(
            docs,
            f"Target is {val}.",
            "Target?",
            {
                "facts": [
                    {"name": "v", "kind": "literal", "document_id": "note", "quote": sentence, "entity": "patient", "event": "", "concept": "rate", "value": val, "unit": unit_lbl},
                    {"name": "r", "kind": "quote", "document_id": "rule", "quote": "Rule: target = val."},
                ],
                "goals": [{"subject": "patient", "predicate": "target", "concept": "target", "value": val, "unit": unit_lbl, "steps": [
                    {"name": "tot", "formula": "v + qty(0, '" + unit_lbl + "')", "unit": unit_lbl, "rule_sources": ["r"]},
                ]}],
            },
        )
        assert prem.payload["rejected"], f"Expected rejection for {sentence} ({unit_lbl})"
        assert any(r["code"] == "UNIT_MISMATCH_WITH_EVIDENCE" for r in prem.payload["rejected"])
        assert vp["derivation_status"] == "invalid"


def test_formula_tree_syntax_error_includes_reason_and_cases_hint() -> None:
    """SyntaxError diagnostics surface the exact parser reason and suggest flat cases(...) for deeply nested branches."""
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.intermediate import formula_tree

    with pytest.raises(ContractError) as exc_info:
        formula_tree("choose(a > 1, 1, choose(a > 0, 2, 0)", step_name="pts_ph")
    msg = str(exc_info.value)
    assert "pts_ph:" in msg
    assert "was never closed" in msg or "parenthesis" in msg.lower()
    assert "cases(cond1, val1" in msg


def test_continuity_progress_resolves_unique_proof_root_id_for_result_link() -> None:
    """continuity.progress resolves a result link pointing to proof.root (e.g. c1_2) to its unique goal_id (hard_401 pattern)."""
    from claimlayer.v4.continuity import progress
    from claimlayer.v4.intermediate import compile_named

    docs = {
        "note": "Patient BUN is 49 mg/dL. Patient pulse is 130/min.",
        "rule": "GBS: +4 if BUN > 28 mg/dL else 0; +1 if pulse >= 100/min else 0. Total = sum.",
    }
    facts = [
        {"name": "bun", "kind": "literal", "document_id": "note", "quote": "Patient BUN is 49 mg/dL.", "entity": "patient", "event": "", "concept": "bun", "value": 49, "unit": "mg/dL"},
        {"name": "hr", "kind": "literal", "document_id": "note", "quote": "Patient pulse is 130/min.", "entity": "patient", "event": "", "concept": "pulse", "value": 130, "unit": "1/min"},
        {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "GBS: +4 if BUN > 28 mg/dL else 0; +1 if pulse >= 100/min else 0. Total = sum."},
    ]
    raw = {
        "facts": facts,
        "goals": [{"subject": "patient", "predicate": "gbs", "concept": "gbs", "value": None, "unit": "points", "steps": [
            {"name": "bun_pts", "formula": "choose(bun > qty(28, 'mg/dL'), qty(4, 'points'), qty(0, 'points'))", "unit": "points", "rule_sources": ["r1"]},
            {"name": "hr_pts", "formula": "choose(hr >= qty(100, '1/min'), qty(1, 'points'), qty(0, 'points'))", "unit": "points", "rule_sources": ["r1"]},
            {"name": "total", "formula": "bun_pts + hr_pts", "unit": "points", "rule_sources": ["r1"]},
        ]}],
    }
    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    ctx1 = bind_objective(build_context(docs, "GBS?"), {"question": "GBS?", "value_type": "number"}, "question", None, "unit_fp")
    c1, _ = compile_named(raw, {"sources": ctx1.payload["sources"], "original_claim": "GBS?"})
    t1 = capture_task(c1["task"], ctx1, PRODUCER, unit_registry=PHYSICAL_UNITS)
    p1 = build_premises(c1["premises"], ctx1, t1, profile, PRODUCER)
    pl1 = capture_plan({"proposed_operations": c1["proposed_operations"], "plans": c1["plans"]}, t1, p1, PRODUCER)
    vp1 = verify_derivation(ctx1, t1, p1, pl1, profile=profile).payload
    certify(vp1, pl1.payload, PHYSICAL_UNITS)
    ver1 = VerificationReceipt.create(dict(vp1, semantic_review="no_objection"), producer=PRODUCER, parents=[ctx1])
    dec1 = DecisionReceipt.create(dict(disposition="INFORM", authorized=False), producer=PRODUCER, parents=[ctx1, ver1])
    res1 = GateResult(ctx1, t1, p1, pl1, ver1, dec1, {})

    ctx2 = bind_objective(ctx1, {"question": "GBS?", "value_type": "number"}, "question", res1, "unit_fp")
    c2, _ = compile_named(raw, {"sources": ctx2.payload["sources"], "original_claim": "GBS?"})
    t2 = capture_task(c2["task"], ctx2, PRODUCER, unit_registry=PHYSICAL_UNITS)
    p2 = build_premises(c2["premises"], ctx2, t2, profile, PRODUCER)
    pl2 = capture_plan({"proposed_operations": c2["proposed_operations"], "plans": c2["plans"]}, t2, p2, PRODUCER)
    vp2 = verify_derivation(ctx2, t2, p2, pl2, profile=profile).payload
    certify(vp2, pl2.payload, PHYSICAL_UNITS)
    root_id = vp2["goals"][0]["proof"]["root"]
    assert root_id != "g1"

    state2 = ctx2.payload["continuity"]
    by_concept = {f["concept"]: f["claim_id"] for f in p2.payload["admitted"] if f["kind"] == "literal"}
    by_quote = {f["evidence"]["quote"]: f["claim_id"] for f in p2.payload["admitted"] if f["kind"] == "quote"}
    links = []
    for item in state2["prior"]:
        if item.get("category") == "operational":
            continue
        if item["kind"] == "result":
            # Link to proof root ID (e.g. c1_3) instead of goal_id 'g1'
            links.append({"obligation_id": item["obligation_id"], "current_id": root_id})
        elif item["kind"] == "input":
            links.append({"obligation_id": item["obligation_id"], "current_id": by_concept[item["concept"]]})
        elif item["kind"] == "rule":
            links.append({"obligation_id": item["obligation_id"], "current_id": by_quote[item["rule_excerpt"]]})

    prog = progress(state2, vp2, {"answer_goals": ["g1"], "links": links}, PHYSICAL_UNITS)
    assert prog["status"] == "fulfilled"
    assert all(ch["status"] == "rechecked" for ch in prog["checks"])


def test_ratio_fraction_percent_scalar_equivalence_across_branches_and_products() -> None:
    """ratio units (fraction/percent) normalize deterministically onto exact scalar proportions (hard_942 pattern)."""
    from claimlayer.v4.quantities import equal_quantities

    assert equal_quantities({"value": 0.32, "unit": "fraction"}, {"value": 0.32, "unit": None}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 32, "unit": "percent"}, {"value": 0.32, "unit": None}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 32, "unit": "percent"}, {"value": 0.32, "unit": "fraction"}, PHYSICAL_UNITS) is True
    assert equal_quantities({"value": 32, "unit": "percent"}, {"value": 32, "unit": None}, PHYSICAL_UNITS) is False
    assert equal_quantities({"value": 0.32, "unit": "fraction"}, {"value": 32, "unit": None}, PHYSICAL_UNITS) is False

    docs = {
        "note": "Patient PaO2 is 80 mmHg. Patient FiO2 is 0.4 fraction. Patient FiO2 pct is 40 %. Patient FiO2 scalar is 0.4.",
        "rule": "Rule: PF = PaO2 / FiO2; +1 if FiO2 < 0.5 else 0.",
    }
    pao2 = {"name": "pao2", "kind": "literal", "document_id": "note", "quote": "Patient PaO2 is 80 mmHg.", "entity": "patient", "event": "", "concept": "pao2", "value": 80, "unit": "mmHg"}
    r1 = {"name": "r1", "kind": "quote", "document_id": "rule", "quote": "Rule: PF = PaO2 / FiO2; +1 if FiO2 < 0.5 else 0."}

    _, _, _, _, _, vp_frac = _run_named_plan(
        docs, "Answer is 200 mmHg.", "Answer?",
        {"facts": [pao2, r1, {"name": "fio2", "kind": "literal", "document_id": "note", "quote": "Patient FiO2 is 0.4 fraction.", "entity": "patient", "event": "", "concept": "fio2", "value": 0.4, "unit": "fraction"}],
         "goals": [{"subject": "patient", "predicate": "ans", "concept": "ans", "value": 200, "unit": "mmHg", "steps": [
             {"name": "pf", "formula": "pao2 / fio2", "unit": "mmHg", "rule_sources": ["r1"]},
             {"name": "ans", "formula": "pf + choose(fio2 < qty(0.5, 'fraction'), qty(0, 'mmHg'), qty(1, 'mmHg'))", "unit": "mmHg", "rule_sources": ["r1"]},
         ]}]},
    )
    _, _, _, _, _, vp_pct = _run_named_plan(
        docs, "Answer is 200 mmHg.", "Answer?",
        {"facts": [pao2, r1, {"name": "fio2", "kind": "literal", "document_id": "note", "quote": "Patient FiO2 pct is 40 %.", "entity": "patient", "event": "", "concept": "fio2", "value": 40, "unit": "percent"}],
         "goals": [{"subject": "patient", "predicate": "ans", "concept": "ans", "value": 200, "unit": "mmHg", "steps": [
             {"name": "pf", "formula": "pao2 / fio2", "unit": "mmHg", "rule_sources": ["r1"]},
             {"name": "ans", "formula": "pf + choose(fio2 < qty(50, 'percent'), qty(0, 'mmHg'), qty(1, 'mmHg'))", "unit": "mmHg", "rule_sources": ["r1"]},
         ]}]},
    )
    _, _, _, _, _, vp_scalar = _run_named_plan(
        docs, "Answer is 200 mmHg.", "Answer?",
        {"facts": [pao2, r1, {"name": "fio2", "kind": "literal", "document_id": "note", "quote": "Patient FiO2 scalar is 0.4.", "entity": "patient", "event": "", "concept": "fio2", "value": 0.4, "unit": None}],
         "goals": [{"subject": "patient", "predicate": "ans", "concept": "ans", "value": 200, "unit": "mmHg", "steps": [
             {"name": "pf", "formula": "pao2 / fio2", "unit": "mmHg", "rule_sources": ["r1"]},
             {"name": "ans", "formula": "pf + choose(fio2 < 0.5, qty(0, 'mmHg'), qty(1, 'mmHg'))", "unit": "mmHg", "rule_sources": ["r1"]},
         ]}]},
    )
    c_frac = vp_frac["goals"][0]["operation_certificate"]
    c_pct = vp_pct["goals"][0]["operation_certificate"]
    c_scal = vp_scalar["goals"][0]["operation_certificate"]
    assert vp_frac["goals"][0]["reliability"]["grade"] == "C"
    assert vp_pct["goals"][0]["reliability"]["grade"] == "C"
    assert vp_scalar["goals"][0]["reliability"]["grade"] == "C"
    assert c_frac["form"] == c_pct["form"] == c_scal["form"]
    assert equivalent(c_frac, c_pct) is True
    assert equivalent(c_frac, c_scal) is True


def test_planner39_prompt_includes_cases_and_selector_guidance() -> None:
    """gate-layers-planner-45 keeps flat cases(...), active selector guidance, primary-record provenance, compositional units, and parametric affine conversions."""
    from claimlayer.v4 import DERIVATION_PLANNER_PROMPT_VERSION
    from claimlayer.v4.plan_synthesis import DERIVATION_PLANNER_PROMPT

    assert DERIVATION_PLANNER_PROMPT_VERSION == "gate-layers-planner-53"
    assert "cases(c1,v1" in DERIVATION_PLANNER_PROMPT
    assert "step.applicability" in DERIVATION_PLANNER_PROMPT
    assert "valence" in DERIVATION_PLANNER_PROMPT
    assert "sqrt, ln, log10" in DERIVATION_PLANNER_PROMPT
    assert "composes SI/physical units" in DERIVATION_PLANNER_PROMPT
    assert '"scale"/"offset"' in DERIVATION_PLANNER_PROMPT
