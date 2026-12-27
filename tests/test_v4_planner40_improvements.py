"""Deterministic unit tests for gate-layers-planner-40 improvements (Layers 3, 4, and Continuity)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from claimlayer.semantic.models import digest
from claimlayer.v4.branch_proof import normalize_guard_condition
from claimlayer.v4.continuity import progress
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.equivalence import equivalent, lattice_equivalent, signature
from claimlayer.v4.justification import ClaimNode
from claimlayer.v4.operations import build_default_operation_catalog
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.semantic_identity import guard_signature
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


def _evidence(doc_id: str, quote: str, start: int = 0) -> dict:
    return {
        "document_id": doc_id,
        "revision": "rev1",
        "start": start,
        "end": start + len(quote),
        "quote": quote,
    }


def _lit_fact(claim_id: str, predicate: str, value, unit: str | None, quote: str, sem_id: str) -> dict:
    return {
        "claim_id": claim_id,
        "kind": "literal",
        "predicate": predicate,
        "entity": "patient",
        "polarity": 1,
        "value": value,
        "unit": unit,
        "unit_provenance": "explicit" if unit else "none",
        "value_fixed_by_source": True,
        "revision_mode": "source",
        "scope": {},
        "conditions": [],
        "semantic_id": sem_id,
        "concept": predicate,
        "event": "",
        "evidence": _evidence("note", quote),
    }


def _rule_fact(claim_id: str, quote: str) -> dict:
    return {
        "claim_id": claim_id,
        "kind": "quote",
        "predicate": "text_span",
        "entity": "protocol",
        "polarity": 1,
        "value": quote,
        "unit": None,
        "unit_provenance": "none",
        "value_fixed_by_source": True,
        "revision_mode": "source",
        "scope": {},
        "conditions": [],
        "semantic_id": None,
        "concept": None,
        "event": "",
        "evidence": _evidence("protocol", quote),
    }


def _build_threshold_cert(val: float, quote_val: str, unit: str | None, op_str: str, cut: float, cut_unit: str | None, *, sem_id: str | None = None) -> dict:
    sem = sem_id or digest(["meas", unit])
    facts = {
        "p1": _lit_fact("p1", "obs", val, unit, f"Observed reading is {quote_val} {unit or ''}".strip(), sem),
        "r1": _rule_fact("r1", "Scoring threshold table"),
    }
    expr = {
        "op": "if",
        "args": [
            {"op": op_str, "args": [{"input": "x"}, {"const": cut, **({"unit": cut_unit} if cut_unit else {})}]},
            {"const": 1, "unit": "points"},
            {"const": 2, "unit": "points"},
        ],
    }
    cond_node = expr["args"][0]
    truth = {"le": val <= cut, "lt": val < cut, "ge": val >= cut, "gt": val > cut}[op_str]
    plan = {
        "proposed_operations": [{"name": "score_fn", "inputs": ["x"], "expression": expr}],
        "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "assumptions": []}]}],
        "assumptions": [],
    }
    goal = {
        "goal_id": "g1",
        "proof": {
            "root": "c1",
            "operand_leaves": ["p1"],
            "rule_leaves": ["r1"],
            "applicability_leaves": [],
        },
        "verified_steps": [
            {
                "step_id": "s1",
                "operation": "score_fn",
                "premises": ["p1"],
                "rule_sources": ["r1"],
                "applicability": [],
                "conclusion_id": "c1",
                "recomputed_value": 1 if truth else 2,
                "recomputed_unit": "points",
                "details": {
                    "decisions": [
                        {
                            "operation": "if",
                            "node": digest(expr),
                            "truth": truth,
                            "selected": 1 if truth else 2,
                            "condition": cond_node,
                        }
                    ]
                },
            }
        ],
    }
    return signature(goal, facts, plan, PHYSICAL_UNITS)


def test_lattice_equivalent_accepts_adjacent_discrete_bounds_and_rejects_invalid_cases() -> None:
    # 1. Integer threshold: <= 99 vs < 100 on integer SBP 98
    c_le_99 = _build_threshold_cert(98, "98", "mmHg", "le", 99, "mmHg")
    c_lt_100 = _build_threshold_cert(98, "98", "mmHg", "lt", 100, "mmHg")
    assert not equivalent(c_le_99, c_lt_100)
    assert lattice_equivalent(c_le_99, c_lt_100)

    # 2. One-decimal threshold: <= 1.9 vs < 2.0 on 1-decimal bilirubin 1.5
    c_le_19 = _build_threshold_cert(1.5, "1.5", "mg/dL", "le", 1.9, "mg/dL")
    c_lt_20 = _build_threshold_cert(1.5, "1.5", "mg/dL", "lt", 2, "mg/dL")
    assert lattice_equivalent(c_le_19, c_lt_20)

    # 3. Rejects non-adjacent thresholds (<= 1.9 vs < 2.5)
    c_lt_25 = _build_threshold_cert(1.5, "1.5", "mg/dL", "lt", 2.5, "mg/dL")
    assert not lattice_equivalent(c_le_19, c_lt_25)

    # 4. Rejects finer-grained observation (1.95 -> q=0.01 < q_closed=0.1)
    c_fine_19 = _build_threshold_cert(1.85, "1.85", "mg/dL", "le", 1.9, "mg/dL")
    c_fine_20 = _build_threshold_cert(1.85, "1.85", "mg/dL", "lt", 2.0, "mg/dL")
    assert not lattice_equivalent(c_fine_19, c_fine_20)

    # 5. Rejects same-direction closed/closed bounds (<= 1.9 vs <= 2.0)
    c_le_20 = _build_threshold_cert(1.5, "1.5", "mg/dL", "le", 2.0, "mg/dL")
    assert not lattice_equivalent(c_le_19, c_le_20)


def test_boolean_guard_normalization_matches_static_applicability() -> None:
    sem = digest(["has_diabetes"])
    fact = {
        "claim_id": "p1",
        "kind": "interpreted",
        "predicate": "has_diabetes",
        "entity": "patient",
        "polarity": 1,
        "value": True,
        "unit": None,
        "unit_provenance": "none",
        "value_fixed_by_source": False,
        "revision_mode": "source",
        "scope": {},
        "conditions": [],
        "semantic_id": sem,
        "concept": "diabetes",
        "event": "",
        "evidence": _evidence("note", "type 2 diabetes mellitus"),
    }
    r1 = _rule_fact("r1", "Diabetes: Yes = +1 point")
    facts = {"p1": fact, "r1": r1}

    # Dynamic if(flag, 1, 0)
    expr_dyn = {"op": "if", "args": [{"input": "flag"}, {"const": 1, "unit": "points"}, {"const": 0, "unit": "points"}]}
    plan_dyn = {
        "proposed_operations": [{"name": "score_dm", "inputs": ["flag"], "expression": expr_dyn}],
        "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "assumptions": []}]}],
        "assumptions": [],
    }
    goal_dyn = {
        "goal_id": "g1",
        "proof": {"root": "c1", "operand_leaves": ["p1"], "rule_leaves": ["r1"], "applicability_leaves": []},
        "verified_steps": [
            {
                "step_id": "s1",
                "operation": "score_dm",
                "premises": ["p1"],
                "rule_sources": ["r1"],
                "applicability": [],
                "conclusion_id": "c1",
                "recomputed_value": 1,
                "recomputed_unit": "points",
                "details": {
                    "decisions": [{"operation": "if", "node": digest(expr_dyn), "truth": True, "selected": 1}]
                },
            }
        ],
    }

    # Dynamic if(flag == True, 1, 0) + static applicability
    expr_eq = {
        "op": "if",
        "args": [
            {"op": "eq", "args": [{"input": "flag"}, {"const": True}]},
            {"const": 1, "unit": "points"},
            {"const": 0, "unit": "points"},
        ],
    }
    plan_eq = {
        "proposed_operations": [{"name": "score_dm", "inputs": ["flag"], "expression": expr_eq}],
        "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "assumptions": []}]}],
        "assumptions": [],
    }
    goal_eq = {
        "goal_id": "g1",
        "proof": {"root": "c1", "operand_leaves": ["p1"], "rule_leaves": ["r1"], "applicability_leaves": ["p1"]},
        "verified_steps": [
            {
                "step_id": "s1",
                "operation": "score_dm",
                "premises": ["p1"],
                "rule_sources": ["r1"],
                "applicability": [{"fact_id": "p1", "operator": "eq", "value": True, "unit": None}],
                "conclusion_id": "c1",
                "recomputed_value": 1,
                "recomputed_unit": "points",
                "details": {
                    "decisions": [{"operation": "if", "node": digest(expr_eq), "truth": True, "selected": 1}]
                },
            }
        ],
    }

    cert_dyn = signature(goal_dyn, facts, plan_dyn, PHYSICAL_UNITS)
    cert_eq = signature(goal_eq, facts, plan_eq, PHYSICAL_UNITS)
    assert equivalent(cert_dyn, cert_eq)

    gkey_bare, _ = normalize_guard_condition(
        {"input": "flag"}, True, lambda n: {"argument": [[[[["atom1", 1]], "1"]], None]}, PHYSICAL_UNITS
    )
    assert gkey_bare == digest(["atom1", guard_signature({"operator": "eq", "value": True, "unit": None}, PHYSICAL_UNITS)])


def test_continuity_discharges_witness_via_audited_interpretation() -> None:
    sem_sex = digest(["sex"])
    note_text = "Our patient is a 38-year-old woman presenting today."
    p_interp = {
        "claim_id": "p4",
        "kind": "interpreted",
        "predicate": "patient_sex",
        "entity": "patient",
        "polarity": 1,
        "value": "Female",
        "unit": None,
        "unit_provenance": "none",
        "value_fixed_by_source": False,
        "revision_mode": "source",
        "scope": {},
        "conditions": [],
        "semantic_id": sem_sex,
        "concept": "sex",
        "event": "",
        "evidence": _evidence("patient_note", note_text),
    }
    p_lit = {
        "claim_id": "p5",
        "kind": "literal",
        "predicate": "patient_sex_obs",
        "entity": "patient",
        "polarity": 1,
        "value": "woman",
        "unit": None,
        "unit_provenance": "none",
        "value_fixed_by_source": True,
        "revision_mode": "source",
        "scope": {},
        "conditions": [],
        "semantic_id": sem_sex,
        "concept": "sex",
        "event": "",
        "evidence": _evidence("patient_note", note_text),
    }
    p_rule = _rule_fact("p6", "Sex: Female = +1 point")
    state = {
        "key": "k1",
        "turn": 4,
        "response_kind": "question",
        "objective": {"question": "What is the score?", "value_type": "number"},
        "prior": [
            {
                "obligation_id": "o1",
                "turn": 1,
                "owner": None,
                "kind": "witness",
                "source_kind": "literal",
                "subject": "patient",
                "predicate": "patient_sex",
                "field": "patient_sex",
                "concept": "sex",
                "event": "",
                "semantic_id": sem_sex,
                "scope": {},
                "conditions": [],
                "revision": "source",
                "observed": {"value": "woman", "unit": None},
                "evidence": _evidence("patient_note", note_text),
            },
            {
                "obligation_id": "o2",
                "turn": 2,
                "owner": None,
                "kind": "witness",
                "source_kind": "literal",
                "subject": "patient",
                "predicate": "patient_sex_obs",
                "field": "patient_sex_obs",
                "concept": "sex",
                "event": "",
                "semantic_id": sem_sex,
                "scope": {},
                "conditions": [],
                "revision": "source",
                "observed": {"value": "woman", "unit": None},
                "evidence": _evidence("patient_note", note_text),
            },
        ],
    }
    vp = {
        "derivation_status": "valid",
        "unmet_inputs": [],
        "interpretations": [
            {
                "document_id": "patient_note",
                "fact_id": "p4",
                "interpreted_value": "Female",
                "quote": "woman",
                "reason": "woman indicates female biological sex",
                "responsibility": "model",
            }
        ],
        "evidence_checks": [p_interp, p_lit, p_rule],
        "goals": [
            {
                "goal_id": "g1",
                "derivation_status": "valid",
                "formal_comparison": "not_evaluated",
                "conclusion": {"value": 1, "unit": "points"},
                "proof": {
                    "root": "c1",
                    "operand_leaves": [],
                    "applicability_leaves": ["p4"],
                    "rule_leaves": ["p6"],
                },
            }
        ],
    }
    # Link o1 -> p4 (interpreted leaf) AND o2 -> p5 (unexecuted literal mention)
    out = progress(
        state,
        vp,
        {
            "answer_goals": ["g1"],
            "links": [
                {"obligation_id": "o1", "current_id": "p4"},
                {"obligation_id": "o2", "current_id": "p5"},
            ],
        },
        PHYSICAL_UNITS,
    )
    assert out["status"] == "fulfilled"
    assert [c["status"] for c in out["checks"]] == ["rechecked", "rechecked"]

    # Unaudited interpretation (no entry in vp['interpretations']) must remain open
    vp_unaudited = {**vp, "interpretations": []}
    out_unaudited = progress(
        state,
        vp_unaudited,
        {
            "answer_goals": ["g1"],
            "links": [
                {"obligation_id": "o1", "current_id": "p4"},
                {"obligation_id": "o2", "current_id": "p5"},
            ],
        },
        PHYSICAL_UNITS,
    )
    assert out_unaudited["status"] == "open"
    assert [c["status"] for c in out_unaudited["checks"]] == ["open", "open"]


def test_count_per_volume_aliases_and_mm3_shorthand() -> None:
    docs = {
        "n1": SimpleNamespace(document_id="n1", text="White cell count stood at 13,500 per cubic millimeter on admission.", revision="r1"),
        "n2": SimpleNamespace(document_id="n2", text="His white blood cell count was 9400 mm^3 yesterday.", revision="r1"),
        "n3": SimpleNamespace(document_id="n3", text="Administered 50 mL normal saline bolus.", revision="r1"),
    }
    r1 = verify_premise_grounding(
        {"claim_id": "p1", "quote": docs["n1"].text, "value": 13500, "unit": "1/uL", "revision": "r1", "document_id": "n1"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert r1.grounded
    assert "unit_explicit" in r1.checks_passed

    r2 = verify_premise_grounding(
        {"claim_id": "p2", "quote": docs["n2"].text, "value": 9400, "unit": "1/uL", "revision": "r1", "document_id": "n2"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert r2.grounded
    assert "unit_inferred" in r2.checks_passed

    r3 = verify_premise_grounding(
        {"claim_id": "p3", "quote": docs["n3"].text, "value": 50, "unit": "1/uL", "revision": "r1", "document_id": "n3"},
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert not r3.grounded
    assert any(d.code == "UNIT_MISMATCH_WITH_EVIDENCE" for d in r3.defects)


def test_meq_to_mmol_requires_valence_and_records_assumption_in_certificate() -> None:
    ops = build_default_operation_catalog()
    profile = DomainProfile(profile_id="test_physical", unit_registry=PHYSICAL_UNITS)
    node_na = ClaimNode(
        claim_id="p1",
        kind="extraction",
        predicate="serum_na",
        subject="patient",
        value=141,
        unit="mEq/L",
        evidence=[_evidence("note", "sodium at 141 mEq/L")],
    )

    # Without valence -> fails deterministically
    res_missing = ops.execute("unit_conversion", [node_na], {"target_unit": "mmol/L"}, profile)
    assert not res_missing.ok
    assert res_missing.error_code == "UNIT_DIMENSION_MISMATCH"

    # With valence=1 -> 141 mmol/L
    res_v1 = ops.execute("unit_conversion", [node_na], {"target_unit": "mmol/L", "valence": 1}, profile)
    assert res_v1.ok
    assert float(res_v1.value) == 141.0
    assert res_v1.unit == "mmol/L"
    assert res_v1.details["valence"] == 1

    # With valence=2 -> 70.5 mmol/L (e.g., Ca2+ / Mg2+ stoichiometry)
    node_ca = ClaimNode(
        claim_id="p1",
        kind="extraction",
        predicate="serum_ca",
        subject="patient",
        value=4,
        unit="mEq/L",
        evidence=[_evidence("note", "calcium at 4 mEq/L")],
    )
    res_v2 = ops.execute("unit_conversion", [node_ca], {"target_unit": "mmol/L", "valence": 2}, profile)
    assert res_v2.ok
    assert float(res_v2.value) == 2.0
    assert res_v2.details["valence"] == 2

    # Operation certificate records valence assumption and distinguishes valence=1 from valence=2
    sem = digest(["electrolyte"])
    facts = {"p1": _lit_fact("p1", "electrolyte", 4, "mEq/L", "reading at 4 mEq/L", sem)}
    plan = {"proposed_operations": [], "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "assumptions": []}]}], "assumptions": []}

    def _cert_for(valence: int, res) -> dict:
        goal = {
            "goal_id": "g1",
            "proof": {"root": "c1", "operand_leaves": ["p1"], "rule_leaves": [], "applicability_leaves": []},
            "verified_steps": [
                {
                    "step_id": "s1",
                    "operation": "unit_conversion",
                    "premises": ["p1"],
                    "rule_sources": [],
                    "applicability": [],
                    "conclusion_id": "c1",
                    "recomputed_value": float(res.value),
                    "recomputed_unit": "mmol/L",
                    "details": res.details,
                }
            ],
        }
        return signature(goal, facts, plan, PHYSICAL_UNITS)

    cert1 = _cert_for(1, ops.execute("unit_conversion", [node_ca], {"target_unit": "mmol/L", "valence": 1}, profile))
    cert2 = _cert_for(2, res_v2)
    assert '"electrolyte_valence:1"' in cert1["form"]["assumptions"]
    assert '"electrolyte_valence:2"' in cert2["form"]["assumptions"]
    assert not equivalent(cert1, cert2)


def test_reduce_implied_guards_eq_entails_ne() -> None:
    from claimlayer.v4.branch_proof import reduce_implied_guards

    reg = PHYSICAL_UNITS
    atom_enc = "enc_atom_1"
    atom_other = "other_atom_2"

    def _bound(_node):
        return {"argument": [[[[[atom_enc, 1]], "1"]], None]}

    k_eq_none, s_eq_none = normalize_guard_condition(
        {"op": "eq", "args": [{"input": "enc"}, {"const": "None"}]}, True, _bound, reg
    )
    k_ne_g12, s_ne_g12 = normalize_guard_condition(
        {"op": "eq", "args": [{"input": "enc"}, {"const": "Grade 1-2"}]}, False, _bound, reg
    )
    k_ne_g34, s_ne_g34 = normalize_guard_condition(
        {"op": "eq", "args": [{"input": "enc"}, {"const": "Grade 3-4"}]}, False, _bound, reg
    )
    k_other_ne, s_other_ne = normalize_guard_condition(
        {"op": "eq", "args": [{"input": "other"}, {"const": "Mild"}]},
        False,
        lambda _n: {"argument": [[[[[atom_other, 1]], "1"]], None]},
        reg,
    )
    specs = {
        k_eq_none: s_eq_none,
        k_ne_g12: s_ne_g12,
        k_ne_g34: s_ne_g34,
        k_other_ne: s_other_ne,
    }
    # When x == 'None' holds, x != 'Grade 1-2' and x != 'Grade 3-4' are entailed and reduced;
    # other_atom != 'Mild' has no eq on atom_other and MUST remain.
    reduced = reduce_implied_guards(
        [("p1", k_eq_none), ("dynamic", k_ne_g12), ("dynamic", k_ne_g34), ("dynamic", k_other_ne)],
        specs,
    )
    assert reduced == sorted([k_eq_none, k_other_ne])

    # Without an eq on enc_atom_1, ne guards MUST NOT be dropped
    reduced_no_eq = reduce_implied_guards([("dynamic", k_ne_g12), ("dynamic", k_ne_g34)], specs)
    assert reduced_no_eq == sorted([k_ne_g12, k_ne_g34])


def test_selector_findings_skips_rule_quotes_and_dynamic_branches() -> None:
    from claimlayer.v4.obligations import selector_findings

    sources = [
        {"document": {"document_id": "clinical_protocol", "text": "Age >= 50: +1. Tumor: metastatic = +6."}},
        {"document": {"document_id": "patient_note", "text": "Patient is 59 with metastatic tumor."}},
    ]
    verification = {
        "evidence_checks": [
            {"claim_id": "r1", "kind": "quote"},
            {"claim_id": "p1", "kind": "literal"},
            {"claim_id": "p2", "kind": "literal"},
        ],
        "goals": [
            {
                "goal_id": "g1",
                "proof": {"applicability_checks": [{"step_id": "s1", "fact_id": "p1", "passed": True}]},
                "verified_steps": [
                    {
                        "step_id": "s1",
                        "rule_sources": ["r1"],
                        "premises": ["p1", "p2"],
                        "details": {"decisions": [{"step_id": "s1", "operation": "if"}]},
                    },
                    {
                        "step_id": "s2",
                        "rule_sources": ["r1"],
                        "premises": ["p2"],
                        "details": {},
                    },
                ],
            }
        ],
    }
    items = [
        {"step_id": "s1", "fact_id": "r1", "document_id": "clinical_protocol", "quote": "Age >= 50: +1."},
        {"step_id": "s1", "fact_id": "p2", "document_id": "clinical_protocol", "quote": "Tumor: metastatic = +6."},
        {"step_id": "s2", "fact_id": "p2", "document_id": "clinical_protocol", "quote": "Tumor: metastatic = +6."},
    ]
    # r1 on s1 is a rule quote in rule_sources -> skipped; p2 on s1 is dynamically branched -> skipped;
    # p2 on s2 has neither static applicability check nor dynamic decisions -> flagged.
    findings = selector_findings(items, verification, sources)
    assert len(findings) == 1
    assert findings[0]["kind"] == "missing_selector"
    assert findings[0]["field"] == "s2"


def test_dimensionless_count_equivalence_and_ph_comparisons() -> None:
    from claimlayer.v4.quantities import equal_quantities
    from claimlayer.v4.reconstruction import ExpressionError, evaluate_expression

    # 1. Dimensionless count equals scalar None and certifies equivalent operation certificates
    assert equal_quantities({"value": 2, "unit": "count"}, {"value": 2, "unit": None}, PHYSICAL_UNITS)
    c_count = _build_threshold_cert(2, "2", "count", "lt", 8, None, sem_id=digest(["meas_count"]))
    c_none = _build_threshold_cert(2, "2", None, "lt", 8, None, sem_id=digest(["meas_count"]))
    assert equivalent(c_count, c_none)

    # 2. pH vs unitless relational comparison executes and matches qty(7.7, 'pH') in certificate
    val_ge, unit_ge = evaluate_expression(
        {"op": "ge", "args": [{"input": "ph_val"}, {"const": 7.7}]},
        {"ph_val": 7.8},
        units_env={"ph_val": "pH"},
        unit_registry=PHYSICAL_UNITS,
        return_unit=True,
    )
    assert val_ge is True and unit_ge is None

    # Adding pH and mmHg still raises UNIT_MISMATCH_IN_PROPOSED_EXPRESSION
    with pytest.raises(ExpressionError):
        evaluate_expression(
            {"op": "add", "args": [{"input": "ph_val"}, {"const": 1, "unit": "mmHg"}]},
            {"ph_val": 7.31},
            units_env={"ph_val": "pH"},
            unit_registry=PHYSICAL_UNITS,
        )

    c_ph_bare = _build_threshold_cert(7.8, "7.8", "pH", "ge", 7.7, None)
    c_ph_unit = _build_threshold_cert(7.8, "7.8", "pH", "ge", 7.7, "pH")
    assert equivalent(c_ph_bare, c_ph_unit)


def test_structural_drops_unknown_reuse_fact_when_supplied_in_facts() -> None:
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.structural import _envelope

    # Supplied in facts despite appearing in reuse_facts -> drops unknown entry cleanly
    raw_ok = {
        "patch": True,
        "reuse_facts": ["ph_val"],
        "facts": [{"name": "ph_val", "kind": "literal", "value": 7.31}],
        "goals": [{"predicate": "score"}],
    }
    changes = []
    _envelope(raw_ok, {"facts": [{"name": "other_fact"}]}, changes)
    assert "patch" not in raw_ok
    assert len(raw_ok["facts"]) == 1
    assert any(c.get("action") == "dropped_unknown_supplied" for c in changes)

    # Missing from both base and supplied -> still raises INVALID_PATCH
    raw_missing = {
        "patch": True,
        "reuse_facts": ["missing_fact"],
        "facts": [{"name": "ph_val", "kind": "literal", "value": 7.31}],
        "goals": [{"predicate": "score"}],
    }
    with pytest.raises(ContractError):
        _envelope(raw_missing, {"facts": [{"name": "other_fact"}]}, [])


def test_quantity_verifier_accepts_valence_conversions_and_affine_temperature() -> None:
    from fractions import Fraction
    from claimlayer.v4.justification import InferenceStep, VerificationObligation
    from claimlayer.v4.precision import display
    from claimlayer.v4.verifiers import QuantityVerifier, VerifierContext

    ops = build_default_operation_catalog()
    profile = DomainProfile(profile_id="test_physical", unit_registry=PHYSICAL_UNITS)
    qv = QuantityVerifier()
    obl = VerificationObligation(obligation_id="s1::quantities", family="quantities", description="Check units")

    def _run_qv(prem_val, prem_unit, params, conc_val, conc_unit, *, exact_ratio=None):
        p_node = ClaimNode(
            claim_id="p1",
            kind="extraction",
            predicate="obs",
            subject="patient",
            value=prem_val,
            unit=prem_unit,
            evidence=[_evidence("note", f"reading {prem_val} {prem_unit}")],
        )
        c_node = ClaimNode(
            claim_id="c1",
            kind="derivation",
            predicate="obs_conv",
            subject="patient",
            value=conc_val,
            unit=conc_unit,
            metadata={"exact_ratio": exact_ratio} if exact_ratio else {},
        )
        step = InferenceStep(
            step_id="s1",
            premises=("p1",),
            conclusion_id="c1",
            operation="unit_conversion",
            parameters=params,
        )
        ctx = VerifierContext(
            step=step,
            conclusion=c_node,
            premises=(p_node,),
            domain_profile=profile,
            documents={},
            layer="execution",
        )
        return qv.verify(obl, ctx)

    # 1. Monovalent mEq/L -> mmol/L (valence=1) verified end-to-end
    r_v1 = _run_qv(141, "mEq/L", {"target_unit": "mmol/L", "valence": 1}, 141, "mmol/L")
    assert r_v1.status == "verified"

    # 2. Divalent mEq/L -> mmol/L (valence=2) verified end-to-end, wrong numeric refuted
    r_v2 = _run_qv(4, "mEq/L", {"target_unit": "mmol/L", "valence": 2}, 2, "mmol/L")
    assert r_v2.status == "verified"
    r_v2_bad = _run_qv(4, "mEq/L", {"target_unit": "mmol/L", "valence": 2}, 4, "mmol/L")
    assert r_v2_bad.status == "refuted"

    # 3. degF <-> degC in operations + QuantityVerifier (exact + repeating fraction 99 degF -> 335/9 degC)
    node_f1 = ClaimNode(
        claim_id="p1", kind="extraction", predicate="temp_f", subject="patient",
        value=100.4, unit="degF", evidence=[_evidence("note", "100.4 degF")],
    )
    res_f1 = ops.execute("unit_conversion", [node_f1], {"target_unit": "degC"}, profile)
    assert res_f1.ok and res_f1.value == 38 and res_f1.unit == "degC"
    assert res_f1.details["affine_conversion"] == "degF_to_degC"
    assert _run_qv(100.4, "degF", {"target_unit": "degC"}, 38, "degC").status == "verified"

    node_f99 = ClaimNode(
        claim_id="p1", kind="extraction", predicate="temp_f", subject="patient",
        value=99, unit="degF", evidence=[_evidence("note", "99 degF")],
    )
    res_f99 = ops.execute("unit_conversion", [node_f99], {"target_unit": "degC"}, profile)
    assert res_f99.ok and res_f99.details["exact_ratio"] == "335/9"
    assert _run_qv(99, "degF", {"target_unit": "degC"}, res_f99.value, "degC", exact_ratio="335/9").status == "verified"

    node_c37 = ClaimNode(
        claim_id="p1", kind="extraction", predicate="temp_c", subject="patient",
        value=37, unit="degC", evidence=[_evidence("note", "37 degC")],
    )
    res_c37 = ops.execute("unit_conversion", [node_c37], {"target_unit": "degF"}, profile)
    assert res_c37.ok and res_c37.value == 98.6
    assert res_c37.details["affine_conversion"] == "degC_to_degF"
    assert _run_qv(37, "degC", {"target_unit": "degF"}, 98.6, "degF").status == "verified"

    # 4. Operation certificate equivalence: unit_conversion(degF -> degC) matches explicit (x - 32)*5/9 formula
    sem_t = digest(["temp_f"])
    facts_t = {
        "p1": _lit_fact("p1", "temp_f", 100.4, "degF", "100.4 degF", sem_t),
        "r1": _rule_fact("r1", "Temp(C) = (Temp(F) - 32) * 5 / 9"),
    }
    goal_uc = {
        "goal_id": "g1",
        "proof": {"root": "c1", "operand_leaves": ["p1"], "rule_leaves": [], "applicability_leaves": []},
        "verified_steps": [
            {
                "step_id": "s1",
                "operation": "unit_conversion",
                "premises": ["p1"],
                "rule_sources": [],
                "applicability": [],
                "conclusion_id": "c1",
                "recomputed_value": 38,
                "recomputed_unit": "degC",
                "details": res_f1.details,
            }
        ],
    }
    plan_uc = {"proposed_operations": [], "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "assumptions": []}]}], "assumptions": []}
    expr_f = {
        "op": "mul",
        "args": [
            {
                "op": "div",
                "args": [
                    {
                        "op": "mul",
                        "args": [
                            {
                                "op": "div",
                                "args": [
                                    {"op": "sub", "args": [{"input": "t"}, {"const": 32, "unit": "degF"}]},
                                    {"const": 1, "unit": "degF"},
                                ],
                            },
                            {"const": 5},
                        ],
                    },
                    {"const": 9},
                ],
            },
            {"const": 1, "unit": "degC"},
        ],
    }
    goal_fx = {
        "goal_id": "g1",
        "proof": {"root": "c1", "operand_leaves": ["p1"], "rule_leaves": ["r1"], "applicability_leaves": []},
        "verified_steps": [
            {
                "step_id": "s1",
                "operation": "temp_conv",
                "premises": ["p1"],
                "rule_sources": ["r1"],
                "applicability": [],
                "conclusion_id": "c1",
                "recomputed_value": 38,
                "recomputed_unit": "degC",
                "details": {"decisions": []},
            }
        ],
    }
    plan_fx = {
        "proposed_operations": [{"name": "temp_conv", "inputs": ["t"], "expression": expr_f}],
        "goals": [{"goal_id": "g1", "steps": [{"step_id": "s1", "assumptions": []}]}],
        "assumptions": [],
    }
    cert_uc = signature(goal_uc, facts_t, plan_uc, PHYSICAL_UNITS)
    cert_fx = signature(goal_fx, facts_t, plan_fx, PHYSICAL_UNITS)
    assert equivalent(cert_uc, cert_fx)
