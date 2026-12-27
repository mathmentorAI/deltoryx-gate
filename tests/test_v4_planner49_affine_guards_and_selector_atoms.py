"""Tests for gate-layers-planner-49: affine guard inversion and applicability selector atom translation."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from claimlayer.semantic.models import digest
from claimlayer.v4.branch_proof import normalize_guard_condition
from claimlayer.v4.continuity import progress
from claimlayer.v4.equivalence import guard_key, lattice_equivalent, signature
from claimlayer.v4.selector_alignment import reviewed_pairs, translate
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


def test_affine_temperature_and_negative_slope_guard_inversion() -> None:
    x_var = "temp_f_sym"
    var_dims = {x_var: "temperature_f", "z_var": None, "m_var": "mass_g"}

    p_f = [[[[x_var, 1]], "1"]]
    p_c = [[[[x_var, 1]], "5/9"], [[], "-160/9"]]
    p_k = [[[[x_var, 1]], "5/9"], [[], "45967/180"]]
    # Direct: T_F > 100.4 degF
    g_direct, b_direct = normalize_guard_condition(
        {"op": "gt", "args": [{"input": "tf"}, {"const": 100.4, "unit": "degF"}]},
        True,
        lambda node: {"argument": [p_f, "degF"]} if "input" in node else node,
        PHYSICAL_UNITS,
        bindings={"tf": [p_f, "degF"]},
        var_dims=var_dims,
    )
    # Converted to degC: (5/9)*T_F - 160/9 > 38 degC
    g_c, b_c = normalize_guard_condition(
        {"op": "gt", "args": [{"input": "tc"}, {"const": 38, "unit": "degC"}]},
        True,
        lambda node: {"argument": [p_c, "degC"]} if "input" in node else node,
        PHYSICAL_UNITS,
        bindings={"tc": [p_c, "degC"]},
        var_dims=var_dims,
    )
    # Converted to degK: (5/9)*T_F + 45967/180 > 311.15 degK
    g_k, b_k = normalize_guard_condition(
        {"op": "gt", "args": [{"input": "tk"}, {"const": 311.15, "unit": "degK"}]},
        True,
        lambda node: {"argument": [p_k, "degK"]} if "input" in node else node,
        PHYSICAL_UNITS,
        bindings={"tk": [p_k, "degK"]},
        var_dims=var_dims,
    )
    assert g_direct == g_c == g_k
    assert b_direct["dimension"] == b_c["dimension"] == b_k["dimension"] == "temperature_f"
    assert b_direct["threshold"] == b_c["threshold"] == b_k["threshold"] == "502/5"

    # Negative slope inversion: -2*z + 10 > 4  <=>  z < 3
    p_neg = [[[["z_var", 1]], "-2"], [[], "10"]]
    p_z = [[[["z_var", 1]], "1"]]
    g_neg, b_neg = normalize_guard_condition(
        {"op": "gt", "args": [{"input": "w"}, {"const": 4}]},
        True,
        lambda node: {"argument": [p_neg, None]} if "input" in node else node,
        PHYSICAL_UNITS,
        bindings={"w": [p_neg, None]},
        var_dims=var_dims,
    )
    g_z, b_z = normalize_guard_condition(
        {"op": "lt", "args": [{"input": "z"}, {"const": 3}]},
        True,
        lambda node: {"argument": [p_z, None]} if "input" in node else node,
        PHYSICAL_UNITS,
        bindings={"z": [p_z, None]},
        var_dims=var_dims,
    )
    assert g_neg == g_z
    assert b_neg["operator"] == b_z["operator"] == "lt"
    assert b_neg["threshold"] == b_z["threshold"] == "3"

    # Non-affine cross-dimension inversion (mass_g vs length_m) MUST NOT invert to m_var
    p_cross = [[[["m_var", 1]], "2"]]
    g_cross, b_cross = normalize_guard_condition(
        {"op": "gt", "args": [{"input": "u"}, {"const": 5, "unit": "m"}]},
        True,
        lambda node: {"argument": [p_cross, "m"]} if "input" in node else node,
        PHYSICAL_UNITS,
        bindings={"u": [p_cross, "m"]},
        var_dims=var_dims,
    )
    assert b_cross["operand_key"] != "m_var"
    assert b_cross["dimension"] == "length_m"


def test_selector_alignment_translates_applicability_atom_only() -> None:
    old_atom = "atom_literal_man"
    new_atom = "atom_interpreted_male"
    old_g = guard_key(old_atom, {"operator": "eq", "value": "man", "unit": None})
    new_g = guard_key(new_atom, {"operator": "eq", "value": "Male", "unit": None})
    shared_op = "atom_weight"

    old_form = {
        "version": "exact-expression-3",
        "terms": [[[[shared_op, 1]], "1"]],
        "unit": "mL/min",
        "nonzero": [],
        "inputs": sorted([shared_op, old_atom]),
        "guards": [old_g],
        "assumptions": [],
    }
    new_form = {
        "version": "exact-expression-3",
        "terms": [[[[shared_op, 1]], "1"]],
        "unit": "mL/min",
        "nonzero": [],
        "inputs": sorted([shared_op, new_atom]),
        "guards": [new_g],
        "assumptions": [],
    }
    old_cert = {"form": old_form, "fingerprint": digest(old_form)}
    new_cert = {"form": new_form, "fingerprint": digest(new_form)}

    bridge = {
        "old_key": old_g,
        "new_key": new_g,
        "old_atom": old_atom,
        "new_atom": new_atom,
    }
    assert translate(old_cert, new_cert, [bridge]) is True

    # MUST reject if old_atom participates in terms (arithmetic operand)
    old_terms_form = dict(old_form, terms=[[[[old_atom, 1]], "1"]])
    new_terms_form = dict(new_form, terms=[[[[new_atom, 1]], "1"]])
    assert translate(
        {"form": old_terms_form, "fingerprint": digest(old_terms_form)},
        {"form": new_terms_form, "fingerprint": digest(new_terms_form)},
        [bridge],
    ) is False

    # MUST reject if old_atom participates in nonzero
    old_nz_form = dict(old_form, nonzero=[old_atom])
    new_nz_form = dict(new_form, nonzero=[new_atom])
    assert translate(
        {"form": old_nz_form, "fingerprint": digest(old_nz_form)},
        {"form": new_nz_form, "fingerprint": digest(new_nz_form)},
        [bridge],
    ) is False


def test_replay_batch4_302_and_batch4_2_receipts_if_present() -> None:
    run_dir = (
        Path(__file__).resolve().parents[2]
        / ".build"
        / "medcalc_verified"
        / "unseen_batch4_planner48_20261219T181644Z"
    )
    if not run_dir.exists():
        return

    # batch4_302: re-certifying init and q0 produces lattice_equivalent == True
    r302 = json.loads((run_dir / "receipts" / "batch4_302.json").read_text())
    init_gr = r302["arm_b"]["gate_receipt"]
    q0_gr = r302["arm_c"]["question_receipts"][0]
    c_init = signature(
        init_gr["verification"]["payload"]["goals"][0],
        {f["claim_id"]: f for f in init_gr["verification"]["payload"]["evidence_checks"]},
        init_gr["plan"]["payload"],
        PHYSICAL_UNITS,
    )
    c_q0 = signature(
        q0_gr["verification"]["payload"]["goals"][0],
        {f["claim_id"]: f for f in q0_gr["verification"]["payload"]["evidence_checks"]},
        q0_gr["plan"]["payload"],
        PHYSICAL_UNITS,
    )
    assert lattice_equivalent(c_init, c_q0) is True

    # batch4_2: re-evaluating q1 progress with the approved review proposal closes o4 and o6
    r2 = json.loads((run_dir / "receipts" / "batch4_2.json").read_text())
    q1_gr = r2["arm_c"]["question_receipts"][1]
    vp = q1_gr["verification"]["payload"]
    cont = q1_gr["context"]["payload"]["continuity"]
    rev_prop = q1_gr["trace"]["attempts"][-1]["review"]["raw_proposal"]
    res = progress(cont, vp, rev_prop, PHYSICAL_UNITS)
    assert res["status"] == "fulfilled"
    by_oid = {c["obligation_id"]: c for c in res["checks"]}
    assert by_oid["o4"]["status"] == "rechecked"
    assert by_oid["o4"]["comparison"] == "contextual_selector"
    assert by_oid["o6"]["status"] == "rechecked"
