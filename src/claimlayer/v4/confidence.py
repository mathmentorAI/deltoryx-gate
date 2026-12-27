"""Deterministic [0, 1] confidence bounds and optional Wilson empirical calibration intervals.

Distinguishes two distinct objects:
1. Formal evidence bounds (`formal_evidence_bounds`): deterministic interval [lower, upper] in [0, 1]
   derived from verified support, formal conflict, verification coverage, reliability grade (A..E),
   and mechanical claim coverage. Conditional on model_task_interpretation; never mislabeled as
   a statistical probability.
2. Empirical confidence interval (`wilson_95`): 95% Wilson score interval computed ONLY when held-out
   calibration sample counts (`wilson_bins`) are supplied in DomainProfile.calibration.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# Policy weights per weakest-dependency reliability grade (not statistical probabilities).
GRADE_LOWER_WEIGHTS: dict[str, float] = {
    "A": 1.0,
    "B": 0.9,
    "C": 0.75,
    "D": 0.4,
    "E": 0.35,
}


def _clamp01(value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return round(val, 6)


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute a two-sided Wilson score interval in [0, 1] for binomial counts."""
    if type(successes) is not int or type(total) is not int or total < 1 or not (0 <= successes <= total):
        raise ValueError("wilson_interval requires integers 0 <= successes <= total and total >= 1.")
    z_val = float(z)
    if not math.isfinite(z_val) or z_val <= 0.0:
        raise ValueError("z must be a positive finite float.")
    n = float(total)
    p = float(successes) / n
    z2 = z_val * z_val
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z_val * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = _clamp01(center - half)
    hi = _clamp01(max(lo, center + half))
    return lo, hi


def vacuous_confidence_interval(reason: str = "not_run") -> dict[str, Any]:
    """Return maximally uninformative [0, 1] interval when verification could not complete."""
    return {
        "lower": 0.0,
        "upper": 1.0,
        "width": 1.0,
        "kind": "formal_evidence_bounds",
        "conditional_on": "model_task_interpretation",
        "claim_coverage_ratio": None,
        "basis": reason,
        "goal_intervals": [],
    }


def goal_confidence_interval(goal_row: Mapping[str, Any]) -> dict[str, Any]:
    """Compute deterministic [lower, upper] evidence bounds in [0, 1] for one goal receipt."""
    status = str(goal_row.get("derivation_status") or "not_run")
    comparison = str(goal_row.get("formal_comparison") or "not_evaluated")
    grade_raw = (goal_row.get("reliability") or {}).get("grade")
    grade = str(grade_raw) if isinstance(grade_raw, str) and grade_raw in GRADE_LOWER_WEIGHTS else None
    grade_w = GRADE_LOWER_WEIGHTS[grade] if grade is not None else GRADE_LOWER_WEIGHTS["E"]

    if status != "valid" or comparison not in ("satisfied", "contradicted"):
        return {
            "goal_id": goal_row.get("goal_id"),
            "lower": 0.0,
            "upper": 1.0,
            "width": 1.0,
            "kind": "formal_evidence_bounds",
            "grade": grade,
            "basis": f"{status}:{comparison}",
        }

    if comparison == "contradicted":
        lo = 0.0
        hi = _clamp01(1.0 - grade_w)
        return {
            "goal_id": goal_row.get("goal_id"),
            "lower": lo,
            "upper": hi,
            "width": _clamp01(hi - lo),
            "kind": "formal_evidence_bounds",
            "grade": grade,
            "basis": "formal_contradiction",
        }

    fc = goal_row.get("formal_checks") or {}
    support = float(fc.get("evidence_support_index", 1.0))
    conflict = float(fc.get("conflict_index", 0.0))
    verif_cov = float(fc.get("verification_coverage", 1.0))

    lo = _clamp01(support * verif_cov * grade_w)
    hi = _clamp01(max(lo, 1.0 - conflict))
    return {
        "goal_id": goal_row.get("goal_id"),
        "lower": lo,
        "upper": hi,
        "width": _clamp01(hi - lo),
        "kind": "formal_evidence_bounds",
        "grade": grade,
        "basis": "formal_satisfaction",
    }


def compute_verification_confidence(
    goals: Sequence[Mapping[str, Any]],
    *,
    claim_coverage: Mapping[str, Any] | None = None,
    calibration: Any = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, float | None, str]:
    """Aggregate goal intervals and optional empirical Wilson 95% calibration."""
    goal_ivs = [goal_confidence_interval(g) for g in goals]
    cov_ratio_raw = (claim_coverage or {}).get("coverage_ratio")
    cov_ratio = _clamp01(float(cov_ratio_raw)) if cov_ratio_raw is not None else 1.0

    if not goal_ivs:
        ci = vacuous_confidence_interval("no_declared_goals")
        ci["claim_coverage_ratio"] = cov_ratio_raw
        return ci, None, None, "uncalibrated"

    agg_lower = min(iv["lower"] for iv in goal_ivs)
    agg_upper = min(iv["upper"] for iv in goal_ivs)
    if cov_ratio_raw is not None and cov_ratio < 1.0:
        agg_lower = _clamp01(agg_lower * cov_ratio)
    agg_upper = _clamp01(max(agg_lower, agg_upper))

    ci: dict[str, Any] = {
        "lower": agg_lower,
        "upper": agg_upper,
        "width": _clamp01(agg_upper - agg_lower),
        "kind": "formal_evidence_bounds",
        "conditional_on": "model_task_interpretation",
        "claim_coverage_ratio": cov_ratio_raw,
        "goal_intervals": goal_ivs,
    }

    empirical_iv: dict[str, Any] | None = None
    calibrated_prob: float | None = None
    calibration_status = "uncalibrated"

    if calibration is not None:
        cal_iv_fn = getattr(calibration, "calibrate_interval", None)
        if callable(cal_iv_fn):
            empirical_iv = cal_iv_fn(agg_lower)
            if empirical_iv is not None:
                calibrated_prob = round(float(empirical_iv["successes"]) / float(empirical_iv["sample_size"]), 6)
                calibration_status = "calibrated"
        if calibrated_prob is None:
            cal_fn = getattr(calibration, "calibrate_correctness", None)
            if callable(cal_fn):
                calibrated_prob = cal_fn(agg_lower)
                if calibrated_prob is not None:
                    calibration_status = "calibrated"

    return ci, empirical_iv, calibrated_prob, calibration_status
