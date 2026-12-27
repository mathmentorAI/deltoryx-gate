"""Engineering checks for Layer 5 financial modeling assumptions and structured mismatch diagnostics."""
from __future__ import annotations

from _layer_fixtures import PROFILE, goal_row, run, step
from claimlayer.v4.justification import ClaimNode, InferenceStep, VerificationObligation
from claimlayer.v4.verifiers import DEFAULT_VERIFIER_REGISTRY, VerifierContext


def test_pct_financial_derivation_attaches_assumptions_without_secret_refutation():
    _, _, _, ver = run(
        {
            "doc": "Class C Notes have principal of 50,000,000 USD and coupon rate of 6.75% per annum."
        },
        "Class C Notes annual interest is 3,375,000 USD",
        {"subject": "Class C Notes", "predicate": "annual_interest", "value": 3375000, "unit": "USD"},
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "doc",
                "quote": "principal of 50,000,000 USD",
                "entity": "Class C Notes",
                "event": "principal",
                "predicate": "principal",
                "value": 50000000,
                "unit": "USD",
            },
            {
                "claim_id": "p2",
                "kind": "literal",
                "document_id": "doc",
                "quote": "coupon rate of 6.75% per annum",
                "entity": "Class C Notes",
                "event": "coupon rate",
                "predicate": "coupon_rate",
                "value": 6.75,
                "unit": "percent_per_annum",
            },
        ],
        [
            step(
                "pct",
                premises=["p1", "p2"],
                output={"subject": "Class C Notes", "predicate": "annual_interest", "revision": "source", "scope": {}, "conditions": []},
            )
        ],
    )
    row = goal_row(ver)
    assert row["derivation_status"] == "valid"
    assert row["formal_comparison"] == "satisfied"
    assert row["conclusion"]["value"] == 3375000
    assert "constant_principal" in row["assumptions"]
    assert "simple_annual_calculation_and_no_amortization_or_day_count_adjustments" in row["assumptions"]


def test_explicit_correspondence_refutation_still_triggers_and_surfaces_evidence():
    nodes = {
        "p1": ClaimNode("p1", kind="extraction", subject="Class C Notes", predicate="principal", value=50000000, unit="USD", text="50000000 USD"),
        "p2": ClaimNode("p2", kind="extraction", subject="Class C Notes", predicate="coupon_rate", value=6.75, unit="percent", text="6.75%"),
        "c1": ClaimNode("c1", kind="derivation", subject="Class C Notes", predicate="annual_interest", value=3375000, unit="USD", text="pct(p1,p2) = 3375000"),
    }
    ob = VerificationObligation(
        "mandatory::financial_derivation_assumptions",
        "quantities",
        "Check financial derivation assumptions",
        parameters={"mandatory_check": "financial_derivation_assumptions"},
    )
    inf_step = InferenceStep("mandatory::conclusion", ("p1", "p2"), "c1", "pct", obligations=(ob,))
    q_verifier = DEFAULT_VERIFIER_REGISTRY.get("quantities")
    res = q_verifier.verify(
        ob,
        VerifierContext(
            step=inf_step,
            conclusion=nodes["c1"],
            premises=(nodes["p1"], nodes["p2"]),
            domain_profile=PROFILE,
            correspondence_facts={"response_checked": True, "financial_assumptions_disclosed": False},
        ),
    )
    assert res.status == "refuted"
    assert res.reasons == ("OMITTED_DERIVATION_ASSUMPTIONS",)
    assert res.evidence["response_disclosed_assumptions"] is False

    # Opt-in explicit assumption check via step parameters also preserves evidence on FORMAL_OBLIGATION_REFUTED.
    _, _, _, ver_optin = run(
        {"doc": "Class C Notes have principal of 50,000,000 USD and coupon rate of 6.75% per annum."},
        "Class C Notes annual interest is 3,375,000 USD",
        {"subject": "Class C Notes", "predicate": "annual_interest", "value": 3375000, "unit": "USD"},
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "doc", "quote": "principal of 50,000,000 USD",
             "entity": "Class C Notes", "event": "principal", "predicate": "principal", "value": 50000000, "unit": "USD"},
            {"claim_id": "p2", "kind": "literal", "document_id": "doc", "quote": "coupon rate of 6.75% per annum",
             "entity": "Class C Notes", "event": "coupon rate", "predicate": "coupon_rate", "value": 6.75, "unit": "percent_per_annum"},
        ],
        [
            step(
                "pct",
                params={"require_explicit_assumptions": True},
                premises=["p1", "p2"],
                output={"subject": "Class C Notes", "predicate": "annual_interest", "revision": "source", "scope": {}, "conditions": []},
            )
        ],
    )
    row = goal_row(ver_optin)
    assert row["derivation_status"] == "invalid"
    issue = next(i for i in row["issues"] if i["code"] == "FORMAL_OBLIGATION_REFUTED")
    assert issue["obligation_id"] == "mandatory::financial_derivation_assumptions"
    assert "constant_principal" in issue["evidence"]["missing_assumptions"]


def test_formal_target_mismatch_reports_exact_mismatched_fields():
    _, _, _, ver = run(
        {"doc": "Notes coupon is 6.75%."},
        "Notes coupon is 6.75%",
        {"subject": "Notes", "predicate": "coupon", "value": 6.75, "unit": "percent", "scope": {"class": "C"}},
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "doc",
                "quote": "Notes coupon is 6.75%.",
                "entity": "Notes",
                "event": "coupon",
                "predicate": "coupon",
                "value": 6.75,
                "unit": "percent",
                "scope": {"class": "C", "extra": "only_in_step"},
            }
        ],
        [
            step(
                "identity",
                premises=["p1"],
                output={"subject": "Notes", "predicate": "coupon", "revision": "source", "scope": {"class": "C", "extra": "only_in_step"}, "conditions": []},
            )
        ],
    )
    row = goal_row(ver)
    assert row["derivation_status"] == "invalid"
    issue = next(i for i in row["issues"] if i["code"] == "FORMAL_TARGET_MISMATCH")
    assert "scope" in issue["mismatched_fields"]
    assert issue["mismatched_fields"]["scope"]["expected_goal"] == {"class": "C"}
    assert issue["mismatched_fields"]["scope"]["computed_output"] == {"class": "C", "extra": "only_in_step"}
