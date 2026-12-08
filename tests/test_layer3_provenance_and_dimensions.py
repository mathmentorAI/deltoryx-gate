"""Engineering checks for Layer 3 own-span entity provenance vs. swaps and Layer 5 spread dimension handling."""
from __future__ import annotations

from _layer_fixtures import PROFILE, PRODUCER, codes, goal_row, run, step
from claimlayer.v4.context import build_context
from claimlayer.v4.premise_builder import build_premises
from claimlayer.v4.task_interpretation import capture_task


def test_section_heading_and_own_document_provenance_are_admitted():
    sources = {
        "executed_indenture_2026": (
            "Section 7.01: Events of Default. Failure to pay interest continuing for 5 business days constitutes an Event of Default.\n"
            "Section 9.01: Optional Clean-Up Call. Servicer may redeem the Notes when Pool Balance falls to 10% of Initial Pool Balance."
        ),
        "draft_offering_memorandum": (
            "Section 7.01: Events of Default. Failure to pay interest continuing for 30 days constitutes an Event of Default.\n"
            "Section 9.01: Optional Clean-Up Call. Servicer may redeem the Notes when Pool Balance falls to 15% of Initial Pool Balance."
        ),
    }
    ctx = build_context(sources, "Clean-up call threshold is 5% higher")
    task = capture_task(
        {
            "goals": [
                {
                    "goal_id": "g1",
                    "original_quote": "Clean-up call threshold is 5% higher",
                    "kind": "fact",
                    "subject": "clean_up_call",
                    "predicate": "threshold_diff",
                    "value": 5,
                    "unit": "percentage_point",
                }
            ]
        },
        ctx,
        PRODUCER,
    )
    prem = build_premises(
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "executed_indenture_2026",
                "line_start": 2,
                "line_end": 2,
                "entity": "Executed Indenture Section 9.01 Optional Clean-Up Call",
                "event": "Servicer may redeem the Notes when Pool Balance falls to",
                "predicate": "cleanup_call_threshold",
                "value": 10,
                "unit": "percent",
            },
            {
                "claim_id": "p2",
                "kind": "literal",
                "document_id": "draft_offering_memorandum",
                "line_start": 1,
                "line_end": 1,
                "entity": "Section 7.01: Events of Default (draft Offering Memorandum)",
                "event": "Failure to pay interest continuing for",
                "predicate": "cure_period",
                "value": 30,
                "unit": "calendar_days",
            },
        ],
        ctx,
        task,
        PROFILE,
        PRODUCER,
    )
    assert prem.payload["rejected"] == []
    assert [r["grade"] for r in prem.payload["admitted"]] == ["A", "A"]


def test_unified_diff_file_path_entity_provenance_is_admitted():
    diff_text = (
        "diff --git a/web/electron/src/workspaceSocket.js b/web/electron/src/workspaceSocket.js\n"
        "--- a/web/electron/src/workspaceSocket.js\n"
        "+++ b/web/electron/src/workspaceSocket.js\n"
        "@@ -10,1 +10,2 @@\n"
        " // Existing comment\n"
        "+const TIMEOUT_MS = 30000;\n"
    )
    ctx = build_context({"diff_src": diff_text}, "Timeout is 30000")
    task = capture_task(
        {
            "goals": [
                {
                    "goal_id": "g1",
                    "original_quote": "Timeout is 30000",
                    "kind": "fact",
                    "subject": "timeout",
                    "predicate": "timeout_ms",
                    "value": 30000,
                    "unit": None,
                }
            ]
        },
        ctx,
        PRODUCER,
    )
    prem = build_premises(
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "diff_src",
                "line_start": 6,
                "line_end": 6,
                "entity": "web/electron/src/workspaceSocket.js",
                "event": "const TIMEOUT_MS =",
                "predicate": "timeout_ms",
                "value": 30000,
                "unit": None,
            }
        ],
        ctx,
        task,
        PROFILE,
        PRODUCER,
    )
    assert prem.payload["rejected"] == []
    assert prem.payload["admitted"][0]["grade"] == "A"


def test_negative_anti_swap_guards_still_reject_entity_clause_and_foreign_doc_swaps():
    # 1. Cross-clause entity swap in same sentence
    ctx1 = build_context({"doc": "Alpha Corp revenue was 500 EUR, and Beta Corp revenue was 800 EUR."}, "Alpha Corp revenue was 800 EUR")
    task1 = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "Alpha Corp revenue was 800 EUR", "kind": "fact", "subject": "Alpha Corp", "predicate": "revenue", "value": 800, "unit": "EUR"}]},
        ctx1,
        PRODUCER,
    )
    prem1 = build_premises(
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "doc",
                "quote": "Alpha Corp revenue was 500 EUR, and Beta Corp revenue was 800 EUR.",
                "entity": "Alpha Corp",
                "event": "revenue was",
                "predicate": "revenue",
                "value": 800,
                "unit": "EUR",
            }
        ],
        ctx1,
        task1,
        PROFILE,
        PRODUCER,
    )
    assert prem1.payload["admitted"] == []
    assert prem1.payload["rejected"][0]["code"] == "ENTITY_VALUE_CLAUSE_MISMATCH"

    # 2. Foreign document qualifier swap
    sources2 = {
        "executed_indenture_2026": "Section 9.01: Optional Clean-Up Call. Servicer may redeem the Notes when Pool Balance falls to 10% of Initial Pool Balance.",
        "draft_offering_memorandum": "Section 9.01: Optional Clean-Up Call. Servicer may redeem the Notes when Pool Balance falls to 15% of Initial Pool Balance.",
    }
    ctx2 = build_context(sources2, "Draft call is 10%")
    task2 = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "Draft call is 10%", "kind": "fact", "subject": "Draft", "predicate": "call", "value": 10, "unit": "percent"}]},
        ctx2,
        PRODUCER,
    )
    prem2 = build_premises(
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "executed_indenture_2026",
                "line_start": 1,
                "line_end": 1,
                "entity": "Draft Offering Memorandum Section 9.01",
                "event": "Servicer may redeem the Notes when Pool Balance falls to",
                "predicate": "call",
                "value": 10,
                "unit": "percent",
            }
        ],
        ctx2,
        task2,
        PROFILE,
        PRODUCER,
    )
    assert prem2.payload["admitted"] == []
    assert prem2.payload["rejected"][0]["code"] == "ENTITY_VALUE_CLAUSE_MISMATCH"

    # 3. Unrelated narrative sentence before target clause
    ctx3 = build_context({"doc": "Acme Corp report.\nBeta Corp revenue was 500 EUR."}, "Acme Corp revenue was 500 EUR")
    task3 = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "Acme Corp revenue was 500 EUR", "kind": "fact", "subject": "Acme Corp", "predicate": "revenue", "value": 500, "unit": "EUR"}]},
        ctx3,
        PRODUCER,
    )
    prem3 = build_premises(
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "doc",
                "quote": "Acme Corp report.\nBeta Corp revenue was 500 EUR.",
                "entity": "Acme Corp",
                "event": "revenue was",
                "predicate": "revenue",
                "value": 500,
                "unit": "EUR",
            }
        ],
        ctx3,
        task3,
        PROFILE,
        PRODUCER,
    )
    assert prem3.payload["admitted"] == []
    assert prem3.payload["rejected"][0]["code"] == "ENTITY_VALUE_CLAUSE_MISMATCH"


def test_rate_spread_dimensions_compatible_with_explicit_assumption():
    for target_val, target_unit in ((0.25, "percentage_point"), (25, "basis_point")):
        _, _, _, ver = run(
            {
                "executed": "Class C Notes bear interest at 6.75% per annum.",
                "draft": "Class C Notes bear interest at 6.50% per annum.",
            },
            f"Spread is {target_val} {target_unit}",
            {"subject": "Class C Notes", "predicate": "coupon_spread", "value": target_val, "unit": target_unit},
            [
                {
                    "claim_id": "p1",
                    "kind": "literal",
                    "document_id": "executed",
                    "quote": "Class C Notes bear interest at 6.75% per annum.",
                    "entity": "Class C Notes",
                    "event": "bear interest at",
                    "predicate": "coupon",
                    "value": 6.75,
                    "unit": "percent_per_annum",
                },
                {
                    "claim_id": "p2",
                    "kind": "literal",
                    "document_id": "draft",
                    "quote": "Class C Notes bear interest at 6.50% per annum.",
                    "entity": "Class C Notes",
                    "event": "bear interest at",
                    "predicate": "coupon",
                    "value": 6.50,
                    "unit": "percent_per_annum",
                },
            ],
            [
                step(
                    "sub",
                    premises=["p1", "p2"],
                    output={"subject": "Class C Notes", "predicate": "coupon_spread", "revision": "source", "scope": {}, "conditions": []},
                )
            ],
        )
        row = goal_row(ver)
        assert row["derivation_status"] == "valid"
        assert row["formal_comparison"] == "satisfied"
        assert "annual_rate_spread_unit_assumed" in row["assumptions"]


def test_strict_dimension_incompatibility_preserved_with_structured_diagnostics():
    # percent (ratio) vs percentage_point (ratio_difference) must stay incompatible
    _, _, _, ver_ratio = run(
        {"doc": "Rate is 0.25%."},
        "Difference is 0.25 pp",
        {"subject": "Rate", "predicate": "diff", "value": 0.25, "unit": "percentage_point"},
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "doc",
                "quote": "Rate is 0.25%.",
                "entity": "Rate",
                "event": "is",
                "predicate": "diff",
                "value": 0.25,
                "unit": "percent",
            }
        ],
        [
            step(
                "identity",
                premises=["p1"],
                output={"subject": "Rate", "predicate": "diff", "revision": "source", "scope": {}, "conditions": []},
            )
        ],
    )
    assert "INCOMPATIBLE_TARGET_DIMENSIONS" in codes(ver_ratio)
    issue_ratio = next(i for i in goal_row(ver_ratio)["issues"] if i["code"] == "INCOMPATIBLE_TARGET_DIMENSIONS")
    assert issue_ratio["computed_dimension"] == "ratio"
    assert issue_ratio["goal_dimension"] == "ratio_difference"
    assert "reinterpretation=true" in issue_ratio["required_change"]

    # business_days vs calendar_days must stay strictly incompatible
    _, _, _, ver_days = run(
        {"doc": "Cure period is 5 business days."},
        "Cure period is 5 days",
        {"subject": "Cure period", "predicate": "cure", "value": 5, "unit": "calendar_days"},
        [
            {
                "claim_id": "p1",
                "kind": "literal",
                "document_id": "doc",
                "quote": "Cure period is 5 business days.",
                "entity": "Cure period",
                "event": "is",
                "predicate": "cure",
                "value": 5,
                "unit": "business_days",
            }
        ],
        [
            step(
                "identity",
                premises=["p1"],
                output={"subject": "Cure period", "predicate": "cure", "revision": "source", "scope": {}, "conditions": []},
            )
        ],
    )
    assert "INCOMPATIBLE_TARGET_DIMENSIONS" in codes(ver_days)
    issue_days = next(i for i in goal_row(ver_days)["issues"] if i["code"] == "INCOMPATIBLE_TARGET_DIMENSIONS")
    assert issue_days["computed_dimension"] == "duration_business_days"
    assert issue_days["goal_dimension"] == "duration_calendar_days"
