"""Engineering only. Token spans, schema and repair envelope invariants."""
import pytest

from claimlayer.v4.plan_synthesis import build_derivation_plan_schema, merge_repair
from claimlayer.v4.premise_grounding import _quantity_spans
from claimlayer.v4.vocabulary import PHYSICAL_UNITS


@pytest.mark.parametrize("text, expected", [
    ("Index (BP) 37/21", []),
    ("7 ft = 84 in", ["ft", "in"]),
    ("37kg", ["kg"]),
    ("six feet", ["ft"]),
    ("2 m", ["m"]),
    ("8 USD and 14 EUR", ["USD", "EUR"]),
    ("4 weeks", ["weeks"]),
    ("3.5 mg/dL", ["mg/dL"]),
])
def test_local_quantity_tokens(text, expected):
    assert [row[3] for row in _quantity_spans(text, PHYSICAL_UNITS)] == expected


def test_nullable_metadata_contract():
    properties = build_derivation_plan_schema(document_ids=[], units=[])["properties"]
    for variant in properties["premises"]["items"]["anyOf"]:
        assert "null" in variant["properties"]["entity"]["type"]
    fields = properties["plans"]["items"]["properties"]["steps"]["items"]["properties"]
    assert "null" in fields["output"]["type"]


def test_repair_envelope_preserves_unedited_records():
    base = dict(premises=[dict(claim_id="a"), dict(claim_id="b")], plans=[])
    change = dict(claim_id="b", label="new")
    merged = merge_repair(base, dict(premises=[change]))
    assert merged["premises"] == [dict(claim_id="a"), change]
    assert "label" not in base["premises"][1]
    for invalid in ([change, change], [dict(claim_id="unknown")], []):
        with pytest.raises(ValueError):
            merge_repair(base, dict(premises=invalid))


@pytest.mark.parametrize("field", ["operation", "premises", "conclusion_id"])
def test_patch_requires_stable_step_edges(field):
    step = dict(step_id="s", operation="op", premises=["p"], conclusion_id="z")
    group = dict(goal_id="g", conclusion_id="z", steps=[step])
    base = dict(premises=[], plans=[group])
    changed = {**step, field: ["q"] if field == "premises" else "new"}
    with pytest.raises(ValueError, match="REPAIR_REQUIRES_FULL_PLAN"):
        merge_repair(base, dict(plans=[{**group, "steps": [changed]}]))


def test_converted_quantity_preserves_source_sign():
    from claimlayer.v4.premise_grounding import _find_matching_clauses_for_value

    for source, value in [("-2 m", 200), ("2 m", -200)]:
        _, error = _find_matching_clauses_for_value([source], value, "cm", PHYSICAL_UNITS)
        assert error == "DIRECTION_SIGN_MISMATCH"
    assert _find_matching_clauses_for_value(["-2 m"], -200, "cm", PHYSICAL_UNITS)[1] is None
