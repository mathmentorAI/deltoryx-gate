"""Synthetic unit tests for boolean_basis (stated, inferred, not_mentioned) and policy toggle."""
from __future__ import annotations

import pytest

from claimlayer.semantic.models import SourceDocument
from claimlayer.v4.orchestration import verify_claim
from claimlayer.v4.plan_synthesis import DERIVATION_PLANNER_PROMPT_VERSION, build_named_schema
from claimlayer.v4.premise_builder import bind_premise
from claimlayer.v4.vocabulary import PHYSICAL_UNITS, STANDARD_UNITS


class _StubModel:
    def __init__(self, responses):
        self.identity = {"transport": "conversation"}
        self._responses = list(responses)
        self._idx = 0

    def complete(self, system, payload, response_format=None):
        out = self._responses[self._idx]
        self._idx += 1
        return {"output": out, "usage": {}, "response_model": "stub-1", "provider_response": {}}


def _doc(doc_id: str, text: str) -> dict[str, SourceDocument]:
    return {doc_id: SourceDocument(document_id=doc_id, text=text)}


def test_bind_premise_boolean_basis_values_and_rejections():
    docs = _doc("note", "The inspector reported absence of leaks and minor surface wear.")

    # stated (works cleanly with value=True even on a negative-sounding criterion)
    rec_stated = bind_premise(
        {
            "claim_id": "p1",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "The inspector reported absence of leaks and minor surface wear.",
            "entity": "unit_7",
            "predicate": "absence_of_leaks",
            "concept": "absence of leaks",
            "value": True,
            "unit": None,
            "boolean_basis": "stated",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_stated["grade"] == "E"
    assert rec_stated["boolean_basis"] == "stated"

    # inferred requires nonempty basis_note
    with pytest.raises(ValueError, match="MISSING_BASIS_NOTE"):
        bind_premise(
            {
                "claim_id": "p2",
                "kind": "interpreted",
                "document_id": "note",
                "quote": "The inspector reported absence of leaks and minor surface wear.",
                "entity": "unit_7",
                "predicate": "needs_repaint",
                "concept": "needs repaint",
                "value": True,
                "unit": None,
                "boolean_basis": "inferred",
            },
            docs,
            STANDARD_UNITS,
        )

    rec_inf = bind_premise(
        {
            "claim_id": "p2",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "The inspector reported absence of leaks and minor surface wear.",
            "entity": "unit_7",
            "predicate": "needs_repaint",
            "concept": "needs repaint",
            "value": True,
            "unit": None,
            "boolean_basis": "inferred",
            "basis_note": "Minor surface wear triggers cosmetic repainting.",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_inf["grade"] == "E"
    assert rec_inf["boolean_basis"] == "inferred"
    assert rec_inf["basis_note"] == "Minor surface wear triggers cosmetic repainting."

    # affirmed / negated are explicitly rejected
    for bad_basis in ("affirmed", "negated", "assumed"):
        with pytest.raises(ValueError, match="INVALID_BOOLEAN_BASIS"):
            bind_premise(
                {
                    "claim_id": "p3",
                    "kind": "interpreted",
                    "document_id": "note",
                    "quote": "The inspector reported absence of leaks and minor surface wear.",
                    "entity": "unit_7",
                    "predicate": "leaks",
                    "concept": "leaks",
                    "value": False,
                    "unit": None,
                    "boolean_basis": bad_basis,
                },
                docs,
                STANDARD_UNITS,
            )

    # not_mentioned is allowed WITHOUT quote
    rec_nm = bind_premise(
        {
            "claim_id": "p4",
            "kind": "interpreted",
            "document_id": "note",
            "entity": "unit_7",
            "predicate": "structural_crack",
            "concept": "structural crack",
            "value": False,
            "unit": None,
            "boolean_basis": "not_mentioned",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_nm["grade"] == "E"
    assert rec_nm["boolean_basis"] == "not_mentioned"
    assert rec_nm["evidence"]["quote"] == ""
    assert "boolean_not_mentioned" in rec_nm["checks_passed"]


def test_verify_claim_not_mentioned_informs_by_default_and_escalates_by_policy():
    sources = {
        "record": "Inspection report: pump pressure is stable.",
        "policy_doc": "Checklist rule: add 1 point if vibration is present, 0 otherwise; add 1 point if corrosion is present.",
    }
    claim = "The checklist score is 0."
    proposal = {
        "facts": [
            {
                "name": "rule_vib",
                "kind": "quote",
                "document_id": "policy_doc",
                "quote": "Checklist rule: add 1 point if vibration is present, 0 otherwise; add 1 point if corrosion is present.",
            },
            {
                "name": "has_vibration",
                "kind": "interpreted",
                "document_id": "record",
                "entity": "pump",
                "predicate": "vibration",
                "concept": "vibration",
                "value": False,
                "unit": None,
                "polarity": 1,
                "boolean_basis": "not_mentioned",
                "default_rule_id": "rule_vib",
            },
            {
                "name": "has_corrosion",
                "kind": "interpreted",
                "document_id": "record",
                "entity": "pump",
                "predicate": "corrosion",
                "concept": "corrosion",
                "value": False,
                "unit": None,
                "polarity": 1,
                "boolean_basis": "not_mentioned",
            },
        ],
        "goals": [
            {
                "name": "g1",
                "subject": "pump",
                "predicate": "checklist_score",
                "concept": "checklist score",
                "value": 0,
                "unit": None,
                "kind": "fact",
                "polarity": 1,
                "claim_span": claim,
                "conclusion": "score",
                "steps": [
                    {
                        "name": "score",
                        "formula": "choose(has_vibration, 1, 0) + choose(has_corrosion, 1, 0)",
                        "unit": None,
                        "rule_sources": ["rule_vib"],
                    }
                ],
            }
        ],
    }
    review_ok = {"issues": []}

    # Default policy: INFORM, Grade E, conditioned, enumerates both assumptions explicitly
    res_inform = verify_claim(sources, claim, model=_StubModel([proposal, review_ok]), max_retries=0)
    dec = res_inform.decision.payload
    vp = res_inform.verification.payload
    assert dec["disposition"] == "INFORM"
    assert vp["goals"][0]["reliability"]["grade"] == "E"
    assert dec["conditioned_on_assumptions"] is True
    assert len(dec["unmentioned_assumptions"]) == 2
    by_concept = {a["concept"]: a for a in dec["unmentioned_assumptions"]}
    assert by_concept["vibration"]["rule_check_scope"] == "quote_exists_in_source_only"
    assert by_concept["vibration"]["default_rule_quote"].startswith("Checklist rule:")
    assert by_concept["corrosion"]["rule_check_scope"] == "no_rule_cited"
    assert by_concept["corrosion"]["default_rule_id"] is None

    # Assumed data never reads as support, even though the arithmetic matches the claim.
    assert vp["goals"][0]["formal_comparison"] == "satisfied"
    assert dec["response_status"] == dec["assurance"]["level"] == "unconfirmed"
    assert dec["human_summary"].startswith("Pendiente de confirmar:")
    assert {i["reason"] for i in dec["assurance"]["decided_by"]} == {"not_mentioned"}

    summary = dec["human_summary"]
    assert "Resultado condicionado a suposiciones por datos no mencionados:" in summary
    assert "Gate comprueba que la cita existe en la fuente, no que autorice la suposición" in summary
    assert "sin regla que lo autorice" in summary

    grade_e_reasons = vp["goals"][0]["reliability"]["grade_e_reasons"]
    assert all(r["yes_no_basis"] == "not_mentioned" for r in grade_e_reasons)

    # Single policy toggle: escalate_on_unmentioned_assumptions=True -> ESCALATE
    res_esc = verify_claim(
        sources,
        claim,
        model=_StubModel([proposal, review_ok]),
        max_retries=0,
        escalate_on_unmentioned_assumptions=True,
    )
    dec_esc = res_esc.decision.payload
    assert dec_esc["disposition"] == "ESCALATE"
    assert dec_esc["assurance"] is None
    assert dec_esc["escalation_category"] == "unmentioned_assumptions"
    assert "UNMENTIONED_ASSUMPTIONS_REQUIRE_REVIEW" in dec_esc["reasons"]


def test_omitted_boolean_basis_stays_undetermined_without_repair():
    sources = {"record": "The device passed inspection."}
    claim = "The device passed inspection."
    proposal = {
        "facts": [
            {
                "name": "passed",
                "kind": "interpreted",
                "document_id": "record",
                "quote": "The device passed inspection.",
                "entity": "device",
                "predicate": "passed_inspection",
                "concept": "passed inspection",
                "value": True,
                "unit": None,
                "polarity": 1,
            }
        ],
        "goals": [
            {
                "name": "g1",
                "subject": "device",
                "predicate": "passed_inspection",
                "concept": "passed inspection",
                "value": True,
                "unit": None,
                "kind": "fact",
                "polarity": 1,
                "claim_span": claim,
                "conclusion": "c1",
                "steps": [{"name": "c1", "operation": "identity", "args": ["passed"]}],
            }
        ],
    }
    res = verify_claim(sources, claim, model=_StubModel([proposal, {"issues": []}]), max_retries=0)
    assert res.decision.payload["disposition"] == "INFORM"
    assert res.decision.payload["conditioned_on_assumptions"] is False
    reasons = res.verification.payload["goals"][0]["reliability"]["grade_e_reasons"]
    assert reasons[0]["yes_no_basis"] == "undetermined"


def test_prompt_version_bumped_and_schema_supports_not_mentioned():
    assert DERIVATION_PLANNER_PROMPT_VERSION == "gate-layers-planner-57"
    schema = build_named_schema(["doc_1"], ["kg"])
    variants = schema["properties"]["facts"]["items"]["anyOf"]
    assert len(variants) == 3
    nm = variants[2]
    assert nm["properties"]["boolean_basis"]["enum"] == ["not_mentioned"]
    assert "quote" not in nm["properties"]


def test_empty_strings_treated_as_null_and_stray_note_ignored():
    from claimlayer.v4.intermediate import compile_facts

    docs = _doc("note", "The object weighs 70 kg. Inspection found no leaks.")

    # Literal with empty basis_note="" and default_rule_id="" must not fail
    rec_lit = bind_premise(
        {
            "claim_id": "p1",
            "kind": "literal",
            "document_id": "note",
            "quote": "The object weighs 70 kg.",
            "entity": "object",
            "predicate": "weight",
            "concept": "weight",
            "value": 70,
            "unit": "kg",
            "boolean_basis": "",
            "basis_note": "",
            "default_rule_id": "",
        },
        docs,
        PHYSICAL_UNITS,
    )
    assert rec_lit["grade"] == "A"
    assert "boolean_basis" not in rec_lit

    # stated with empty default_rule_id="" must not fail
    rec_stated = bind_premise(
        {
            "claim_id": "p2",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "Inspection found no leaks.",
            "entity": "object",
            "predicate": "leaks",
            "concept": "leaks",
            "value": False,
            "unit": None,
            "boolean_basis": "stated",
            "basis_note": "   ",
            "default_rule_id": "",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_stated["boolean_basis"] == "stated"
    assert "default_rule_id" not in rec_stated

    # Stray basis_note without boolean_basis is ignored -> stays undetermined
    rec_stray = bind_premise(
        {
            "claim_id": "p3",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "Inspection found no leaks.",
            "entity": "object",
            "predicate": "leaks",
            "concept": "leaks",
            "value": False,
            "unit": None,
            "basis_note": "Extra note without basis",
        },
        docs,
        STANDARD_UNITS,
    )
    assert "boolean_basis" not in rec_stray
    assert "basis_note" not in rec_stray

    # compile_facts also normalizes empty strings to None
    compiled, _ = compile_facts(
        [
            {
                "name": "w",
                "kind": "literal",
                "document_id": "note",
                "quote": "The object weighs 70 kg.",
                "value": 70,
                "unit": "kg",
                "boolean_basis": "",
                "basis_note": "",
                "default_rule_id": "",
            }
        ],
        [{"document": {"document_id": "note"}, "revision": "r1"}],
    )
    assert compiled[0]["boolean_basis"] is None
    assert compiled[0]["basis_note"] is None
    assert compiled[0]["default_rule_id"] is None


def test_review_payload_carries_boolean_basis_fields():
    from claimlayer.v4.obligations import REVIEW_MODE, REVIEW_PROMPT, review_payload

    assert REVIEW_MODE == "source_rule_review_v28"
    assert "boolean_basis='stated'" in REVIEW_PROMPT
    assert "boolean_basis='inferred'" in REVIEW_PROMPT
    assert "boolean_basis='not_mentioned'" in REVIEW_PROMPT
    assert "default_rule_id" in REVIEW_PROMPT

    payload = review_payload(
        context={"sources": [{"document": {"document_id": "doc_1", "text": "Record text."}}]},
        task={"goals": [{"goal_id": "g1", "subject": "s", "predicate": "p", "concept": "c", "kind": "fact"}]},
        premises={
            "proposed": [],
            "admitted": [
                {
                    "claim_id": "p1",
                    "kind": "interpreted",
                    "entity": "s",
                    "predicate": "c1",
                    "concept": "c1",
                    "value": True,
                    "unit": None,
                    "polarity": 1,
                    "conditions": [],
                    "scope": {},
                    "evidence": {"document_id": "doc_1", "quote": "Record text."},
                    "grade": "E",
                    "unit_provenance": "none",
                    "boolean_basis": "inferred",
                    "basis_note": "Derived from record text.",
                },
                {
                    "claim_id": "p2",
                    "kind": "interpreted",
                    "entity": "s",
                    "predicate": "c2",
                    "concept": "c2",
                    "value": False,
                    "unit": None,
                    "polarity": 1,
                    "conditions": [],
                    "scope": {},
                    "evidence": {"document_id": "doc_1", "quote": ""},
                    "grade": "E",
                    "unit_provenance": "none",
                    "boolean_basis": "not_mentioned",
                    "default_rule_id": "p3",
                },
            ],
        },
        plan={"goals": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [], "missing_premises": []}]},
    )
    by_id = {f["claim_id"]: f for f in payload["facts"]}
    assert by_id["p1"]["boolean_basis"] == "inferred"
    assert by_id["p1"]["basis_note"] == "Derived from record text."
    assert by_id["p2"]["boolean_basis"] == "not_mentioned"
    assert by_id["p2"]["default_rule_id"] == "p3"


def test_not_mentioned_confidence_interval_not_better_than_stated():
    sources = {
        "record": "Inspection report: pump pressure is stable. Vibration absent.",
        "policy_doc": "Checklist rule: add 1 if vibration is present, 0 otherwise.",
    }
    claim = "The checklist score is 0."

    def _run(basis: str, quote: str | None):
        fact = {
            "name": "has_vibration",
            "kind": "interpreted",
            "document_id": "record",
            "entity": "pump",
            "predicate": "vibration",
            "concept": "vibration",
            "value": False,
            "unit": None,
            "polarity": 1,
            "boolean_basis": basis,
        }
        if quote is not None:
            fact["quote"] = quote
        prop = {
            "facts": [
                {
                    "name": "rule_vib",
                    "kind": "quote",
                    "document_id": "policy_doc",
                    "quote": "Checklist rule: add 1 if vibration is present, 0 otherwise.",
                },
                fact,
            ],
            "goals": [
                {
                    "name": "g1",
                    "subject": "pump",
                    "predicate": "checklist_score",
                    "concept": "checklist score",
                    "value": 0,
                    "unit": None,
                    "kind": "fact",
                    "polarity": 1,
                    "claim_span": claim,
                    "conclusion": "score",
                    "steps": [
                        {
                            "name": "score",
                            "formula": "choose(has_vibration, 1, 0)",
                            "unit": None,
                            "rule_sources": ["rule_vib"],
                        }
                    ],
                }
            ],
        }
        return verify_claim(sources, claim, model=_StubModel([prop, {"issues": []}]), max_retries=0)

    res_stated = _run("stated", "Vibration absent.")
    res_nm = _run("not_mentioned", None)

    assert res_stated.decision.payload["disposition"] == "INFORM"
    assert res_nm.decision.payload["disposition"] == "INFORM"
    ci_stated = res_stated.verification.payload["goals"][0]["confidence_interval"]
    ci_nm = res_nm.verification.payload["goals"][0]["confidence_interval"]
    assert ci_nm["lower"] <= ci_stated["lower"]
    assert ci_nm["width"] >= ci_stated["width"]


def _assert_missing_datum_is_open(result):
    from claimlayer.v4.assurance import confirmable, with_confirmation

    d = result.decision.payload
    missing = [i for i in d["assurance"]["items"] if i["reason"] == "input_missing"]
    assert len(missing) == 1 and not confirmable(missing[0])
    everything = range(len(d["assurance"]["items"]))
    assert with_confirmation(d["assurance"], list(everything))["level"] == "open"
    assert d["response_status"] == "open" and not d["authorized"]
    assert d["claim_assessment"] == d["answer_resolution"]["status"] == "review_required"
    assert d["gate_conclusion"] is None


def test_unmet_inputs_partition_by_exact_semantic_id_and_escalate_cases():
    from claimlayer.v4.reasoning_state import partition_assumed_inputs

    sources = {
        "shipment_note": "Shipment 404 arrived intact at 14:00.",
        "fee_rubric": "Inspection score: add 1 if arrived intact, and add 1 if customs seal tampering occurred.",
    }
    claim = "The inspection score for Shipment 404 is 1."
    objective = {"question": "What is the inspection score for Shipment 404?", "value_type": "number"}

    proposal = {
        "facts": [
            {
                "name": "rubric",
                "kind": "quote",
                "document_id": "fee_rubric",
                "quote": "Inspection score: add 1 if arrived intact, and add 1 if customs seal tampering occurred.",
            },
            {
                "name": "arrived",
                "kind": "interpreted",
                "document_id": "shipment_note",
                "quote": "Shipment 404 arrived intact at 14:00.",
                "entity": "Shipment 404",
                "event": "arrival",
                "predicate": "arrived_intact",
                "concept": "arrived intact",
                "value": True,
                "unit": None,
                "polarity": 1,
                "boolean_basis": "stated",
            },
            {
                "name": "tampering",
                "kind": "interpreted",
                "document_id": "shipment_note",
                "entity": "Shipment 404",
                "event": "arrival",
                "predicate": "customs_seal_tampering",
                "concept": "customs seal tampering",
                "value": False,
                "unit": None,
                "polarity": 1,
                "boolean_basis": "not_mentioned",
            },
        ],
        "goals": [
            {
                "name": "g1",
                "subject": "Shipment 404",
                "predicate": "inspection_score",
                "concept": "inspection score",
                "value": 1,
                "unit": None,
                "kind": "fact",
                "polarity": 1,
                "claim_span": claim,
                "conclusion": "score",
                "steps": [
                    {
                        "name": "score",
                        "formula": "choose(arrived, 1, 0) + choose(tampering, 1, 0)",
                        "unit": None,
                        "rule_sources": ["rubric"],
                    }
                ],
            }
        ],
    }

    def _review_with_unmet(entity: str, concept: str, event: str):
        return {
            "issues": [],
            "account": [dict(id=i, status="settled", document_id="", quote="", reason="") for i in ("p1", "p3", "g1", "g1:parts")],
            "unused": [],
            "selectors": [],
            "answer_goals": ["g1"],
            "links": [],
            "unmet_inputs": [
                {
                    "entity": entity,
                    "concept": concept,
                    "event": event,
                    "document_id": "fee_rubric",
                    "quote": "Inspection score: add 1 if arrived intact, and add 1 if customs seal tampering occurred.",
                    "description": "Not stated in sources.",
                }
            ],
        }

    # 1. Exact semantic_id match on used not_mentioned premise -> INFORM + assumed_inputs + raw review preserved
    res_ok = verify_claim(
        sources,
        claim,
        objective=objective,
        response_kind="answer",
        model=_StubModel([proposal, _review_with_unmet("Shipment 404", "customs seal tampering", "arrival")]),
        max_retries=0,
    )
    vp_ok = res_ok.verification.payload
    dp_ok = res_ok.decision.payload
    assert dp_ok["disposition"] == "INFORM"
    assert vp_ok["goals"][0]["reliability"]["grade"] == "E"
    assert vp_ok["unmet_inputs"] == []
    assert len(vp_ok["assumed_inputs"]) == 1
    assert vp_ok["assumed_inputs"][0]["claim_id"] in {"p1", "p2", "p3"}
    assert len(res_ok.trace["attempts"][0]["review"]["raw_proposal"]["unmet_inputs"]) == 1
    assert "Resultado condicionado a suposiciones por datos no mencionados:" in dp_ok["human_summary"]
    assert "sin regla que lo autorice" in dp_ok["human_summary"]

    # 2. Policy escalate_on_unmentioned_assumptions=True -> ESCALATE and still shows assumptions in human_summary
    res_pol = verify_claim(
        sources,
        claim,
        objective=objective,
        response_kind="answer",
        model=_StubModel([proposal, _review_with_unmet("Shipment 404", "customs seal tampering", "arrival")]),
        max_retries=0,
        escalate_on_unmentioned_assumptions=True,
    )
    dp_pol = res_pol.decision.payload
    assert dp_pol["disposition"] == "ESCALATE"
    assert dp_pol["escalation_category"] == "unmentioned_assumptions"
    assert "Resultado condicionado a suposiciones por datos no mencionados:" in dp_pol["human_summary"]

    # 3. Missing datum without a premise -> the calculation is shown, never as settled, and nobody can confirm it away
    res_no_prem = verify_claim(
        sources,
        claim,
        objective=objective,
        response_kind="answer",
        model=_StubModel([proposal, _review_with_unmet("Shipment 404", "package weight", "arrival")]),
        max_retries=0,
    )
    _assert_missing_datum_is_open(res_no_prem)
    assert "Resultado condicionado a suposiciones por datos no mencionados:" in res_no_prem.decision.payload["human_summary"]

    # 4. Different subject (entity) -> also missing
    res_diff_subj = verify_claim(
        sources,
        claim,
        objective=objective,
        response_kind="answer",
        model=_StubModel([proposal, _review_with_unmet("Shipment 999", "customs seal tampering", "arrival")]),
        max_retries=0,
    )
    _assert_missing_datum_is_open(res_diff_subj)

    # 5. Different event -> also missing
    res_diff_event = verify_claim(
        sources,
        claim,
        objective=objective,
        response_kind="answer",
        model=_StubModel([proposal, _review_with_unmet("Shipment 404", "customs seal tampering", "departure")]),
        max_retries=0,
    )
    _assert_missing_datum_is_open(res_diff_event)

    # 6. Premise NOT used in proof -> stays in unmet_inputs
    rem, ass = partition_assumed_inputs(
        [{"semantic_id": "abc123", "concept": "unused"}],
        {
            "goals": [{"proof": {"operand_leaves": ["p1"], "applicability_leaves": []}}],
            "evidence_checks": [
                {"claim_id": "p2", "boolean_basis": "not_mentioned", "semantic_id": "abc123"},
            ],
        },
    )
    assert len(rem) == 1 and ass == []


def test_non_boolean_premise_ignores_boolean_basis_and_constant_step_allows_null_selector_source():
    from claimlayer.v4.intermediate import bind_quantities

    docs = _doc("note", "Mobility is normal out of bed. Weight is 70 kg.")
    rec_cat = bind_premise(
        {
            "claim_id": "p1",
            "kind": "interpreted",
            "document_id": "note",
            "quote": "Mobility is normal out of bed.",
            "entity": "subject",
            "predicate": "mobility_status",
            "concept": "mobility_status",
            "value": "normal_out_of_bed",
            "unit": None,
            "boolean_basis": "inferred",
            "basis_note": "Normal mobility out of bed.",
        },
        docs,
        STANDARD_UNITS,
    )
    assert rec_cat["grade"] == "E"
    assert "boolean_basis" not in rec_cat
    assert "basis_note" not in rec_cat

    # bind_quantities must accept selector_source=None on a cited constant formula step (strict schema field)
    steps = {
        "pts": {
            "name": "pts",
            "formula": "qty(3, 'points')",
            "unit": "points",
            "rule_sources": ["r1"],
            "applicability": [{"fact": "sel", "operator": "eq", "value": "moderate", "unit": None}],
            "assumptions": [],
            "output": None,
            "selector_source": None,
        },
        "total": {
            "name": "total",
            "formula": "pts + base_pts",
            "unit": "points",
            "rule_sources": ["r1"],
            "applicability": [],
            "assumptions": [],
            "output": None,
            "selector_source": None,
        },
    }
    bound, used = bind_quantities(steps)
    assert "pts" not in bound and "total" in bound
    assert used == {"pts": ["total"]}


@pytest.mark.parametrize("basis,note,level", [
    ("stated", None, "cited"),
    ("inferred", "The valve sits inside the pressure hull.", "inferred"),
    (None, None, "inferred"),
])
def test_a_result_never_claims_more_than_its_weakest_reading(basis, note, level):
    docs = {"log": "The crew serviced the inner valve.", "rule": "Risk index: hull work adds 1 point."}
    empty = dict(anchor_reference=None, basis_note=None, boolean_basis=None, concept=None, conditions=[],
                 default_rule_id=None, direction=None, entity=None, event=None, measurement_group=None,
                 scope={}, shared_unit_span=None, unit=None, value=None)
    plan = dict(
        ambiguities=[], assumptions=[], reinterpretation=False,
        facts=[dict(empty, name="hull_work", kind="interpreted", document_id="log", entity="ship", predicate="hull_work",
                    concept="hull work", quote=docs["log"], value=True, boolean_basis=basis, basis_note=note),
               dict(empty, name="rule", kind="quote", document_id="rule", predicate="rule", quote=docs["rule"])],
        goals=[dict(subject="ship", predicate="risk_index", concept="risk index", kind="fact", polarity=1, value=1,
                    unit="points", conditions=[], conversion_rule=None, direct=None, event=None, missing=[],
                    requested_unit=None, revision="source", scope={}, witness=None,
                    original_quote="The risk index is 1 point.",
                    steps=[dict(name="total", unit="points", rule_sources=["rule"], applicability=[], assumptions=[],
                                output=None, selector_source=None,
                                formula="choose(hull_work, qty(1, 'points'), qty(0, 'points'))")])])
    review = {"issues": []}
    decision = verify_claim(docs, "The risk index is 1 point.", model=_StubModel([plan, review]),
                            max_retries=0, structured_output=True).to_dict()["decision"]["payload"]
    assert decision["disposition"] == "INFORM"
    assurance = decision["assurance"]
    assert decision["response_status"] == assurance["level"] == level
    assert assurance["not_examined"] == ["completeness"]
    assert "No examinado" in decision["human_summary"]
    reading, = [i for i in assurance["items"] if i["link"] == "reading"]
    assert (reading["quote"], reading.get("note"), reading["reason"]) == (docs["log"], note, basis or "undeclared")
    assert (reading in assurance["decided_by"]) is True
