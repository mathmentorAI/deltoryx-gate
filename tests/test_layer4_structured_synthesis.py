"""Engineering checks for strict JSON Schema synthesis, prompt pruning, decomposed mode and tiered repair."""
from __future__ import annotations
import json

from claimlayer.v4.context import build_context
from claimlayer.v4.domain_profile import DomainProfile
from claimlayer.v4.operations import DEFAULT_OPERATION_CATALOG
from claimlayer.v4.orchestration import ClaimVerifier
from claimlayer.v4.plan_synthesis import (
    ClaimDerivationPlanner,
    DERIVATION_PLANNER_CORE_PROMPT,
    DERIVATION_PLANNER_DIFF_PROMPT,
    DERIVATION_PLANNER_PROMPT,
    FAST_PLANNER_MODEL,
    build_derivation_plan_schema,
    build_planner_prompt,
    build_planner_response_format,
    compact_catalog_for_planner,
)


def _prop_kinds(variants: list[dict]) -> set[str]:
    kinds: set[str] = set()
    for v in variants:
        k_enum = v["properties"]["kind"].get("enum", [])
        kinds.update(k_enum)
    return kinds


def test_derivation_plan_schema_enforces_enums_references_and_modality():
    text_schema = build_derivation_plan_schema(
        document_ids=["doc_1", "doc_2"],
        units=["day", "EUR"],
        has_diff=False,
        allow_reinterpretation=False,
    )
    assert text_schema["required"] == ["task", "premises", "proposed_operations", "plans", "assumptions"]
    assert "reinterpretation" not in text_schema["properties"]

    goal_props = text_schema["properties"]["task"]["properties"]["goals"]["items"]["properties"]
    assert goal_props["unit"]["enum"] == [None, "day", "EUR"]
    assert goal_props["polarity"]["enum"] == [1, -1]

    variants = text_schema["properties"]["premises"]["items"]["anyOf"]
    assert len(variants) == 3
    assert _prop_kinds(variants) == {"literal", "interpreted", "quote"}
    for v in variants:
        assert v["properties"]["document_id"]["enum"] == ["doc_1", "doc_2"]
        assert (
            ("line_start" in v["required"] and "line_end" in v["required"] and "quote" not in v["properties"])
            or ("quote" in v["required"] and "line_start" not in v["properties"])
            or (v["properties"]["boolean_basis"].get("enum") == ["not_mentioned"] and "quote" not in v["properties"])
        )

    diff_schema = build_derivation_plan_schema(
        document_ids=["file_01"],
        units=["count"],
        has_diff=True,
        allow_reinterpretation=True,
    )
    assert "reinterpretation" in diff_schema["required"]
    diff_variants = diff_schema["properties"]["premises"]["items"]["anyOf"]
    assert len(diff_variants) == 4
    assert "diff_presence" in _prop_kinds(diff_variants)
    diff_v = [v for v in diff_variants if "diff_presence" in v["properties"]["kind"]["enum"]][0]
    assert set(["file", "side", "line_start", "line_end"]) <= set(diff_v["required"])

    rf = build_planner_response_format(document_ids=["doc_1"], units=["day"], has_diff=False)
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["strict"] is True


def test_prompt_pruning_omits_diff_and_example_for_plain_single_line():
    plain_prompt = build_planner_prompt(has_diff=False, has_multiline=False, has_count_definitions=False, structured_output=True)
    diff_prompt = build_planner_prompt(has_diff=True, has_multiline=True, has_count_definitions=False, structured_output=True)
    assert plain_prompt.startswith(DERIVATION_PLANNER_CORE_PROMPT)
    assert "facts and goals" in plain_prompt
    assert FAST_PLANNER_MODEL == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert "Gate supplies IDs" in DERIVATION_PLANNER_CORE_PROMPT
    assert "Quenlo" not in plain_prompt
    assert "Required JSON structure:" not in plain_prompt
    assert len(plain_prompt) < len(DERIVATION_PLANNER_PROMPT)
    assert DERIVATION_PLANNER_DIFF_PROMPT in diff_prompt
    assert "Quenlo" in diff_prompt


def test_compact_catalog_reduces_size_and_filters_irrelevant_ops():
    full_len = len(json.dumps(DEFAULT_OPERATION_CATALOG.describe_for_planner()))
    compact_plain = compact_catalog_for_planner(
        DEFAULT_OPERATION_CATALOG, include_count_lines=False, include_rule_application=False
    )
    compact_full = compact_catalog_for_planner(
        DEFAULT_OPERATION_CATALOG, include_count_lines=True, include_rule_application=True
    )
    plain_names = {entry["name"] for entry in compact_plain}
    full_names = {entry["name"] for entry in compact_full}
    assert "count_lines" not in plain_names and "rule_application" not in plain_names
    assert "count_lines" in full_names and "rule_application" in full_names
    assert "sub" in plain_names and "weekday_shift" in plain_names
    assert len(json.dumps(compact_plain)) < full_len * 0.55


def test_planner_passes_json_schema_in_single_mode_and_stays_compatible_with_two_arg_models():
    seen_calls = []

    class SchemaAwareModel:
        identity = {"provider": "test", "model": FAST_PLANNER_MODEL}

        def complete(self, system, payload, *, response_format=None):
            seen_calls.append({"system": system, "payload": payload, "response_format": response_format})
            return {
                "output": {
                    "task": {"goals": [{"goal_id": "g1", "original_quote": "Hoy es viernes", "kind": "fact",
                                        "subject": "s", "predicate": "p", "value": "viernes", "unit": None,
                                        "polarity": 1, "revision": "source", "scope": {}, "conditions": []}],
                             "ambiguities": []},
                    "premises": [{"claim_id": "p1", "kind": "literal", "document_id": "doc_1", "revision": None,
                                  "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                                  "predicate": "day", "value": "viernes", "unit": None, "direction": None,
                                  "anchor_reference": None, "scope": {}, "conditions": []}],
                    "proposed_operations": [],
                    "plans": [{"goal_id": "g1", "conclusion_id": None, "steps": [], "missing_premises": []}],
                    "assumptions": [],
                },
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }

    class LegacyTwoArgModel:
        identity = {"provider": "legacy", "model": "legacy-model"}

        def complete(self, system, payload):
            return SchemaAwareModel().complete(system, payload, response_format="IGNORED")

    ctx = build_context({"doc_1": "Hoy es viernes."}, "Hoy es viernes")
    profile = DomainProfile(profile_id="es")

    res = ClaimDerivationPlanner(model=SchemaAwareModel()).plan(
        context=ctx, catalog=DEFAULT_OPERATION_CATALOG, domain_profile=profile
    )
    assert res.ok
    assert seen_calls[0]["response_format"]["type"] == "json_schema"
    assert "Quenlo" not in seen_calls[0]["system"]
    op_names = {op["name"] for op in seen_calls[0]["payload"]["operations_catalog"]}
    assert "count_lines" not in op_names

    res_legacy = ClaimDerivationPlanner(model=LegacyTwoArgModel()).plan(
        context=ctx, catalog=DEFAULT_OPERATION_CATALOG, domain_profile=profile
    )
    assert res_legacy.ok


def test_decomposed_mode_runs_two_stages_with_layer3_grounding_and_merges_usage():
    stage_payloads = []

    class TwoStageModel:
        identity = {"provider": "test", "model": FAST_PLANNER_MODEL}

        def __init__(self):
            self.turn = 0

        def complete(self, system, payload, *, response_format=None):
            if response_format and response_format.get("json_schema", {}).get("name") == "proof_review":
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            self.turn += 1
            stage_payloads.append((self.turn, system, payload, response_format))
            if self.turn == 1:
                return {
                    "output": {
                        "facts": [
                            {"name": "ingresos", "kind": "literal", "document_id": "doc_1", "revision": None,
                             "line_start": 1, "line_end": 1, "entity": "ingresos", "event": "fueron",
                             "concept": "amount", "predicate": "amount", "value": 1000, "unit": "EUR",
                             "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
                            {"name": "costes", "kind": "literal", "document_id": "doc_2", "revision": None,
                             "line_start": 1, "line_end": 1, "entity": "costes", "event": "fueron",
                             "concept": "amount", "predicate": "amount", "value": 650, "unit": "EUR",
                             "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
                        ],
                        "goals": [{
                            "original_quote": "La diferencia es 350 EUR",
                            "kind": "fact", "subject": "diferencia", "predicate": "net_margin", "concept": "net_margin",
                            "value": 350, "unit": "EUR", "polarity": 1, "revision": "source",
                            "scope": {}, "conditions": [], "event": None, "requested_unit": "EUR",
                        }],
                        "ambiguities": [],
                        "assumptions": [],
                        "reinterpretation": False,
                    },
                    "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
                }
            return {
                "output": {
                    "paths": [{
                        "steps": [{
                            "name": "diff", "operation": "sub", "args": ["ingresos", "costes"],
                            "parameters": {},
                            "output": {"subject": "diferencia", "predicate": "net_margin",
                                       "revision": "source", "scope": {}, "conditions": []},
                            "assumptions": [],
                        }],
                        "missing": [],
                        "direct": None,
                        "witness": None,
                        "conversion_rule": None,
                    }],
                },
                "usage": {"prompt_tokens": 250, "completion_tokens": 70, "total_tokens": 320},
            }

    planner = ClaimDerivationPlanner(model=TwoStageModel(), synthesis_mode="decomposed")
    result = ClaimVerifier(planner=planner, unit_profile="es").verify(
        {"doc_1": "Los ingresos fueron 1000 EUR.", "doc_2": "Los costes fueron 650 EUR."},
        "La diferencia es 350 EUR",
    )
    assert len(stage_payloads) == 2
    assert stage_payloads[0][3]["json_schema"]["name"] == "gate_extraction"
    assert "operations_catalog" not in stage_payloads[0][2]
    assert stage_payloads[1][3]["json_schema"]["name"] == "gate_paths"
    assert [p["name"] for p in stage_payloads[1][2]["admitted_premises"]] == ["ingresos", "costes"]
    assert stage_payloads[1][2]["rejected_premises"] == []
    assert result.verification.payload["derivation_status"] == "valid"
    assert result.verification.payload["goals"][0]["formal_comparison"] == "satisfied"
    assert result.trace["usage"] == {"prompt_tokens": 450, "completion_tokens": 150, "total_tokens": 600}


def test_tiered_repair_escalates_to_repair_planner_only_on_retry():
    calls = []

    class FastModel:
        identity = {"provider": "test", "model": "fast-30b"}

        def complete(self, system, payload, *, response_format=None):
            if response_format and response_format.get("json_schema", {}).get("name") == "proof_review":
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            calls.append("fast")
            # Invalid step: references non-existent fact triggers INVALID_INTERMEDIATE_PROOF -> retry
            return {
                "output": {
                    "facts": [{"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                               "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                               "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                               "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                    "goals": [{
                        "original_quote": "Hoy es viernes", "kind": "fact",
                        "subject": "hoy", "predicate": "weekday", "concept": "weekday",
                        "value": "viernes", "unit": None, "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [],
                        "direct": None,
                        "steps": [{
                            "name": "s1", "operation": "identity", "args": ["missing_p"],
                            "parameters": {}, "output": {"subject": "Hoy", "predicate": "weekday", "revision": "source", "scope": {}, "conditions": []},
                            "assumptions": [],
                        }],
                        "missing": [],
                    }],
                    "ambiguities": [],
                    "assumptions": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    class RepairModel:
        identity = {"provider": "test", "model": "repair-120b"}

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            calls.append("repair")
            return {
                "output": {
                    "reinterpretation": False,
                    "facts": [{"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                               "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                               "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                               "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                    "goals": [{
                        "original_quote": "Hoy es viernes", "kind": "fact",
                        "subject": "hoy", "predicate": "weekday", "concept": "weekday",
                        "value": "viernes", "unit": None, "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [],
                        "direct": None,
                        "steps": [],
                        "missing": ["Escalated completion"],
                    }],
                    "ambiguities": [],
                    "assumptions": [],
                },
                "usage": {"prompt_tokens": 15, "completion_tokens": 15, "total_tokens": 30},
            }

    result = ClaimVerifier(model=FastModel(), repair_model=RepairModel(), max_retries=1, unit_profile="es").verify(
        {"doc_1": "Hoy es viernes."}, "Hoy es viernes"
    )
    assert calls == ["fast", "repair"]
    assert result.trace["attempts"][0]["producer"]["model"] == "fast-30b"
    assert result.trace["attempts"][1]["producer"]["model"] == "repair-120b"
    assert result.verification.payload["derivation_status"] == "incomplete"


def test_build_derivation_planner_model_reasoning_effort():
    import pytest
    from claimlayer.v4.plan_synthesis import build_derivation_planner_model

    m = build_derivation_planner_model("test-key", enable_thinking=True, reasoning_effort="low")
    assert m.extra_body["reasoning_effort"] == "low"
    assert m.extra_body["chat_template_kwargs"]["enable_thinking"] is True
    with pytest.raises(ValueError, match="reasoning_effort"):
        build_derivation_planner_model("test-key", reasoning_effort="extreme")


def test_escalation_fresh_task_reinterpretation_and_mode_override():
    import pytest

    seen_payloads = []

    class BadTaskFastModel:
        identity = {"provider": "test", "model": "fast-model"}

        def complete(self, system, payload, *, response_format=None):
            seen_payloads.append(("fast", payload, response_format))
            return {
                "output": {
                    "facts": [{"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                               "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                               "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                               "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                    "goals": [{
                        "original_quote": "Hoy es viernes", "kind": "fact",
                        "subject": "bad_subject", "predicate": "text_span", "concept": "weekday",
                        "value": "wrong", "unit": None, "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [],
                        "direct": None,
                        "steps": [{
                            "name": "s1", "operation": "weekday_shift", "args": ["f_hoy"],
                            "parameters": {}, "output": {"subject": "bad_subject", "predicate": "text_span", "revision": "source", "scope": {}, "conditions": []},
                            "assumptions": [],
                        }],
                        "missing": [],
                    }],
                    "ambiguities": [],
                    "assumptions": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    class RepairDecomposedModel:
        identity = {"provider": "test", "model": "superior-model"}

        def __init__(self):
            self.stage = 0

        def complete(self, system, payload, *, response_format=None):
            if response_format and response_format.get("json_schema", {}).get("name") == "proof_review":
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            self.stage += 1
            seen_payloads.append((f"repair_s{self.stage}", payload, response_format))
            if self.stage == 1:
                assert "frozen_goals" not in payload
                assert "repair_feedback" in payload
                return {
                    "output": {
                        "facts": [{"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                                   "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                                   "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                                   "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                        "goals": [{
                            "original_quote": "Hoy es viernes", "kind": "fact",
                            "subject": "Hoy", "predicate": "weekday", "concept": "weekday", "event": "es",
                            "value": "viernes", "unit": None, "polarity": 1, "revision": "source",
                            "scope": {}, "conditions": [], "requested_unit": None,
                        }],
                        "ambiguities": [],
                        "assumptions": [],
                        "reinterpretation": False,
                    },
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                }
            return {
                "output": {
                    "paths": [{"steps": [], "missing": [], "direct": "f_hoy", "witness": None, "conversion_rule": None}],
                },
                "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
            }

    res = ClaimVerifier(
        model=BadTaskFastModel(),
        repair_model=RepairDecomposedModel(),
        repair_synthesis_mode="decomposed",
        allow_fresh_task_on_escalation=True,
        max_retries=1,
        unit_profile="es",
    ).verify({"doc_1": "Hoy es viernes."}, "Hoy es viernes")
    assert res.verification.payload["derivation_status"] == "valid"
    assert res.verification.payload["goals"][0]["formal_comparison"] == "satisfied"
    assert res.trace["attempts"][0]["producer"]["synthesis_mode"] == "single"
    assert res.trace["attempts"][1]["producer"]["synthesis_mode"] == "decomposed"
    assert res.trace["attempts"][1].get("escalation_reinterpretation") is True
    assert res.trace["attempts"][1]["invalidated_artifacts"]
    assert res.decision.payload["escalation_category"] is None
    with pytest.raises(ValueError, match="allow_fresh_task_on_escalation"):
        ClaimVerifier(model=BadTaskFastModel(), allow_fresh_task_on_escalation="yes")  # type: ignore[arg-type]


def test_incomplete_with_rejected_premises_escalates_while_clean_incomplete_stops():
    calls = []

    class RejectedPremiseIncompleteModel:
        identity = {"provider": "test", "model": "fast-model"}

        def complete(self, system, payload, *, response_format=None):
            calls.append("fast")
            return {
                "output": {
                    "facts": [{"name": "cita_bad", "kind": "literal", "document_id": "doc_1", "revision": None,
                               "line_start": 1, "line_end": 1, "entity": "cita", "event": "quedé",
                               "concept": "weekday", "predicate": "weekday", "value": "miércoles", "unit": None,
                               "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                    "goals": [{
                        "original_quote": "La cita fue el miércoles.", "kind": "fact",
                        "subject": "la cita", "predicate": "weekday", "concept": "weekday",
                        "value": "miércoles", "unit": None, "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [],
                        "direct": None, "steps": [], "missing": ["cita_bad"],
                    }],
                    "ambiguities": [],
                    "assumptions": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    class RescueRepairModel:
        identity = {"provider": "test", "model": "repair-model"}

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            calls.append("repair")
            fb = payload.get("repair_feedback")
            fb_issues = fb.get("issues", []) if isinstance(fb, dict) else (fb or [])
            assert any(i.get("code") == "VALUE_NOT_IN_EVIDENCE" for i in fb_issues)
            return {
                "output": {
                    "reinterpretation": False,
                    "facts": [
                        {"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                         "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es viernes",
                         "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                         "direction": None, "anchor_reference": None, "scope": {}, "conditions": []},
                        {"name": "f_offset", "kind": "literal", "document_id": "doc_1", "revision": None,
                         "line_start": 1, "line_end": 1, "entity": "cita", "event": "quedé con ella dos días antes",
                         "concept": "offset_days", "predicate": "offset_days", "value": -2, "unit": "calendar_days",
                         "direction": "before", "anchor_reference": "hoy", "scope": {}, "conditions": []},
                    ],
                    "goals": [{
                        "original_quote": "La cita fue el miércoles.", "kind": "fact",
                        "subject": "la cita", "predicate": "weekday", "concept": "weekday",
                        "value": "miércoles", "unit": None, "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [],
                        "direct": None,
                        "steps": [{
                            "name": "s1", "operation": "weekday_shift", "args": ["f_hoy", "f_offset"],
                            "parameters": {}, "output": {"subject": "la cita", "predicate": "weekday", "revision": "source", "scope": {}, "conditions": []},
                            "assumptions": [],
                        }],
                        "missing": [],
                    }],
                    "ambiguities": [],
                    "assumptions": [],
                },
                "usage": {"prompt_tokens": 12, "completion_tokens": 12, "total_tokens": 24},
            }

    res_rescued = ClaimVerifier(
        model=RejectedPremiseIncompleteModel(),
        repair_model=RescueRepairModel(),
        allow_fresh_task_on_escalation=True,
        max_retries=1,
        unit_profile="es",
    ).verify({"doc_1": "Hoy es viernes y quedé con ella dos días antes."}, "La cita fue el miércoles.")
    assert calls == ["fast", "repair"]
    assert res_rescued.trace["attempts"][0]["status"] == "rejected"
    assert res_rescued.verification.payload["derivation_status"] == "valid"
    assert res_rescued.verification.payload["goals"][0]["conclusion"]["value"] == "miércoles"

    calls.clear()

    class CleanIncompleteModel:
        identity = {"provider": "test", "model": "fast-model"}

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            calls.append("clean")
            return {
                "output": {
                    "facts": [{"name": "f_obj", "kind": "literal", "document_id": "doc_1", "revision": None,
                               "line_start": 1, "line_end": 1, "entity": "objetos", "event": "pintados",
                               "concept": "color", "predicate": "color", "value": "verde", "unit": None,
                               "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                    "goals": [{
                        "original_quote": "La lámpara es verde", "kind": "fact",
                        "subject": "lámpara", "predicate": "color", "concept": "color",
                        "value": "verde", "unit": None, "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [],
                        "direct": None, "steps": [], "missing": ["No se menciona ninguna lámpara"],
                    }],
                    "ambiguities": [],
                    "assumptions": [],
                    "reinterpretation": False,
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    res_clean = ClaimVerifier(
        model=CleanIncompleteModel(),
        repair_model=RescueRepairModel(),
        allow_fresh_task_on_escalation=True,
        max_retries=1,
        unit_profile="es",
    ).verify({"doc_1": "Todos los objetos estaban pintados de verde."}, "La lámpara es verde")
    assert calls == ["clean"]
    assert res_clean.trace["calls"] == 2
    assert res_clean.decision.payload["escalation_category"] == "insufficient_evidence"


def test_adapter_preserves_causal_json_schema_key_order_on_wire(monkeypatch):
    from claimlayer.semantic import adapters as adapters_mod

    sent_bodies: list[str] = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _limit=None):
            return json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "model": "test-model",
            }).encode()

    def fake_urlopen(req, timeout=None):
        sent_bodies.append(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(adapters_mod, "urlopen", fake_urlopen)
    model = adapters_mod.OpenAICompatibleModel(
        base_url="https://example.test/v1", model="test-model", api_key="secret"
    )
    rf = build_planner_response_format(document_ids=["doc_1"], units=["USD"], has_diff=False)
    model.complete("sys", {"b": 1, "a": 2}, response_format=rf)
    assert len(sent_bodies) == 1
    raw = sent_bodies[0]
    assert '"properties":{"facts":' in raw
    assert raw.index('"facts":{"type":"array"') < raw.index('"goals":{"type":"array"')
    assert '"goal_id"' not in raw and '"step_id"' not in raw


def test_frozen_task_allows_null_or_ambiguity_edits_but_rejects_goal_changes():
    repair_schema = build_derivation_plan_schema(
        document_ids=["doc_1"], units=["day"], has_diff=False, allow_reinterpretation=True
    )
    assert repair_schema["required"][0] == "reinterpretation"
    assert repair_schema["required"][1] == "task"
    assert {"type": "null"} in repair_schema["properties"]["task"]["anyOf"]

    class NullTaskRepairScenario:
        def __init__(self, *, mode: str):
            self.identity = {"provider": "test", "model": f"repair-{mode}"}
            self.mode = mode
            self.turn = 0

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            self.turn += 1
            if self.turn == 1:
                return {
                    "output": {
                        "facts": [{"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                                   "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                                   "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                                   "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                        "goals": [{
                            "original_quote": "Hoy es viernes", "kind": "fact",
                            "subject": "Hoy", "predicate": "weekday", "concept": "weekday", "event": "es",
                            "value": "viernes", "unit": None, "polarity": 1, "revision": "source",
                            "scope": {}, "conditions": [],
                            "direct": None,
                            "steps": [{
                                "name": "s1", "operation": "add", "args": ["f_hoy", "f_hoy"],
                                "parameters": {}, "output": {"subject": "Hoy", "predicate": "weekday", "revision": "source", "scope": {}, "conditions": []},
                                "assumptions": [],
                            }],
                            "missing": [],
                        }],
                        "ambiguities": ["Initial ambiguity note"],
                        "assumptions": [],
                        "reinterpretation": False,
                    },
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }

            goal = {
                "original_quote": "Hoy es viernes", "kind": "fact",
                "subject": "modified_subject" if self.mode == "goal_drift" else "Hoy",
                "predicate": "weekday", "concept": "weekday", "event": "es",
                "value": "viernes", "unit": None, "polarity": 1, "revision": "source",
                "scope": {}, "conditions": [],
                "direct": "f_hoy", "steps": [], "missing": [],
            }
            ambs = [] if self.mode == "ambiguity_drift" else ["Initial ambiguity note"]

            return {
                "output": {
                    "reinterpretation": False,
                    "facts": [{"name": "f_hoy", "kind": "literal", "document_id": "doc_1", "revision": None,
                               "line_start": 1, "line_end": 1, "entity": "Hoy", "event": "es",
                               "concept": "weekday", "predicate": "weekday", "value": "viernes", "unit": None,
                               "direction": None, "anchor_reference": None, "scope": {}, "conditions": []}],
                    "goals": [goal],
                    "ambiguities": ambs,
                    "assumptions": [],
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    for mode in ("null_task", "ambiguity_drift"):
        res = ClaimVerifier(model=NullTaskRepairScenario(mode=mode), max_retries=1, unit_profile="es").verify(
            {"doc_1": "Hoy es viernes."}, "Hoy es viernes"
        )
        assert res.verification.payload["derivation_status"] == "valid"
        assert res.task.payload["ambiguities"] == ["Initial ambiguity note"]

    res_blocked = ClaimVerifier(model=NullTaskRepairScenario(mode="goal_drift"), max_retries=1, unit_profile="es").verify(
        {"doc_1": "Hoy es viernes."}, "Hoy es viernes"
    )
    assert res_blocked.verification.payload["derivation_status"] == "not_run"
    assert res_blocked.verification.payload["issues"][0]["code"] == "TASK_CHANGED_IN_REPAIR"
