"""Engineering checks for Bloque 1 core fixes and Bloque 2 Capacity Envelope Advisor."""
from __future__ import annotations

import json
import urllib.request

from _layer_fixtures import PRODUCER, goal_row, run, step
from claimlayer.cli import main as cli_main
from claimlayer.semantic.adapters import ModelOutputTruncatedError, OpenAICompatibleModel
from claimlayer.v4 import assess_capacity_envelope, verify_claim
from claimlayer.v4.premise_grounding import verify_premise_grounding
from claimlayer.v4.task_interpretation import claim_coverage


def test_annualized_currency_dimensions_compatible_when_annual_rate_input_present() -> None:
    docs = {
        "ind": "Class C Notes have principal of $50,000,000 and bear interest at 6.75% per annum.",
    }
    p1 = {
        "claim_id": "p1",
        "kind": "literal",
        "document_id": "ind",
        "quote": "principal of $50,000,000",
        "entity": "Class C Notes",
        "event": "principal",
        "predicate": "principal",
        "value": 50000000,
        "unit": "USD",
    }
    p2 = {
        "claim_id": "p2",
        "kind": "literal",
        "document_id": "ind",
        "quote": "bear interest at 6.75% per annum",
        "entity": "Class C Notes",
        "event": "bear interest",
        "predicate": "coupon_rate",
        "value": 6.75,
        "unit": "percent_per_annum",
    }
    st = step(
        "pct",
        premises=["p1", "p2"],
        output={"subject": "Class C Notes", "predicate": "annual_interest", "revision": "source", "scope": {}, "conditions": []},
    )

    claim = "Annual interest on Class C Notes is $3,375,000 per year."
    goal = dict(subject="Class C Notes", predicate="annual_interest", value=3375000, unit="USD_per_year")
    _, _, _, v = run(docs, claim, goal, [p1, p2], [st])
    row = goal_row(v)
    assert row["derivation_status"] == "valid"
    assert row["formal_comparison"] == "satisfied"
    assert "annual_period_currency_unit_assumed" in row["assumptions"]

    # Contradiction also evaluates cleanly instead of failing dimension compatibility
    wrong_goal = dict(subject="Class C Notes", predicate="annual_interest", value=3250000, unit="USD_per_year")
    _, _, _, v_bad = run(docs, "Annual interest is $3,250,000 per year.", wrong_goal, [p1, p2], [st])
    assert goal_row(v_bad)["derivation_status"] == "valid"
    assert goal_row(v_bad)["formal_comparison"] == "contradicted"


def test_layer3_event_grounding_accepts_preceding_list_header() -> None:
    doc_text = (
        "Interest accrues on each class of Notes at the following fixed rates per annum:\n"
        "Class B Notes: 5.85% per annum\n"
        "Class C Notes: 6.50% per annum\n"
    )
    from claimlayer.semantic.models import SourceDocument

    docs = {"om": SourceDocument(document_id="om", text=doc_text)}
    res = verify_premise_grounding(
        {
            "claim_id": "p1",
            "document_id": "om",
            "kind": "literal",
            "quote": "Class C Notes: 6.50% per annum",
            "entity": "Class C Notes",
            "event": "Interest accrues fixed rates per annum",
            "value": 6.5,
            "unit": "percent_per_annum",
        },
        docs,
    )
    assert res.grounded is True
    assert "event_source_overlap" in res.checks_passed


def test_layer2_scope_covered_citation_not_flagged_uncovered() -> None:
    claim = "Under Section 2.03 of the Indenture, Class C Notes bear interest at 6.75% per annum."
    cov = claim_coverage(
        claim,
        [
            {
                "original_quote": "Class C Notes bear interest at 6.75% per annum",
                "scope": {"document_id": "Indenture", "section": "Section 2.03"},
            }
        ],
    )
    assert cov["complete"] is True
    assert cov["uncovered_spans"] == []


def test_model_truncation_raises_capacity_limit_escalation(monkeypatch) -> None:
    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self, _n: int = -1) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    raw_truncated = {
        "id": "chatcmpl-1",
        "model": "dummy-model",
        "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": ""}}],
        "usage": {
            "prompt_tokens": 9000,
            "completion_tokens": 16384,
            "total_tokens": 25384,
            "completion_tokens_details": {"reasoning_tokens": 16384},
        },
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResp(json.dumps(raw_truncated).encode()))
    # adapters.py imports `from urllib.request import urlopen`; patch on adapters module directly as well.
    import claimlayer.semantic.adapters as adapters_mod

    monkeypatch.setattr(adapters_mod, "urlopen", lambda req, timeout=None: _FakeResp(json.dumps(raw_truncated).encode()))
    model = OpenAICompatibleModel(base_url="https://example.invalid/v1", model="dummy-model", api_key="test", max_tokens=16384)
    res = verify_claim(
        [{"document_id": "doc.txt", "text": "Coupon is 6.75%.", "completeness": "partial"}],
        "Coupon is 6.75%.",
        model=model,
        max_retries=2,
    )
    dec = res.decision.payload
    assert dec["disposition"] == "ESCALATE"
    assert dec["escalation_category"] == "capacity_limit"
    assert "CAPACITY_LIMIT_EXCEEDED" in dec["reasons"]
    codes = {a["code"] for a in dec["capacity_advisory"]}
    assert "PLANNER_OUTPUT_TRUNCATED" in codes
    assert "CORPUS_PARTIAL_SCOPE" in codes
    assert res.trace["calls"] == 1  # Breaks immediately instead of retrying the same ceiling.


def test_cli_check_capacity_strict_exit_code(capsys) -> None:
    rc_bad = cli_main([
        "check-capacity",
        "--corpus-chars", "222000",
        "--document-count", "3",
        "--max-source-chars", "24000",
        "--max-tokens", "16384",
        "--strict",
    ])
    assert rc_bad == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "insufficient"

    rc_ok = cli_main([
        "check-capacity",
        "--corpus-chars", "5000",
        "--document-count", "1",
        "--max-source-chars", "24000",
        "--max-tokens", "32768",
        "--strict",
    ])
    assert rc_ok == 0


def test_verify_claim_preflight_halts_with_zero_llm_calls_when_insufficient(monkeypatch) -> None:
    import claimlayer.semantic.adapters as adapters_mod

    called = {"count": 0}

    def fail_if_called(*_a, **_kw):
        called["count"] += 1
        raise AssertionError("LLM provider must not be called when preflight is insufficient")

    monkeypatch.setattr(adapters_mod, "urlopen", fail_if_called)
    big_doc = "Class C Notes bear interest at 6.75% per annum. " * 400  # >12,000 chars
    model = OpenAICompatibleModel(
        base_url="https://example.invalid/v1",
        model="dummy-model",
        api_key="test",
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    res = verify_claim([{"document_id": "ind.txt", "text": big_doc}], "Class C Notes coupon is 6.75%.", model=model)
    assert called["count"] == 0
    assert res.trace["status"] == "capacity_blocked"
    assert res.trace["calls"] == 0
    assert "DELTORYX_PLANNER_MAX_TOKENS=32768" in res.trace["capacity_remediation"]
    dec = res.decision.payload
    assert dec["escalation_category"] == "capacity_limit"
    assert "CAPACITY_LIMIT_EXCEEDED" in dec["reasons"]

    # With enforce_capacity=False, bypasses preflight and attempts the call.
    verify_claim(
        [{"document_id": "ind.txt", "text": big_doc}],
        "Class C Notes coupon is 6.75%.",
        model=model,
        enforce_capacity=False,
    )
    assert called["count"] >= 1


def test_doctor_offline_and_mocked_provider_probes(capsys, monkeypatch) -> None:
    from urllib.error import HTTPError
    from claimlayer.v4.doctor import run_provider_doctor

    # 1. Offline missing key -> status=error
    monkeypatch.delenv("MISSING_KEY_VAR", raising=False)
    res_err = run_provider_doctor(api_key_env="MISSING_KEY_VAR", offline=True)
    assert res_err["status"] == "error"
    assert res_err["checks"][0]["name"] == "api_key_configured"
    assert res_err["checks"][0]["status"] == "error"

    # 2. Mocked HTTP opener: chat succeeds, json_schema returns HTTP 400 -> warning with fallback guidance
    class _OkResp:
        def __init__(self, body: dict) -> None:
            self._b = json.dumps(body).encode("utf-8")

        def read(self, _n: int = -1) -> bytes:
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_opener(req, timeout=30.0):
        payload = json.loads(req.data.decode("utf-8"))
        if "response_format" in payload:
            raise HTTPError(req.full_url, 400, "json_schema unsupported", {}, None)
        return _OkResp({
            "model": "custom/model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "completion_tokens_details": {"reasoning_tokens": 0}},
        })

    res_warn = run_provider_doctor(
        api_key="dummy-key",
        model="custom/model",
        max_tokens=32768,
        corpus_chars=5000,
        http_opener=fake_opener,
    )
    assert res_warn["status"] == "warning"
    by_name = {c["name"]: c for c in res_warn["checks"]}
    assert by_name["chat_completions_probe"]["status"] == "ok"
    assert by_name["structured_output_probe"]["status"] == "warning"
    assert "DELTORYX_PLANNER_STRUCTURED_OUTPUT=false" in by_name["structured_output_probe"]["recommendation"]

    # 3. CLI offline check
    monkeypatch.setenv("NVIDIA_API_KEY", "dummy-key")
    rc = cli_main(["doctor", "--offline", "--corpus-chars", "222851", "--max-tokens", "16384", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error"
    assert "DELTORYX_PLANNER_MAX_TOKENS=32768" in out["remediation"]


def test_human_summary_covers_planner_defect_capacity_and_verdicts() -> None:
    from claimlayer.v4.contracts import VerificationReceipt
    from claimlayer.v4.context import build_context
    from claimlayer.v4.decision_policy import decide

    ctx = build_context({"d": "Source text."}, "Test claim.")
    v_def = VerificationReceipt.create(
        {
            "derivation_status": "invalid",
            "goals": [],
            "issues": [{"code": "EVENT_VALUE_MISMATCH", "message": "mismatch"}],
        },
        producer={"component": "test"},
        parents=[ctx],
    )
    d_def = decide(ctx, None, v_def).payload
    assert "EVENT_VALUE_MISMATCH" in d_def["human_summary"]
    assert "NO significa que la afirmación sea verdadera ni falsa" in d_def["human_summary"]

    v_not_run = VerificationReceipt.create(
        {"derivation_status": "not_run", "goals": [], "issues": []},
        producer={"component": "test"},
        parents=[ctx],
    )
    d_cap = decide(
        ctx,
        None,
        v_not_run,
        capacity_limit=True,
        capacity_advisories=[{"code": "PLANNER_OUTPUT_TRUNCATED", "message": "raise max_tokens"}],
    ).payload
    assert "PLANNER_OUTPUT_TRUNCATED" in d_cap["human_summary"]

    v_sat = VerificationReceipt.create(
        {"derivation_status": "valid", "goals": [{"formal_comparison": "satisfied"}]},
        producer={"component": "test"},
        parents=[ctx],
    )
    satisfied = decide(ctx, None, v_sat).payload["human_summary"]
    assert satisfied.startswith("Demostrado con estas fuentes") and "No examinado" in satisfied

    v_con = VerificationReceipt.create(
        {"derivation_status": "valid", "goals": [{"formal_comparison": "contradicted"}]},
        producer={"component": "test"},
        parents=[ctx],
    )
    assert "contradicen la respuesta" in decide(ctx, None, v_con).payload["human_summary"]


def test_physical_unit_profile_conversions_and_standard_fingerprint_stability() -> None:
    from decimal import Decimal
    import pytest

    from claimlayer.semantic.models import digest
    from claimlayer.v4._formal_utils import resolve_unit_profile
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS, STANDARD_UNITS, UNIT_PROFILES, UnmappedProposal

    standard_fp = digest(STANDARD_UNITS.describe())
    assert "physical" in UNIT_PROFILES
    assert PHYSICAL_UNITS is UNIT_PROFILES["physical"]
    # STANDARD_UNITS must remain untouched so legacy preregistered fingerprints do not change.
    assert digest(STANDARD_UNITS.describe()) == standard_fp
    assert resolve_unit_profile("physical", "CrCl is 45 mL/min", ["Weight 154 lb"]) == ("physical", PHYSICAL_UNITS)

    lb_base, lb_unit = PHYSICAL_UNITS.to_base("154", "lb", "test.weight")
    kg_base, kg_unit = PHYSICAL_UNITS.to_base("69.85322498", "kg", "test.weight")
    assert lb_unit == kg_unit == "g"
    assert abs(Decimal(lb_base) - Decimal(kg_base)) < Decimal("0.001")

    cm_base, cm_unit = PHYSICAL_UNITS.to_base("175", "cm", "test.height")
    m_base, m_unit = PHYSICAL_UNITS.to_base("1.75", "m", "test.height")
    assert cm_unit == m_unit == "m"
    assert Decimal(cm_base) == Decimal(m_base)

    in_base, in_unit = PHYSICAL_UNITS.to_base("70", "in", "test.height")
    assert in_unit == "m"
    assert Decimal(in_base) == Decimal("1.778")

    gd_base, gd_unit = PHYSICAL_UNITS.to_base("4", "g/dL", "test.alb")
    mgd_base, mgd_unit = PHYSICAL_UNITS.to_base("4000", "mg/dL", "test.alb")
    assert gd_unit == mgd_unit == "mg/dL"
    assert Decimal(gd_base) == Decimal(mgd_base)

    meq_base, meq_unit = PHYSICAL_UNITS.to_base("139", "mEq/L", "test.na")
    mmol_base, mmol_unit = PHYSICAL_UNITS.to_base("139", "mmol/L", "test.na")
    assert meq_unit == "mEq/L" and mmol_unit == "mmol/L"
    assert PHYSICAL_UNITS.lookup(meq_unit).dimension != PHYSICAL_UNITS.lookup(mmol_unit).dimension
    assert Decimal(meq_base) == Decimal(mmol_base)

    with pytest.raises(UnmappedProposal):
        STANDARD_UNITS.lookup("lb", "test.standard")
    assert PHYSICAL_UNITS.lookup("lb").dimension != PHYSICAL_UNITS.lookup("cm").dimension
    assert PHYSICAL_UNITS.lookup("mg/dL").dimension != PHYSICAL_UNITS.lookup("mL/min").dimension


def test_parse_proposed_operations_normalizes_typed_inputs_and_rejects_duplicates() -> None:
    from decimal import Decimal
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    ops, defects = parse_proposed_operations(
        [
            {
                "name": "corrected_calcium",
                "inputs": ["serum_albumin:quantity", "serum_calcium:quantity"],
                "output_type": "quantity",
                "output_unit": "mg/dL",
                "expression": {
                    "op": "add",
                    "args": [
                        {
                            "op": "mul",
                            "args": [
                                {"const": 0.8},
                                {"op": "sub", "args": [{"const": 4.0}, {"input": "serum_albumin"}]},
                            ],
                        },
                        {"input": "serum_calcium"},
                    ],
                },
            }
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    assert len(ops) == 1
    assert ops[0].inputs == ("serum_albumin", "serum_calcium")
    val = evaluate_expression(
        ops[0].expression,
        {"serum_albumin": Decimal("3.1"), "serum_calcium": Decimal("8.6")},
    )
    assert val == 9.32

    # Duplicate normalized names and malformed identifiers must still be rejected
    _, bad_dup = parse_proposed_operations(
        [{"name": "bad_dup", "inputs": ["x:quantity", "x"]}],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert [d["code"] for d in bad_dup] == ["INVALID_PROPOSED_OPERATION_INPUTS"]

    _, bad_id = parse_proposed_operations(
        [{"name": "bad_id", "inputs": ["123bad"]}],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert [d["code"] for d in bad_id] == ["INVALID_PROPOSED_OPERATION_INPUTS"]


def test_layer3_inline_key_value_comma_and_same_line_header_grounding() -> None:
    from claimlayer.semantic.models import SourceDocument
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    docs = {
        "note": SourceDocument(document_id="note", text="height, 172.7 cm; weight, 72.6 kg;"),
        "proto": SourceDocument(document_id="proto", text="Unit conversions: 1 lb = 0.45 kg; 1 in = 2.54 cm"),
        "comp": SourceDocument(document_id="comp", text="Alice earns $100, Bob earns $200."),
    }

    res_kv = verify_premise_grounding(
        {
            "claim_id": "p1",
            "document_id": "note",
            "kind": "literal",
            "quote": "height, 172.7 cm",
            "event": "height, 172.7 cm",
            "value": 172.7,
            "unit": "cm",
        },
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_kv.grounded is True
    assert "event_interpreted" in res_kv.checks_passed

    res_hdr = verify_premise_grounding(
        {
            "claim_id": "p2",
            "document_id": "proto",
            "kind": "literal",
            "quote": "Unit conversions: 1 lb = 0.45 kg; 1 in = 2.54 cm",
            "event": "Unit conversions: 1 in = 2.54 cm",
            "value": 2.54,
            "unit": "cm",
        },
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert res_hdr.grounded is True
    assert "event_source_overlap" in res_hdr.checks_passed

    res_neg = verify_premise_grounding(
        {
            "claim_id": "p3",
            "document_id": "comp",
            "kind": "literal",
            "quote": "Alice earns $100, Bob earns $200.",
            "entity": "Bob",
            "subjects": ["Alice", "Bob"],
            "event": "Alice earns",
            "value": 200,
            "unit": "USD",
        },
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    # The event is written next to the other salary. The reading is admitted and never presented as settled.
    assert res_neg.grounded is True
    assert "event_unclear" in res_neg.checks_passed


def test_adapter_retries_on_transient_connection_reset_error(monkeypatch) -> None:
    calls = {"n": 0}

    class _FakeResp:
        def read(self, _n: int = -1) -> bytes:
            return json.dumps(
                {
                    "model": "dummy-model",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_urlopen(_req, timeout=45.0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionResetError(54, "Connection reset by peer")
        return _FakeResp()

    monkeypatch.setattr("claimlayer.semantic.adapters.urlopen", _fake_urlopen)
    model = OpenAICompatibleModel(
        base_url="https://api.example.com/v1",
        model="dummy-model",
        api_key="dummy-key",
        retries=1,
    )
    out = model.complete("sys", {"hello": "world"})
    assert calls["n"] == 2
    assert out["output"] == {"ok": True}


def test_parse_proposed_operations_accepts_descriptive_const_unit_and_rejects_bad_unit() -> None:
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    ops, defects = parse_proposed_operations(
        [
            {
                "name": "compute_ibw_female",
                "inputs": ["height_in:quantity"],
                "output_type": "quantity",
                "output_unit": "kg",
                "expression": {
                    "op": "add",
                    "args": [
                        {"const": 45.5, "unit": "kg"},
                        {
                            "op": "mul",
                            "args": [
                                {"const": 2.3, "unit": "kg/in"},
                                {"op": "sub", "args": [{"input": "height_in"}, {"const": 60, "unit": "in"}]},
                            ],
                        },
                    ],
                },
            }
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    assert len(ops) == 1
    assert abs(evaluate_expression(ops[0].expression, {"height_in": 62.9921}) - 52.38183) < 1e-4

    _, bad_unit = parse_proposed_operations(
        [
            {
                "name": "bad_const_unit",
                "inputs": ["x"],
                "expression": {"op": "add", "args": [{"input": "x"}, {"const": 1, "unit": 123}]},
            }
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert [d["code"] for d in bad_unit] == ["INVALID_PROPOSED_EXPRESSION"]


def test_arithmetic_step_errors_route_to_planner_defect_not_insufficient_evidence() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.contracts import VerificationReceipt
    from claimlayer.v4.decision_policy import decide

    docs = {"doc": "Measured sodium is 107 mEq/L."}
    p1 = {
        "claim_id": "p1",
        "kind": "literal",
        "document_id": "doc",
        "quote": "Measured sodium is 107 mEq/L.",
        "event": "Measured sodium",
        "value": 107,
        "unit": "mEq/L",
    }
    st_bad = step(
        "sub",
        premises=["p1"],  # missing 2nd operand -> planner wiring error, not missing corpus evidence
        output={"subject": "patient", "predicate": "delta", "revision": "source", "scope": {}, "conditions": []},
    )
    ctx, task, prem, ver = run(
        docs,
        "Delta is 10 mEq/L.",
        dict(subject="patient", predicate="delta", value=10, unit="mEq/L"),
        [p1],
        [st_bad],
    )
    assert goal_row(ver)["derivation_status"] == "invalid"
    dec = decide(ctx, task, ver)
    assert dec.payload["escalation_category"] == "planner_defect"

    # Also verify decision_policy defense-in-depth if incomplete + issues + no missing_premises
    fake_inc = VerificationReceipt.create(
        {
            "derivation_status": "incomplete",
            "goals": [
                {
                    "goal_id": "g1",
                    "derivation_status": "incomplete",
                    "formal_comparison": "undetermined",
                    "missing_premises": [],
                    "issues": [{"code": "SUBTRACTION_REQUIRES_AT_LEAST_TWO_OPERANDS"}],
                }
            ],
            "issues": [],
        },
        producer={"component": "test"},
        parents=[ctx, task],
    )
    dec_def = decide(ctx, task, fake_inc)
    assert dec_def.payload["escalation_category"] == "planner_defect"


def test_normalize_proposed_expression_surface_variants_and_strict_rejections() -> None:
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    ops, defects = parse_proposed_operations(
        [
            {
                "name": "compute_ibw_female",
                "inputs": ["/height_in:quantity"],
                "output_type": "quantity",
                "output_unit": "kg",
                "expression": {
                    "op": "add",
                    "output": "number",
                    "args": [
                        {"op": "const", "value": 45.5},
                        {
                            "op": "mul",
                            "args": [
                                {"op": "const", "value": 2.3},
                                {"op": "sub", "args": [{"input": "/height_in"}, {"op": "const", "value": 60}]},
                            ],
                        },
                    ],
                },
            }
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    assert len(ops) == 1
    assert ops[0].inputs == ("height_in",)
    assert abs(evaluate_expression(ops[0].expression, {"height_in": 63.0}) - 52.4) < 1e-6

    # Reject multi-segment slash paths and disallowed primitives
    _, bad_path = parse_proposed_operations(
        [{"name": "bad_path", "inputs": ["/p1/value"]}],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert [d["code"] for d in bad_path] == ["INVALID_PROPOSED_OPERATION_INPUTS"]

    _, bad_prim = parse_proposed_operations(
        [{"name": "bad_prim", "inputs": ["d"], "expression": {"op": "date_offset", "args": [{"input": "d"}, {"const": 7}]}}],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert [d["code"] for d in bad_prim] == ["INVALID_PROPOSED_EXPRESSION"]


def test_build_derivation_planner_model_omits_chat_template_kwargs_for_google_openai_anthropic() -> None:
    from claimlayer.v4 import build_derivation_planner_model

    nim_model = build_derivation_planner_model("test-key")
    assert nim_model.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}

    google_model = build_derivation_planner_model(
        "test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-3-flash-preview",
        reasoning_effort="low",
    )
    assert "chat_template_kwargs" not in google_model.extra_body
    assert google_model.extra_body == {"reasoning_effort": "low"}


def test_exec_mul_scales_single_dimension_non_base_units_to_base() -> None:
    from decimal import Decimal
    from claimlayer.v4._formal_utils import _values_match
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.justification import ClaimNode
    from claimlayer.v4.operations import DEFAULT_OPERATION_CATALOG
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    mul_op = DEFAULT_OPERATION_CATALOG.get("mul")

    n_mass = ClaimNode(claim_id="p1", subject="patient", predicate="weight", kind="extraction", value=5, unit="kg")
    n_two = ClaimNode(claim_id="p2", subject="patient", predicate="factor", kind="extraction", value=2, unit=None)
    res1 = mul_op.executor([n_mass, n_two], {}, profile)
    assert res1.ok is True
    assert res1.unit == "kg"
    assert Decimal(str(res1.value)) == Decimal("10")
    assert _values_match(res1.value, res1.unit, 10000, "g", PHYSICAL_UNITS)

    n_w = ClaimNode(claim_id="p3", subject="patient", predicate="delta_w", kind="extraction", value=50, unit="kg")
    n_k = ClaimNode(claim_id="p4", subject="patient", predicate="coef", kind="extraction", value=0.4, unit=None)
    res2 = mul_op.executor([n_k, n_w], {}, profile)
    assert res2.ok is True
    assert res2.unit == "kg"
    assert Decimal(str(res2.value)) == Decimal("20")
    assert _values_match(res2.value, res2.unit, 20000, "g", PHYSICAL_UNITS)


def test_arithmetic_arity_and_proposed_expression_emit_actionable_required_change() -> None:
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.reconstruction import parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    docs = {"note": "Patient fee is $50."}
    p1 = {
        "claim_id": "p1",
        "kind": "literal",
        "document_id": "note",
        "quote": "fee is $50",
        "entity": "Patient",
        "event": "fee",
        "predicate": "fee",
        "value": 50,
        "unit": "USD",
    }
    st_bad = step(
        "mul",
        premises=["p1"],
        params={"factor_1": 2},
        output={"subject": "Patient", "predicate": "scaled_fee", "revision": "source", "scope": {}, "conditions": []},
    )
    _, _, _, v = run(
        docs,
        "Scaled fee is $100.",
        dict(subject="Patient", predicate="scaled_fee", value=100, unit="USD"),
        [p1],
        [st_bad],
    )
    row = goal_row(v)
    assert row["derivation_status"] == "invalid"
    mul_issues = [i for i in row["issues"] if i.get("code") == "MULTIPLICATION_REQUIRES_AT_LEAST_TWO_OPERANDS"]
    assert mul_issues and "step.premises" in (mul_issues[0].get("required_change") or "")

    _, expr_defects = parse_proposed_operations(
        [{"name": "bad_ast", "inputs": ["x"], "expression": {"foo": [{"input": "x"}, {"const": 1}]}}],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert expr_defects and expr_defects[0]["code"] == "INVALID_PROPOSED_EXPRESSION"
    assert '{"op":"<primitive>","args":[<expr>,...]}' in expr_defects[0]["required_change"]


def test_normalize_proposed_expression_promotes_bare_numeric_and_bool_scalars_only() -> None:
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    ops, defects = parse_proposed_operations(
        [
            {
                "name": "age_complement",
                "inputs": ["age"],
                "output_type": "number",
                "expression": {"op": "sub", "args": [140, {"input": "age"}]},
            }
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    assert len(ops) == 1
    assert ops[0].expression == {"op": "sub", "args": [{"const": 140}, {"input": "age"}]}
    assert evaluate_expression(ops[0].expression, {"age": 55}) == 85

    _, str_defects = parse_proposed_operations(
        [
            {
                "name": "bad_bare_string_arg",
                "inputs": ["age"],
                "expression": {"op": "add", "args": ["age", 1]},
            }
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert str_defects and str_defects[0]["code"] == "INVALID_PROPOSED_EXPRESSION"


def test_verifiers_mul_div_single_dim_base_scaling_matches_operations() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    docs = {"protocol": "Slope is 2.3 kg and scale is 13. Half of 10 kg is 5 kg."}
    p1 = {"claim_id": "p1", "kind": "literal", "document_id": "protocol", "quote": "Slope is 2.3 kg", "entity": "protocol", "event": "Slope", "predicate": "slope", "value": 2.3, "unit": "kg"}
    p2 = {"claim_id": "p2", "kind": "literal", "document_id": "protocol", "quote": "scale is 13", "entity": "protocol", "event": "scale", "predicate": "scale", "value": 13, "unit": None}
    s_mul = step("mul", premises=["p1", "p2"], output={"subject": "protocol", "predicate": "scaled_mass", "revision": "source", "scope": {}, "conditions": []})
    ctx = build_context(docs, "Scaled mass is 29.9 kg.")
    task = capture_task({"goals": [{"goal_id": "g1", "original_quote": "Scaled mass is 29.9 kg.", "subject": "protocol", "predicate": "scaled_mass", "value": 29.9, "unit": "kg"}]}, ctx, producer)
    prem = build_premises([p1, p2], ctx, task, profile, producer)
    plan = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [s_mul], "missing_premises": []}]}, task, prem, producer)
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    row = ver.payload["goals"][0]
    assert row["derivation_status"] == "valid"
    assert row["formal_comparison"] == "satisfied"

    p3 = {"claim_id": "p3", "kind": "literal", "document_id": "protocol", "quote": "Half of 10 kg", "entity": "protocol", "event": "Half of", "predicate": "total_mass", "value": 10, "unit": "kg"}
    p4 = {"claim_id": "p4", "kind": "literal", "document_id": "protocol", "quote": "Half of 10 kg is 5 kg", "entity": "protocol", "event": "Half of", "predicate": "divisor", "value": 2, "unit": None}
    # Use explicit divisor 2 in text for literal match
    docs2 = {"protocol": "Mass is 10 kg with factor 2."}
    p3b = {"claim_id": "p3", "kind": "literal", "document_id": "protocol", "quote": "Mass is 10 kg", "entity": "protocol", "event": "Mass", "predicate": "total_mass", "value": 10, "unit": "kg"}
    p4b = {"claim_id": "p4", "kind": "literal", "document_id": "protocol", "quote": "with factor 2", "entity": "protocol", "event": "factor", "predicate": "divisor", "value": 2, "unit": None}
    s_div = step("div", premises=["p3", "p4"], output={"subject": "protocol", "predicate": "split_mass", "revision": "source", "scope": {}, "conditions": []})
    ctx2 = build_context(docs2, "Split mass is 5 kg.")
    task2 = capture_task({"goals": [{"goal_id": "g1", "original_quote": "Split mass is 5 kg.", "subject": "protocol", "predicate": "split_mass", "value": 5, "unit": "kg"}]}, ctx2, producer)
    prem2 = build_premises([p3b, p4b], ctx2, task2, profile, producer)
    plan2 = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [s_div], "missing_premises": []}]}, task2, prem2, producer)
    ver2 = verify_derivation(ctx2, task2, prem2, plan2, profile=profile)
    row2 = ver2.payload["goals"][0]
    assert row2["derivation_status"] == "valid"
    assert row2["formal_comparison"] == "satisfied"


def test_layer3_entity_block_header_and_shorthand_ast_normalization() -> None:
    from claimlayer.semantic.models import SourceDocument
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.premise_grounding import verify_premise_grounding
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    text = "2. Ideal Body Weight (IBW, Devine formula):\n- Male IBW (kg) = 50 kg + 2.3 kg * ((height - 60 in) / 1 in)\n3. Other Formula:\n- Foo = 99 kg"
    docs = {"protocol": SourceDocument(document_id="protocol", text=text)}
    ok_res = verify_premise_grounding(
        {
            "claim_id": "p1",
            "document_id": "protocol",
            "kind": "literal",
            "quote": "- Male IBW (kg) = 50 kg + 2.3 kg * ((height - 60 in) / 1 in)",
            "entity": "Devine formula",
            "event": "Male IBW",
            "value": 50,
            "unit": "kg",
        },
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert ok_res.grounded is True
    assert "entity_source_overlap" in ok_res.checks_passed

    bad_res = verify_premise_grounding(
        {
            "claim_id": "p2",
            "document_id": "protocol",
            "kind": "literal",
            "quote": "- Male IBW (kg) = 50 kg + 2.3 kg * ((height - 60 in) / 1 in)",
            "entity": "Other Formula",
            "subjects": ["Male IBW", "Other Formula"],
            "event": "Male IBW",
            "value": 50,
            "unit": "kg",
        },
        docs,
        unit_registry=PHYSICAL_UNITS,
    )
    assert bad_res.grounded is False
    assert any(f.code == "ENTITY_VALUE_CLAUSE_MISMATCH" for f in bad_res.defects)

    ops, defects = parse_proposed_operations(
        [{"name": "half_val", "inputs": ["x"], "output_type": "number", "expression": {"div": [{"input": "x"}, 2]}}],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    assert ops[0].expression == {"op": "div", "args": [{"input": "x"}, {"const": 2}]}
    assert evaluate_expression(ops[0].expression, {"x": 10}) == 5


def test_capture_task_rejects_hallucinated_numeric_goal_value() -> None:
    import pytest
    from claimlayer.v4.context import build_context
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.task_interpretation import capture_task

    producer = {"component": "test", "version": "1"}
    claim_bad = "Under the clinical protocol, the patient's Ideal Body Weight is 91.555 kg."
    ctx = build_context({"note": "Height is 73 in."}, claim_bad)

    with pytest.raises(ContractError) as exc:
        capture_task(
            {
                "goals": [
                    {
                        "goal_id": "g1",
                        "original_quote": "the patient's Ideal Body Weight is 91.555 kg",
                        "kind": "fact",
                        "subject": "patient",
                        "predicate": "ideal_body_weight",
                        "value": 79.9,
                        "unit": "kg",
                    }
                ]
            },
            ctx,
            producer,
        )
    assert exc.value.code == "GOAL_VALUE_NOT_IN_CLAIM"

    # Legitimate exact, scaled, and word-number values all pass
    for claim_ok, quote_ok, val_ok, unit_ok in (
        (claim_bad, "the patient's Ideal Body Weight is 91.555 kg", 91.555, "kg"),
        ("Interest is $3.375 million per year.", "Interest is $3.375 million per year", 3375000, "USD_per_year"),
        ("Spread is 25 bps.", "Spread is 25 bps", 0.25, "percentage_point"),
        ("Diff changed three lines.", "Diff changed three lines", 3, None),
    ):
        ctx_ok = build_context({"note": "dummy"}, claim_ok)
        task_ok = capture_task(
            {
                "goals": [
                    {
                        "goal_id": "g1",
                        "original_quote": quote_ok,
                        "kind": "fact",
                        "subject": "s",
                        "predicate": "p",
                        "value": val_ok,
                        "unit": unit_ok,
                    }
                ]
            },
            ctx_ok,
            producer,
        )
        assert task_ok.payload["goals"][0]["value"] == val_ok


def test_mandatory_age_obligation_not_triggered_by_scalar_age_input_in_non_temporal_formula() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    docs = {"note": "Patient age index 42 has score factor 2.53 mL/min."}
    p1 = {
        "claim_id": "p1",
        "kind": "literal",
        "document_id": "note",
        "quote": "age index 42",
        "entity": "patient",
        "event": "age index",
        "predicate": "age",
        "value": 42,
        "unit": None,
    }
    p2 = {
        "claim_id": "p2",
        "kind": "literal",
        "document_id": "note",
        "quote": "factor 2.53 mL/min",
        "entity": "patient",
        "event": "factor",
        "predicate": "factor",
        "value": 2.53,
        "unit": "mL/min",
    }
    st = step(
        "mul",
        premises=["p1", "p2"],
        output={"subject": "patient", "predicate": "clearance_score", "revision": "source", "scope": {}, "conditions": []},
    )
    claim = "Clearance score is 106.26 mL/min."
    ctx = build_context(docs, claim)
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": claim, "subject": "patient", "predicate": "clearance_score", "value": 106.26, "unit": "mL/min"}]},
        ctx,
        producer,
    )
    prem = build_premises([p1, p2], ctx, task, profile, producer)
    plan = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [st], "missing_premises": []}]}, task, prem, producer)
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    row = goal_row(ver)
    assert row["derivation_status"] == "valid"
    assert row["formal_comparison"] == "satisfied"
    assert not any("MISSING_OR_UNPARSEABLE_DATES" in str(m) for m in row["missing_premises"])


def test_conclusion_presented_in_target_unit_when_same_dimension() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    docs = {"protocol": "Base 50000 g and 50 kg plus 2.3 kg times 13."}
    p1_g = {"claim_id": "p1", "kind": "literal", "document_id": "protocol", "quote": "Base 50000 g", "entity": "protocol", "event": "Base", "predicate": "base_weight", "value": 50000, "unit": "g"}
    p1_kg = {"claim_id": "p1", "kind": "literal", "document_id": "protocol", "quote": "and 50 kg", "entity": "protocol", "event": "and", "predicate": "base_weight", "value": 50, "unit": "kg"}
    p2 = {"claim_id": "p2", "kind": "literal", "document_id": "protocol", "quote": "plus 2.3 kg", "entity": "protocol", "event": "plus", "predicate": "slope", "value": 2.3, "unit": "kg"}
    p3 = {"claim_id": "p3", "kind": "literal", "document_id": "protocol", "quote": "times 13", "entity": "protocol", "event": "times", "predicate": "delta", "value": 13, "unit": None}
    s1 = step("mul", premises=["p2", "p3"], cid="c1", output={"subject": "patient", "predicate": "inc", "revision": "source", "scope": {}, "conditions": []})
    s2 = step("add", premises=["p1", "c1"], cid="c2", output={"subject": "patient", "predicate": "ideal_body_weight", "revision": "source", "scope": {}, "conditions": []})

    claim = "Ideal Body Weight is 90.15 kg."
    ctx = build_context(docs, claim)
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": claim, "subject": "patient", "predicate": "ideal_body_weight", "value": 90.15, "unit": "kg"}]},
        ctx,
        producer,
    )
    prem_mixed = build_premises([p1_g, p2, p3], ctx, task, profile, producer)
    plan_mixed = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c2", "steps": [s1, s2], "missing_premises": []}]}, task, prem_mixed, producer)
    ver_mixed = verify_derivation(ctx, task, prem_mixed, plan_mixed, profile=profile)
    row_mixed = goal_row(ver_mixed)
    assert row_mixed["derivation_status"] == "valid"
    assert row_mixed["formal_comparison"] == "contradicted"
    assert row_mixed["conclusion"]["value"] == 79.9
    assert row_mixed["conclusion"]["unit"] == "kg"
    assert row_mixed["conclusion"]["base_value"] == 79900
    assert row_mixed["conclusion"]["base_unit"] == "g"

    prem_same = build_premises([p1_kg, p2, p3], ctx, task, profile, producer)
    plan_same = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c2", "steps": [s1, s2], "missing_premises": []}]}, task, prem_same, producer)
    ver_same = verify_derivation(ctx, task, prem_same, plan_same, profile=profile)
    row_same = goal_row(ver_same)
    assert row_same["derivation_status"] == "valid"
    assert row_same["formal_comparison"] == "contradicted"
    assert row_same["conclusion"]["value"] == 79.9
    assert row_same["conclusion"]["unit"] == "kg"


def test_is_present_refutes_false_absence_claim_at_grade_a() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    docs = {"note": "Patient height is 188 cm."}
    p1 = {"claim_id": "p1", "kind": "literal", "document_id": "note", "quote": "height is 188 cm", "entity": "Patient", "event": "height", "predicate": "height", "concept": "height", "value": 188, "unit": "cm"}
    st = step("is_present", premises=["p1"], cid="c1", output={"subject": "Patient", "predicate": "present:height", "revision": "source", "scope": {}, "conditions": []})
    claim = "Height is not provided."
    ctx = build_context(docs, claim)
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": claim, "subject": "Patient", "predicate": "present:height", "concept": "height", "event": "height", "value": False, "unit": None, "requested_unit": "cm"}]},
        ctx,
        producer,
    )
    prem = build_premises([p1], ctx, task, profile, producer)
    plan = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [st], "missing_premises": []}]}, task, prem, producer)
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    row = goal_row(ver)
    assert row["derivation_status"] == "valid"
    assert row["formal_comparison"] == "contradicted"
    assert row["reliability"]["grade"] == "A"
    assert row["conclusion"]["value"] is True


def test_expression_primitives_round_floor_ceil() -> None:
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    ops, defects = parse_proposed_operations(
        [
            {"name": "round_2", "inputs": ["x"], "output_type": "number", "expression": {"op": "round", "args": [{"input": "x"}, {"const": 2}]}},
            {"name": "round_int", "inputs": ["x"], "output_type": "number", "expression": {"op": "round", "args": [{"input": "x"}]}},
            {"name": "fl", "inputs": ["x"], "output_type": "number", "expression": {"op": "floor", "args": [{"input": "x"}]}},
            {"name": "ce", "inputs": ["x"], "output_type": "number", "expression": {"op": "ceil", "args": [{"input": "x"}]}},
        ],
        core_catalog=build_default_operation_catalog(),
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    by_name = {op.name: op.expression for op in ops}
    assert evaluate_expression(by_name["round_2"], {"x": 3.14159}) == 3.14
    assert evaluate_expression(by_name["round_int"], {"x": 2.5}) == 3
    assert evaluate_expression(by_name["fl"], {"x": 2.9}) == 2
    assert evaluate_expression(by_name["ce"], {"x": 2.1}) == 3


def test_claim_verifier_reuses_model_for_decomposed_repair_synthesis_mode() -> None:
    from claimlayer.v4 import ClaimVerifier, build_derivation_planner_model

    m = build_derivation_planner_model("test-key")
    cv = ClaimVerifier(model=m, synthesis_mode="single", repair_synthesis_mode="decomposed")
    assert cv.planner.synthesis_mode == "single"
    assert cv.repair_planner is not None
    assert cv.repair_planner.model is m
    assert cv.repair_planner.synthesis_mode == "decomposed"


def test_proposed_output_type_value_or_omitted_normalizes_to_any_and_repair_guidance_covers_unknown_kind() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import REPAIR_GUIDANCE, build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    assert "literal" in REPAIR_GUIDANCE["UNKNOWN_PREMISE_KIND"]

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    docs = {"note": "Measured length is 10 m. Rule: doubled length = 2 * measured length."}
    p1 = {"claim_id": "p1", "kind": "literal", "document_id": "note", "quote": "Measured length is 10 m.", "entity": "note", "event": "Measured length", "predicate": "length", "value": 10, "unit": "m"}
    p_rule = {"claim_id": "p_rule", "kind": "quote", "document_id": "note", "quote": "Rule: doubled length = 2 * measured length."}
    ctx = build_context(docs, "Doubled length is 20 m.")
    task = capture_task({"goals": [{"goal_id": "g1", "original_quote": "Doubled length is 20 m.", "subject": "note", "predicate": "doubled_length", "value": 20, "unit": "m"}]}, ctx, producer)
    prem = build_premises([p1, p_rule], ctx, task, profile, producer)
    plan = capture_plan(
        {
            "proposed_operations": [
                {
                    "name": "double_m",
                    "description": "Double length in m",
                    "inputs": ["x"],
                    "output_type": "value",
                    "output_unit": "m",
                    "expression": {"op": "mul", "args": [{"input": "x"}, {"const": 2}]},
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
                            "operation": "double_m",
                            "premises": ["p1"],
                            "rule_sources": ["p_rule"],
                            "applicability": [],
                            "conclusion_id": "c1",
                            "parameters": {},
                            "output": {"subject": "note", "predicate": "doubled_length", "revision": "source", "scope": {}, "conditions": []},
                        }
                    ],
                }
            ],
        },
        task,
        prem,
        producer,
    )
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    row = goal_row(ver)
    assert row["derivation_status"] == "valid"
    assert row["formal_comparison"] == "satisfied"


def test_decision_policy_exposes_contradiction_witnesses_for_boolean_refutation() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.decision_policy import decide
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    docs = {"patient_note": "Patient weighs 97 kg on admission."}
    p1 = {
        "claim_id": "p1",
        "kind": "literal",
        "document_id": "patient_note",
        "quote": "Patient weighs 97 kg on admission.",
        "entity": "Patient",
        "event": "weighs",
        "predicate": "actual_weight_kg",
        "concept": "actual_weight_kg",
        "value": 97,
        "unit": "kg",
    }
    st = step(
        "is_present",
        premises=["p1"],
        cid="c1",
        output={"subject": "Patient", "predicate": "present:actual_weight_kg", "revision": "source", "scope": {}, "conditions": []},
    )
    claim = "Actual weight is not provided."
    ctx = build_context(docs, claim)
    task = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": claim, "subject": "Patient", "predicate": "present:actual_weight_kg", "concept": "actual_weight_kg", "event": "weighs", "value": False, "unit": None, "requested_unit": "kg"}]},
        ctx,
        producer,
        unit_registry=PHYSICAL_UNITS,
    )
    prem = build_premises([p1], ctx, task, profile, producer)
    plan = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [st], "missing_premises": []}]}, task, prem, producer)
    ver = verify_derivation(ctx, task, prem, plan, profile=profile)
    dec = decide(ctx, task, ver).payload

    assert "contradicen la respuesta" in dec["human_summary"]
    assert "97 kg" in dec["human_summary"]
    witnesses = dec["contradiction_witnesses"]
    assert len(witnesses) == 1
    assert witnesses[0]["goal_id"] == "g1"
    assert witnesses[0]["grade"] == "A"
    gp = witnesses[0]["grounded_premises"][0]
    assert gp["claim_id"] == "p1"
    assert gp["value"] == 97
    assert gp["unit"] == "kg"
    assert gp["document_id"] == "patient_note"
    assert gp["quote"] == "Patient weighs 97 kg on admission."


def test_premise_grounding_accepts_compound_and_equivalent_unit_conversions_and_rejects_hallucinations() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}

    def _bind(text: str, value, unit):
        ctx = build_context({"doc": text}, "Source value")
        task = capture_task({"goals": [{"goal_id": "g1", "original_quote": "Source value", "subject": "doc", "predicate": "val", "value": True, "unit": None}]}, ctx, producer)
        return build_premises(
            [{"claim_id": "p1", "kind": "literal", "document_id": "doc", "quote": text, "entity": "doc", "event": "is", "predicate": "val", "value": value, "unit": unit}],
            ctx,
            task,
            profile,
            producer,
        ).payload

    # Accepted deterministic equivalences
    assert _bind("She is 160 cm (5 ft 3 in) tall.", 63, "in")["admitted"]
    assert _bind("She is 160 cm tall.", 62.99, "in")["admitted"]
    assert _bind("Weight is 105 kg.", 231.49, "lb")["admitted"]
    assert _bind("Fee is 1000 EUR per year.", 83.33, "EUR_per_month")["admitted"]
    assert _bind("Term is 3 years 6 months.", 42, "months")["admitted"]
    assert _bind("Delay is 2 weeks 3 days.", 17, "calendar_days")["admitted"]

    # Dropping explicit percentage/bps units to unitless is rejected (VALUE_NOT_IN_EVIDENCE)
    assert _bind("Rate is 5%.", 0.05, None)["rejected"][0]["code"] == "VALUE_NOT_IN_EVIDENCE"
    assert _bind("Spread is 25 bps.", 0.0025, None)["rejected"][0]["code"] == "VALUE_NOT_IN_EVIDENCE"

    # Strictly rejected non-equivalences and hallucinations
    assert _bind("Items weigh 10 kg 20 kg.", 30, "kg")["rejected"][0]["code"] == "VALUE_NOT_IN_EVIDENCE"
    assert _bind("Height is 160 cm.", 64, "in")["rejected"][0]["code"] == "VALUE_NOT_IN_EVIDENCE"
    assert _bind("Balance is 1000.4 USD.", 1000, "USD")["rejected"][0]["code"] == "VALUE_NOT_IN_EVIDENCE"
    assert _bind("Balance is 50 EUR.", 51, "EUR")["rejected"][0]["code"] == "VALUE_NOT_IN_EVIDENCE"
    assert _bind("Balance is 100 USD.", 100, "EUR")["rejected"][0]["code"] == "UNIT_MISMATCH_WITH_EVIDENCE"


def test_capture_task_accepts_unit_equivalent_goal_and_rejects_hallucinated() -> None:
    import pytest
    from claimlayer.v4.context import build_context
    from claimlayer.v4.contracts import ContractError
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    producer = {"component": "test", "version": "1"}

    ctx1 = build_context({"doc": "Height is 5 ft 3 in."}, "Height is 5 ft 3 in.")
    t1 = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "Height is 5 ft 3 in.", "subject": "p", "predicate": "height", "value": 63, "unit": "in"}]},
        ctx1,
        producer,
        unit_registry=PHYSICAL_UNITS,
    )
    assert t1.payload["goals"][0]["value"] == 63

    ctx2 = build_context({"doc": "Weight is 105 kg."}, "Weight is 105 kg.")
    t2 = capture_task(
        {"goals": [{"goal_id": "g1", "original_quote": "Weight is 105 kg.", "subject": "p", "predicate": "weight", "value": 231.49, "unit": "lb"}]},
        ctx2,
        producer,
        unit_registry=PHYSICAL_UNITS,
    )
    assert t2.payload["goals"][0]["value"] == 231.49

    ctx3 = build_context({"doc": "Weight is 79.9 kg."}, "Weight is 91.555 kg.")
    with pytest.raises(ContractError) as exc:
        capture_task(
            {"goals": [{"goal_id": "g1", "original_quote": "Weight is 91.555 kg.", "subject": "p", "predicate": "weight", "value": 79.9, "unit": "kg"}]},
            ctx3,
            producer,
            unit_registry=PHYSICAL_UNITS,
        )
    assert exc.value.code == "GOAL_VALUE_NOT_IN_CLAIM"


def test_dimensionless_values_match_and_eq_require_exact_identity() -> None:
    from decimal import Decimal
    from claimlayer.v4._formal_utils import _values_match
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.justification import ClaimNode
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.vocabulary import STANDARD_UNITS

    assert _values_match(1, None, Decimal("0.9999999999"), None, STANDARD_UNITS) is False
    assert _values_match(1, None, Decimal("0.999999"), None, STANDARD_UNITS) is False

    cat = build_default_operation_catalog()
    prof = DomainProfile(profile_id="std", unit_registry=STANDARD_UNITS)
    a = ClaimNode("a", value=1)
    b_close = ClaimNode("b", value=0.9999999999)
    b_far = ClaimNode("b2", value=0.999999)
    assert cat.execute("eq", [a, b_close], {}, prof).value is False
    assert cat.execute("eq", [a, b_far], {}, prof).value is False
    assert cat.execute("ne", [a, b_close], {}, prof).value is True
    assert cat.execute("ne", [a, b_far], {}, prof).value is True


def test_orchestrator_grants_one_format_retry_preserving_semantic_feedback() -> None:
    from claimlayer.v4.orchestration import ClaimVerifier

    seen_feedbacks = []

    class FormatGlitchModel:
        identity = {"provider": "test", "model": "fmt-model"}

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system, payload, *, response_format=None):
            if "claim" not in payload and "questions" in payload:
                return {"output": {"issues": []}, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}
            self.calls += 1
            seen_feedbacks.append(payload.get("repair_feedback"))
            if self.calls == 1:
                # Semantic defect: cited wrong value 99 instead of 10
                return {
                    "output": {
                        "facts": [{
                            "name": "amount_fact", "kind": "literal", "document_id": "doc", "quote": "Amount is 10 USD.",
                            "entity": "doc", "event": "Amount", "concept": "amount", "predicate": "amount",
                            "value": 99, "unit": "USD",
                        }],
                        "goals": [{
                            "original_quote": "Value is 10 USD.", "kind": "fact",
                            "subject": "doc", "predicate": "amount", "concept": "amount", "event": "Amount",
                            "value": 10, "unit": "USD", "requested_unit": "USD", "polarity": 1, "revision": "source",
                            "scope": {}, "conditions": [], "direct": "amount_fact", "steps": [], "missing": [],
                        }],
                        "assumptions": [],
                        "ambiguities": [],
                        "reinterpretation": False,
                    },
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
            if self.calls == 2:
                # Purely syntactic JSON error on repair
                return {
                    "content": "{not valid json",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            return {
                "output": {
                    "reinterpretation": False,
                    "facts": [{
                        "name": "amount_fact", "kind": "literal", "document_id": "doc", "quote": "Amount is 10 USD.",
                        "entity": "doc", "event": "Amount", "concept": "amount", "predicate": "amount",
                        "value": 10, "unit": "USD",
                    }],
                    "goals": [{
                        "original_quote": "Value is 10 USD.", "kind": "fact",
                        "subject": "doc", "predicate": "amount", "concept": "amount", "event": "Amount",
                        "value": 10, "unit": "USD", "requested_unit": "USD", "polarity": 1, "revision": "source",
                        "scope": {}, "conditions": [], "direct": "amount_fact", "steps": [], "missing": [],
                    }],
                    "assumptions": [],
                    "ambiguities": [],
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

    res = ClaimVerifier(model=FormatGlitchModel(), max_retries=1, structured_output=False).verify(
        {"doc": "Amount is 10 USD."}, "Value is 10 USD."
    )
    assert res.trace["calls"] == 4
    assert res.verification.payload["derivation_status"] == "valid"
    fb = seen_feedbacks[2]
    fb_issues = fb.get("issues", []) if isinstance(fb, dict) else (fb or [])
    codes_seen_on_call3 = {i.get("code") for i in fb_issues}
    assert "VALUE_NOT_IN_EVIDENCE" in codes_seen_on_call3
    assert "malformed_proposal" in codes_seen_on_call3

    class AlwaysMalformedModel:
        identity = {"provider": "test", "model": "bad-json"}

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system, payload, *, response_format=None):
            self.calls += 1
            return {"content": "{bad", "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}

    zero_retry_model = AlwaysMalformedModel()
    res_zero = ClaimVerifier(model=zero_retry_model, max_retries=0, structured_output=False).verify(
        {"doc": "Amount is 10 USD."}, "Value is 10 USD."
    )
    assert zero_retry_model.calls == 1
    assert res_zero.trace["calls"] == 1


def test_arithmetic_preserves_operand_units_and_finer_mixed_unit() -> None:
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.justification import ClaimNode
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    cat = build_default_operation_catalog()
    prof = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)

    r_sub_yrs = cat.execute("sub", [ClaimNode("a", value=140, unit="years"), ClaimNode("b", value=55, unit="years")], {}, prof)
    assert r_sub_yrs.ok and r_sub_yrs.value == 85 and r_sub_yrs.unit == "years"

    r_sub_alb = cat.execute("sub", [ClaimNode("a", value=4.0, unit="g/dL"), ClaimNode("b", value=3.1, unit="g/dL")], {}, prof)
    assert r_sub_alb.ok and r_sub_alb.value == 0.9 and r_sub_alb.unit == "g/dL"

    r_add_mix = cat.execute("add", [ClaimNode("a", value=5, unit="ft"), ClaimNode("b", value=2, unit="in")], {}, prof)
    assert r_add_mix.ok and r_add_mix.value == 62 and r_add_mix.unit == "in"

    r_mul = cat.execute("mul", [ClaimNode("a", value=2.3, unit="kg"), ClaimNode("b", value=13)], {}, prof)
    assert r_mul.ok and r_mul.value == 29.9 and r_mul.unit == "kg"

    r_div = cat.execute("div", [ClaimNode("a", value=10, unit="kg"), ClaimNode("b", value=2)], {}, prof)
    assert r_div.ok and r_div.value == 5 and r_div.unit == "kg"


def test_mul_two_same_dimension_operands_does_not_claim_linear_unit() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.justification import ClaimNode
    from claimlayer.v4.operations import build_default_operation_catalog
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    cat = build_default_operation_catalog()
    prof = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    out = cat.execute("mul", [ClaimNode("a", value=5, unit="ft"), ClaimNode("b", value=12, unit="in")], {}, prof)
    assert out.ok is False and out.error_code == "UNDECLARED_COMPOUND_UNIT"

    producer = {"component": "test", "version": "1"}
    ctx = build_context({"doc": "Box is 5 ft by 12 in."}, "Raw product is 60.")
    task = capture_task({"goals": [{"goal_id": "g1", "original_quote": "Raw product is 60.", "subject": "Box", "predicate": "raw_prod", "value": 60, "unit": None}]}, ctx, producer)
    prem = build_premises(
        [
            {"claim_id": "p1", "kind": "literal", "document_id": "doc", "quote": "Box is 5 ft", "entity": "Box", "event": "is", "predicate": "w", "value": 5, "unit": "ft"},
            {"claim_id": "p2", "kind": "literal", "document_id": "doc", "quote": "by 12 in.", "entity": "Box", "event": "by", "predicate": "h", "value": 12, "unit": "in"},
        ],
        ctx,
        task,
        prof,
        producer,
    )
    st = step("mul", premises=["p1", "p2"], cid="c1", output={"subject": "Box", "predicate": "raw_prod", "revision": "source", "scope": {}, "conditions": []})
    plan = capture_plan({"plans": [{"goal_id": "g1", "conclusion_id": "c1", "steps": [st], "missing_premises": []}]}, task, prem, producer)
    ver = verify_derivation(ctx, task, prem, plan, profile=prof)
    row = goal_row(ver)
    assert row["derivation_status"] == "invalid"
    assert any(i.get("code") == "UNDECLARED_COMPOUND_UNIT" for i in row["issues"])


def test_proposed_operation_input_units_and_unit_mismatch_guard() -> None:
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.justification import ClaimNode
    from claimlayer.v4.operations import DEFAULT_OPERATION_CATALOG, build_default_operation_catalog
    from claimlayer.v4.reconstruction import parse_proposed_operations, proposed_operation_specs
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    prof = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)

    # 1. Without input_units: subtracting m and in raises PROPOSED_EXPRESSION_UNIT_MISMATCH
    ops_no_iu, defs_no = parse_proposed_operations(
        [{
            "name": "excess_height",
            "inputs": ["h", "thr"],
            "output_type": "number",
            "expression": {"op": "sub", "args": [{"input": "h"}, {"input": "thr"}]},
        }],
        core_catalog=DEFAULT_OPERATION_CATALOG,
        registry=PHYSICAL_UNITS,
    )
    assert defs_no == []
    cat_no = build_default_operation_catalog().extend(proposed_operation_specs(ops_no_iu))
    res_bad = cat_no.execute("excess_height", [ClaimNode("h", value=1.5748, unit="m"), ClaimNode("t", value=60, unit="in")], {}, prof)
    assert not res_bad.ok
    assert res_bad.error_code.startswith("PROPOSED_EXPRESSION_UNIT_MISMATCH")

    # 2. With input_units: 1.5748 m converts cleanly to 62 in, returning 2
    ops_iu, defs_iu = parse_proposed_operations(
        [{
            "name": "excess_height_in",
            "inputs": ["h", "thr"],
            "input_units": {"h": "in", "thr": "in"},
            "output_type": "number",
            "output_unit": "in",
            "expression": {"op": "sub", "args": [{"input": "h"}, {"input": "thr"}]},
        }],
        core_catalog=DEFAULT_OPERATION_CATALOG,
        registry=PHYSICAL_UNITS,
    )
    assert defs_iu == []
    cat_iu = build_default_operation_catalog().extend(proposed_operation_specs(ops_iu))
    res_ok = cat_iu.execute("excess_height_in", [ClaimNode("h", value=1.5748, unit="m"), ClaimNode("t", value=60, unit="in")], {}, prof)
    assert res_ok.ok and res_ok.value == 2 and res_ok.unit == "in"

    # 3. Scale-invariant comparison and same-dimension division inside proposed_operations
    ops_cmp, defs_cmp = parse_proposed_operations(
        [
            {"name": "taller_than", "inputs": ["h", "thr"], "output_type": "boolean", "expression": {"op": "gt", "args": [{"input": "h"}, {"input": "thr"}]}},
            {"name": "height_ratio", "inputs": ["h", "thr"], "output_type": "number", "expression": {"op": "div", "args": [{"input": "h"}, {"input": "thr"}]}},
        ],
        core_catalog=DEFAULT_OPERATION_CATALOG,
        registry=PHYSICAL_UNITS,
    )
    assert defs_cmp == []
    cat_cmp = build_default_operation_catalog().extend(proposed_operation_specs(ops_cmp))
    res_gt = cat_cmp.execute("taller_than", [ClaimNode("h", value=188, unit="cm"), ClaimNode("t", value=60, unit="in")], {}, prof)
    assert res_gt.ok and res_gt.value is True
    res_div = cat_cmp.execute("height_ratio", [ClaimNode("h", value=188, unit="cm"), ClaimNode("t", value=1, unit="in")], {}, prof)
    assert res_div.ok and abs(float(res_div.value) - (188 / 2.54)) < 1e-6


def test_proposed_operation_supports_bounded_let_in() -> None:
    from claimlayer.v4.operations import DEFAULT_OPERATION_CATALOG
    from claimlayer.v4.reconstruction import evaluate_expression, parse_proposed_operations
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    ops, defects = parse_proposed_operations(
        [{
            "name": "ibw_plus_ten",
            "inputs": ["h"],
            "output_type": "number",
            "expression": {
                "let": {
                    "ibw": {
                        "op": "add",
                        "args": [
                            {"const": 45.5},
                            {"op": "mul", "args": [{"const": 2.3}, {"op": "sub", "args": [{"input": "h"}, {"const": 60}]}]},
                        ],
                    }
                },
                "in": {"op": "add", "args": [{"var": "ibw"}, {"const": 10}]},
            },
        }],
        core_catalog=DEFAULT_OPERATION_CATALOG,
        registry=PHYSICAL_UNITS,
    )
    assert defects == []
    assert evaluate_expression(ops[0].expression, {"h": 70}) == 78.5


def test_capture_plan_assigns_missing_step_ids_while_rejecting_explicit_duplicates() -> None:
    from claimlayer.v4.context import build_context
    from claimlayer.v4.domain_profile import DomainProfile
    from claimlayer.v4.plan_synthesis import capture_plan
    from claimlayer.v4.premise_builder import build_premises
    from claimlayer.v4.task_interpretation import capture_task
    from claimlayer.v4.verification_core import verify_derivation
    from claimlayer.v4.vocabulary import PHYSICAL_UNITS

    profile = DomainProfile(profile_id="phys", unit_registry=PHYSICAL_UNITS)
    producer = {"component": "test", "version": "1"}
    ctx = build_context({"doc": "Height is 160 cm."}, "Height is 160 cm.")
    task = capture_task({"goals": [{"goal_id": "g1", "original_quote": "Height is 160 cm.", "subject": "doc", "predicate": "height", "value": 160, "unit": "cm"}]}, ctx, producer)
    prem = build_premises(
        [{"claim_id": "p1", "kind": "literal", "document_id": "doc", "quote": "Height is 160 cm.", "entity": "doc", "event": "Height", "predicate": "height", "value": 160, "unit": "cm"}],
        ctx,
        task,
        profile,
        producer,
    )

    plan_auto = capture_plan(
        {
            "plans": [{
                "goal_id": "g1",
                "conclusion_id": "c1",
                "missing_premises": [],
                "steps": [{
                    "operation": "identity",
                    "premises": ["p1"],
                    "conclusion_id": "c1",
                    "parameters": {},
                    "output": {"subject": "doc", "predicate": "height", "revision": "source", "scope": {}, "conditions": []},
                }],
            }]
        },
        task,
        prem,
        producer,
    )
    assert plan_auto.payload["goals"][0]["steps"][0]["step_id"] == "s1"
    ver_ok = verify_derivation(ctx, task, prem, plan_auto, profile=profile)
    assert ver_ok.payload["derivation_status"] == "valid"

    plan_dup = capture_plan(
        {
            "plans": [{
                "goal_id": "g1",
                "conclusion_id": "c2",
                "missing_premises": [],
                "steps": [
                    {"step_id": "s1", "operation": "identity", "premises": ["p1"], "conclusion_id": "c1", "parameters": {}, "output": {"subject": "doc", "predicate": "height", "revision": "source", "scope": {}, "conditions": []}},
                    {"step_id": "s1", "operation": "identity", "premises": ["c1"], "conclusion_id": "c2", "parameters": {}, "output": {"subject": "doc", "predicate": "height", "revision": "source", "scope": {}, "conditions": []}},
                ],
            }]
        },
        task,
        prem,
        producer,
    )
    ver_dup = verify_derivation(ctx, task, prem, plan_dup, profile=profile)
    assert ver_dup.payload["derivation_status"] == "invalid"
    assert any(i.get("code") == "INVALID_GRAPH" for i in ver_dup.payload["goals"][0]["issues"])
