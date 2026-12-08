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
    assert "event_block_header_correspondence" in res.checks_passed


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
    assert "satisfechas" in decide(ctx, None, v_sat).payload["human_summary"]

    v_con = VerificationReceipt.create(
        {"derivation_status": "valid", "goals": [{"formal_comparison": "contradicted"}]},
        producer={"component": "test"},
        parents=[ctx],
    )
    assert "contradicción formal" in decide(ctx, None, v_con).payload["human_summary"]
