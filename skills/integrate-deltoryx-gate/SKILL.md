---
name: integrate-deltoryx-gate
description: Integrate Deltoryx Gate 4.0.0 (`claimlayer.v4.planner.verify_claim` / `deltoryx-gate` CLI) into a Python codebase or agent workflow with BYOK OpenAI-compatible providers and fail-fast capacity checks. Use whenever a developer or coding agent asks to embed claim verification, configure `check-capacity` or `doctor`, or enforce `ActionPolicy` gating.
---

# Integrate Deltoryx Gate (`claim-layer` / `deltoryx-gate` 4.0.0)

Use this skill when embedding **Deltoryx Gate 4.0.0** (`gate-layers-1`, prompt `gate-layers-planner-38`) directly into Python code or CLI workflows.

> If you need the HTTP verification server (`POST /api/v1/v4/claims/verify`, `POST /api/v1/v4/capacity/check`, `GET /api/v1/v4/config`) or an off-surface `Stop` completion hook for `google-research/harness2` / Claude Code / Codex, also clone and configure the platform wrapper repo: `https://github.com/mathmentorAI/deltoryx-platform-v1` (see its `docs/quickstart-integration.md` and `skills/integrate-deltoryx-gate/SKILL.md`).

## Non-Negotiable Safety & Architecture Rules

1. **Never place API keys inside repository files or agent-editable workspaces.** Read keys strictly from environment variables (default `NVIDIA_API_KEY`, or pass `api_key_env` / `--api-key-env` for BYOK OpenAI, Gemini, OpenRouter, or vLLM endpoints).
2. **Never invent static-rule fallbacks, cached planner responses, or mock verdicts.** Every real claim check must go through `verify_claim(..., model=...)` with a live LLM planner.
3. **Never treat `INFORM` or exit code `0` as action authorization.** Without an explicit `ActionPolicy`, `verify_claim` returns `INFORM` (`authorized=False`). Downstream actions MUST check BOTH `result.decision.payload["authorized"] is True` and `decision_is_current(...)`.
4. **Preflight before burning tokens.** Run `deltoryx-gate doctor --offline` and `deltoryx-gate check-capacity --strict` (or `assess_capacity_envelope(...)` in Python) against realistic corpus byte counts first.
5. **Do not silently bypass `capacity_blocked` or `capacity_limit`.** Only use `--allow-degraded-capacity` / `enforce_capacity=False` when the user explicitly accepts truncated excerpts or higher defect risk; otherwise increase `max_tokens`, `max_source_chars`, or `timeout`, or switch to a higher-capacity model.

## Step 1: Install & Validate Environment

```bash
python -m pip install -e '.[dev]'
export NVIDIA_API_KEY='your-key'  # or your BYOK key env var
deltoryx-gate doctor --offline --corpus-chars 60000 --max-tokens 32768
```

When live credentials are available, verify connectivity and `json_schema` support:

```bash
deltoryx-gate doctor --base-url https://integrate.api.nvidia.com/v1 \
  --model nvidia/nemotron-3.5-super-vl-120b-a12b \
  --api-key-env NVIDIA_API_KEY
```

If the target OpenAI-compatible provider rejects strict `json_schema` response formatting, pass `structured_output=False` in Python (`--no-structured-output` in CLI).

## Step 2: Check Corpus Capacity Before Wiring Live Traffic

```bash
deltoryx-gate check-capacity \
  --source-file path/to/source_a.txt \
  --source-file path/to/source_b.txt \
  --estimated-claims 6 \
  --max-source-chars 24000 \
  --max-tokens 32768 \
  --timeout 300 \
  --strict
```

Critical thresholds in `claimlayer.v4.capacity.assess_capacity_envelope`:
- Corpus coverage `< 35%` (`max_source_chars / corpus_chars < 0.35`) returns `status="insufficient"`.
- `enable_thinking=True` with `corpus_chars >= 12,000` and `max_tokens <= 16,384` (or `max_tokens < 8,192`) returns `status="insufficient"` (recommended: `32768`).
- `http_timeout < timeout * (max_retries + 1)` flags `CLIENT_HTTP_TIMEOUT_BELOW_RETRY_BUDGET`.

## Step 3: Wire Python SDK (`claimlayer.v4`)

```python
import os
from claimlayer.semantic.models import digest
from claimlayer.v4 import (
    ActionPolicy,
    assess_capacity_envelope,
    build_derivation_planner_model,
    decision_is_current,
    verify_claim,
)
from claimlayer.v4.context import build_context

sources = {"doc_1": "Source document text..."}
claim = "Claim to verify..."

# 1. Optional explicit preflight check for custom routing/UI warnings
cap = assess_capacity_envelope(
    corpus_chars=sum(len(v) for v in sources.values()),
    document_count=len(sources),
    max_tokens=32768,
    timeout_seconds=300.0,
)
if cap["status"] == "insufficient":
    raise RuntimeError(cap["remediation"])

# 2. Construct BYOK planner (works with any OpenAI-compatible endpoint)
model = build_derivation_planner_model(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://api.openai.com/v1",
    model="gpt-4.1",
    max_tokens=32768,
    timeout=300.0,
    enable_thinking=True,
)

# 3. Verify claim (enforce_capacity=True by default blocks degraded envelopes cleanly)
result = verify_claim(sources, claim, model=model, enforce_capacity=True)
decision = result.decision.payload
print(decision["disposition"], decision["escalation_category"], decision["human_summary"])

# 4. Optional linked verification chain across turns (keeps objective & prior obligations aligned)
# Pass `objective={"question": "...", "value_type": "number"}`, `response_kind` in ("answer", "abstention", "question"),
# `previous_result=prior_result`, and `unit_profile="physical"` when checking a revision or independent re-derivation.
# Inspect `decision["objective_progress"]` and `decision.get("gate_conclusion")` (review-only; never auto-substitute).

# 5. Only authorize downstream actions with an application-owned ActionPolicy
context = build_context(sources, claim)
op_payload = {"action": "publish_report"}
operation = {"operation_id": "app:publish", "payload": op_payload}
policy = ActionPolicy(
    policy_id="app-publish-policy",
    version="1",
    operation_id=operation["operation_id"],
    payload_digest=digest(op_payload),
    context_digest=context.content_digest,
    accept_model_interpretation=True,
    pass_min_grade="B",
)
gated = verify_claim(sources, claim, model=model, operation=operation, action_policy=policy)
is_allowed = bool(gated.decision.payload["authorized"]) and decision_is_current(
    gated.decision, gated.context, gated.verification, operation, policy
)
```

## Verification Checklist

1. `pytest -q tests/` passes offline.
2. `deltoryx-gate doctor --offline` exits `0`.
3. `deltoryx-gate check-capacity --strict` matches target corpus size without `status="insufficient"`.
4. Integration checks `decision["authorized"]`, `decision["escalation_category"]`, and `decision["human_summary"]` explicitly instead of treating `INFORM` or exit `0` as approval.
5. Reference benchmark (80 unseen MedCalc-Bench v1.2 cases on `a8f7bee` / `57cae52`, `gate-layers-planner-38`): https://github.com/mathmentorAI/deltoryx-platform-v1/blob/main/docs/medcalc-bench-evaluation.md (`76/80` Arm C / `76/77` source-complete, `20/20` safety controls, `56/80` vs `38/80` Arm B/A).
