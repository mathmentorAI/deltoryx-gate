# Deltoryx Gate: Contract, Integration & Capacity API

Single public contract `gate-layers-1`, package `deltoryx-gate` 4.0.0, active planner prompt `gate-layers-planner-38`.

## Python Usage

```python
import os
from claimlayer.v4 import build_derivation_planner_model, verify_claim

# Validated default: nvidia/nemotron-3.5-super-vl-120b-a12b,
# enable_thinking=True, max_tokens=32768, timeout=300.0, max_retries=2.
model = build_derivation_planner_model(os.environ["NVIDIA_API_KEY"])
result = verify_claim(
    {"doc_1": "Today is Friday and we met two days earlier."},
    "The meeting was on Wednesday.",
    model=model,
    min_confidence_lower=0.80,
    max_uncertainty_width=0.25,
    enforce_capacity=True,  # Default: preflight aborts cleanly if provider capacity envelope is insufficient
)

for goal in result.verification.payload["goals"]:
    print(goal["target"], goal["formal_comparison"], goal["conclusion"])
print(result.verification.payload["confidence_interval"])
print(result.decision.payload["human_summary"])
print(result.decision.payload["escalation_category"])
print(result.decision.payload["capacity_advisory"])
print(result.decision.payload)  # Informative; without ActionPolicy, authorizes nothing.
receipt = result.to_dict()
```

This call requests a fresh LLM derivation; it passes no hand-written graph and makes no claim that a given model will produce a valid plan.

You can also invoke the Capacity Envelope Advisor directly before dispatching live calls:

```python
from claimlayer.v4 import assess_capacity_envelope

advice = assess_capacity_envelope(
    corpus_chars=180_000,
    document_count=4,
    estimated_claims=6,
    max_source_chars=24_000,
    max_tokens=16_384,
    timeout_seconds=300.0,
    max_retries=1,
    concurrency=2,
    enable_thinking=True,
    reasoning_effort="low",
)
print(advice["status"], advice["advisories"], advice["remediation"])
```

## HTTP Request (`POST /api/v1/v4/claims/verify`)

```json
{
  "claim": "Original statement from deliverable or comment",
  "context": {"path": "src/example.ts", "reviewed_revision": "reviewed SHA", "completeness": "partial"},
  "sources": [
    {
      "document_id": "file_01",
      "text": "Complete delivered source text or excerpt",
      "path": "src/example.ts",
      "reviewed_revision": "reviewed SHA",
      "kind": "unified_diff",
      "completeness": "partial"
    }
  ],
  "unit_profile": "auto",
  "allow_degraded_capacity": false
}
```

`context`, metadata, `as_of`, and `allow_degraded_capacity` are optional (`allow_degraded_capacity` defaults to `false`, or follows server env `DELTORYX_ALLOW_DEGRADED_CAPACITY`). Consumers cannot supply graphs, rules, or action policies. When evaluating an authorization, `operation` contains `operation_id` and `payload`; it never overrides server policy.

Sources retain document identity and external revision metadata; line ranges proposed by the planner refer 1-indexed to the submitted `text`.

### Capacity & Configuration Endpoints

- **`GET /api/v1/v4/config`**: returns the non-secret active server planner configuration (`provider`, `model`, `max_tokens`, `timeout_seconds`, `max_retries`, `enable_thinking`, `reasoning_effort`, `structured_output`, `synthesis_mode`, `allow_degraded_capacity`, optional `repair_model`, and confidence thresholds) so clients can auto-negotiate limits without hardcoding provider defaults.
- **`POST /api/v1/v4/capacity/check`**: deterministic (zero LLM call) preflight capacity assessment accepting `corpus_chars`, `document_count`, `estimated_claims`, `max_source_chars`, `concurrency`, `model_context_window`, `http_timeout_seconds`, and optional overrides for `max_tokens`, `timeout_seconds`, `max_retries`, `enable_thinking`, `reasoning_effort` (falling back to active server settings when omitted). Returns `status` (`"ok"` | `"warning"` | `"insufficient"`), `advisories`, and formatted `remediation`.

## HTTP Response

The response separates `contract_version`, `context`, `task`, `premises`, `plan`, `verification`, `decision`, and `trace`. The HTTP API adds `receipt_id` and `created_at`. On an early capacity block or infrastructure failure, uncreated artifacts remain `null`.

- `task.payload.goals`: LLM-interpreted structured goals.
- `premises.payload.admitted` & `.rejected`: verified and rejected premises.
- `verification.payload.goals`: `derivation_status`, `formal_comparison`, conclusion, per-goal bounds, and recomputed steps.
- `verification.payload.confidence_interval`, `empirical_confidence_interval`, `calibrated_correctness_probability`, `calibration_status`: formal `[0, 1]` bounds plus optional 95% Wilson calibration.
- `verification.payload.evidence_checks` & `.source_issues`: independent checks against sources.
- `decision.payload`: `disposition` (`INFORM`, `PASS`, `RETRY`, `ESCALATE`), `escalation_category` (`insufficient_evidence`, `planner_defect`, `confidence_threshold`, `policy_requirement`, `capacity_limit`, `infrastructure_error`), `confidence_thresholds`, `authorized`, `scope`, `reasons`, `capacity_advisory`, `human_summary`, and `presentation` (`policy-3`).
- `trace.attempts`, `trace.status`, `trace.capacity_remediation`: raw proposals, repairs, failures, token/latency accounting, and capacity blocks (`status="capacity_blocked"`).

HTTP `200` means the request was processed (it may still return `ESCALATE` or `undetermined`). HTTP `422` signals invalid input. HTTP `503` signals unconfigured or unreachable infrastructure while still preserving a partial receipt when context could be constructed.

Custom planner adapters implement `plan(context=ContextBundle, catalog=..., domain_profile=..., repair_feedback=..., frozen_task=...) -> PlannerCallResult`. Adapters must report provider errors explicitly rather than falling back to cached or mocked responses.

## Explicit Action Policy

Default mode is informative. To evaluate an operational authorization in Python:

```python
from claimlayer.semantic.models import digest
from claimlayer.v4 import ActionPolicy, decision_is_current
from claimlayer.v4.context import build_context

context = build_context(sources, claim, context=metadata)
operation = {"operation_id": "app:operation", "payload": action_payload}
policy = ActionPolicy(
    policy_id="app-policy",
    version="1",
    operation_id=operation["operation_id"],
    payload_digest=digest(action_payload),
    context_digest=context.content_digest,
    accept_model_interpretation=True,
    pass_min_grade="B",
)
result = verify_claim(
    sources, claim, context=metadata, model=model, operation=operation, action_policy=policy
)
allowed = result.decision.payload["authorized"] and decision_is_current(
    result.decision, result.context, result.verification, operation, policy
)
```

For HTTP deployments, set `DELTORYX_ACTION_POLICY_FILE` to an application-owned JSON file containing the same `ActionPolicy` fields.

## CLI (`deltoryx-gate`)

### 1. `deltoryx-gate verify-claim`

```bash
export NVIDIA_API_KEY='configure-outside-receipts'
deltoryx-gate verify-claim \
  --source 'doc_1=Source text' \
  --claim 'Claim to verify' \
  --min-confidence-lower 0.80 \
  --max-uncertainty-width 0.25
```

Defaults: `nvidia/nemotron-3.5-super-vl-120b-a12b`, `--enable-thinking`, `--max-tokens 32768`, `--timeout 300`, `--max-retries 2`, strict `json_schema` output (`--no-structured-output` uses `json_object`), and `enforce_capacity=True` (`--allow-degraded-capacity` bypasses preflight blocking).

Additional options: `--base-url`, `--api-key-env`, `--reasoning-effort low|medium|high`, `--as-of`, `--unit-profile auto|standard|es`, `--synthesis-mode single|decomposed`, `--repair-model`, `--repair-base-url`, `--repair-api-key-env`, `--repair-enable-thinking`/`--no-repair-enable-thinking`, `--repair-reasoning-effort`, `--repair-synthesis-mode`, `--allow-fresh-task-on-escalation`, `--sources-json`, `--source-file`, `--out`.

Exit codes: `0` for `INFORM` or `PASS`, `2` for `RETRY`, `3` for `ESCALATE` or missing inputs/credentials. Exit code `0` in informative mode authorizes no actions; always inspect `decision.payload.authorized`.

### 2. `deltoryx-gate check-capacity`

Deterministic workload/limit check (no LLM calls):

```bash
deltoryx-gate check-capacity \
  --source-file offering_memorandum.txt \
  --source-file indenture.txt \
  --estimated-claims 6 \
  --max-source-chars 24000 \
  --max-tokens 32768 \
  --timeout 300 \
  --strict
```

Flags: `--corpus-chars`, `--document-count`, `--source-file`, `--estimated-claims`, `--max-source-chars`, `--max-tokens`, `--timeout`, `--http-timeout`, `--max-retries`, `--concurrency`, `--enable-thinking`/`--no-enable-thinking`, `--reasoning-effort`, `--model-context-window`, `--strict` (exits `2` when status is `insufficient`).

### 3. `deltoryx-gate doctor`

Validates BYOK environment configuration, optional live HTTP connectivity + `json_schema` probe, and capacity fit:

```bash
deltoryx-gate doctor --offline --corpus-chars 222851 --max-tokens 16384
deltoryx-gate doctor --json
```

Flags: `--base-url`, `--model`, `--api-key-env`, `--timeout`, `--max-tokens`, `--max-retries`, `--enable-thinking`/`--no-enable-thinking`, `--reasoning-effort`, `--corpus-chars`, `--max-source-chars`, `--offline`, `--json`. Exits `0` on `ok`/`warning`, `1` on `error`.

## HTTP Service Configuration & Persistence

The HTTP service is not distributed in this repository. Use the Python API or the CLI. This section documents the contract of existing deployments.

Environment variables:

- **Primary planner**: `DELTORYX_PLANNER_API_KEY_ENV`, `DELTORYX_PLANNER_BASE_URL`, `DELTORYX_PLANNER_MODEL`, `DELTORYX_PLANNER_TIMEOUT`, `DELTORYX_PLANNER_MAX_TOKENS`, `DELTORYX_PLANNER_ENABLE_THINKING`, `DELTORYX_PLANNER_REASONING_EFFORT`, `DELTORYX_PLANNER_MAX_RETRIES`, `DELTORYX_PLANNER_SYNTHESIS_MODE`, `DELTORYX_PLANNER_STRUCTURED_OUTPUT`, `DELTORYX_ALLOW_DEGRADED_CAPACITY`.
- **Optional repair planner**: `DELTORYX_REPAIR_MODEL`, `DELTORYX_REPAIR_BASE_URL`, `DELTORYX_REPAIR_API_KEY_ENV`, `DELTORYX_REPAIR_TIMEOUT`, `DELTORYX_REPAIR_MAX_TOKENS`, `DELTORYX_REPAIR_ENABLE_THINKING`, `DELTORYX_REPAIR_REASONING_EFFORT`, `DELTORYX_REPAIR_SYNTHESIS_MODE`, `DELTORYX_ALLOW_FRESH_TASK_ON_ESCALATION`.
- **Escalation & action policy**: `DELTORYX_MIN_CONFIDENCE_LOWER`, `DELTORYX_MAX_UNCERTAINTY_WIDTH`, `DELTORYX_ACTION_POLICY_FILE`.

SQLite persistence (`CLAIMLAYER_AUDIT_DB`, default `.build/gate_audit.db`) stores exclusively `gate-layers-1` receipts in `gate_receipts`. Inspection routes: `GET /api/v1/v4/receipts`, `GET /api/v1/v4/receipts/{receipt_id}`, `GET /api/v1/v4/telemetry`, and `GET /health`. Receipts store submitted sources and raw planner responses; credentials and authorization headers are never persisted.

### Planner 16 receipt additions

Inspect `premises.payload.admitted[].value_provenance` and `unit_provenance`, `decision.payload.unit_interpretations` and, on incremental repairs, `trace.attempts[].merged_proposal`. The unmodified provider proposal remains in `raw_proposal`. See [the architecture](gate_layers_architecture.md#planner-16-evidence-and-repair-contract) for semantics.

### Planner 17 receipts

A shared trailing unit has `unit_provenance=shared`, its cited `shared_unit_span` and a `unit_shared_by_model` assumption. Expression patches use the existing `proposed_operations` array. Failed parsing preserves usage and response model when available in provider diagnostics.

### Planner 18 goal receipts

Read verification.payload.goals[].proof for the root, backward_edges, operand_leaves, rule_leaves, unresolved references, hypotheses, declared assumptions, forward_steps and open_obligations when reconstruction was reached. Resolve leaf IDs through evidence_checks. The per-goal proof_verdict is supported, refuted, conditional_supported, conditional_refuted, undetermined for open evidence or unverified for a proof failure. The original formal_comparison and grade retain their existing meanings. The decision lists proof_verdicts and never treats hypotheses as discharged. Inspect escalation_category when no goals were obtained.

## Planner 24 precision and answer resolution

Arithmetic and conversions carry bounded rational values between steps. The input boundary is the decimal representation of an admitted value or registered factor. A verified step can expose details.exact_ratio and a conclusion can expose exact_ratio in its reported unit. Decimal display can use a string with 34 significant digits. The ratio survives repeating decimal conversions. A calendar offset must still be a whole number of days. Fractional days are never snapped to integers.

The model can group literal readings of one observation via measurement_group. Gate checks the source spans, units and overlap of intervals implied by the last displayed digit, assuming rounding to nearest with ties away from zero. The same assumption drives goals[].precision for an unambiguous asserted number. Compatibility is diagnostic only. It does not certify measurement uncertainty, semantic co-reference or equality, and does not change policy thresholds.

Read decision.payload.answer_resolution together with objective_progress. A disputed answer can include a separate candidate with grade, assumptions and reproduced flag. Reproduction requires a new proof and successful cross-turn checks. A candidate always needs review, never changes the scored solver response and does not authorize an action. Invalid or disputed semantic mappings do not produce candidates.

## Named proof compilation and review

The built-in planner emits named-proof-1. The model names source facts, provides evidence and groups steps under each goal. Use build_named_schema for the wire contract. The existing build_derivation_plan_schema describes internal artifacts. Single-stage synthesis produces the whole representation. Decomposed synthesis extracts named facts and goals first, then supplies one path per goal in order.

Each step uses an operation with ordered arguments or a formula with its output unit and rule_sources. The parser lowers arithmetic, comparisons, quantity literals and allowlisted functions to the closed expression language without executing code. The compiler infers unique formula inputs in traversal order. Source names are global and step names local to a goal. Gate generates stable internal identifiers within each proposal, checks references and topologically sorts the graph. The unique unconsumed result is the conclusion. Missing evidence can leave a goal open. Cycles, collisions and multiple roots require repair.

The trace retains raw_proposal, the compilation map, merged_proposal for patches and the compiled artifacts when available. Repair replaces complete named objects and repeats verification. A successful compilation does not certify the rule interpretation or the result.


The Python verify_claim entry point accepts an optional objective dictionary with question and value_type (number, date, boolean, text, weekday or structured). Supply response_kind as answer or abstention. For a revision, pass the preceding live GateResult as previous_result with the same objective, sources, metadata, as_of and unit registry. Keep this chain in the calling application. A new call without the preceding result starts a separate chain. The pilot uses this Python interface. Stateless HTTP and CLI calls do not retain session history.

The context links the preceding decision by digest. Each new claim is planned and verified afresh. Only the question, response kind and obligation descriptions are included in planner reminders. Source facts cited in the correction request remain subject to fresh checks. The reviewer identifies answer goals and proposes links. Gate checks the requested value kind, source spans for prior witnesses, membership of gap evidence in the active proof and consistency with prior derived values and qualifiers. A mismatch or missing link leaves the obligation open. A different valid derivation can therefore require human review. Field equivalence and whether evidence is relevant to a gap remain model judgments.

Read decision.payload.objective_progress alongside the formal comparison. A refuted or incomplete answer can still identify a real discrepancy. An abstention keeps the original objective open. A formally satisfied revision with unresolved obligations escalates as objective_unresolved. The pilot scores the solver response unchanged.


- A final is_present step on a positive literal measures present:<field> for the same entity, scope, revision and conditions. An absence assertion uses false with positive polarity. Missing evidence leaves the question open. Free-text mapping to the field still requires semantic interpretation.
- Local let bindings are simultaneous. The compiler orders them by dependencies within lexical scopes and rejects cycles. Use fresh names for references to outer bindings.
- The decision records response_status and discrepancies independently of action authorization. The pilot asks for one source-based reconciliation. A refuted second answer is marked hold_refuted_revision for human review and remains the scored solver response. The recomputation is never substituted automatically.
- `decision.payload.assurance` states what can be claimed about the whole result. A result is a chain of links: source, reading, rule, completeness, calculation and comparison. Each item has one level: `demonstrated` (Gate checked it), `cited` (the model declares it and points to text found in the source), `inferred` (the model's own deduction or assumption, or no rule cited), `unconfirmed` (the model found no mention of it in the documents) or `open` (nothing settles it). The weakest item sets the level of the result. There is no other rule and no exception for a kind of defect. `decided_by` lists the items that set the level and `pending` lists every item that is neither demonstrated nor cited.
- `response_status` is that level. It is `refuted` only when everything except the answer is `demonstrated`. If Gate reaches another value through a formula or a reading that the model supplied, the comparison is `open` with reason `disagreement`: Gate reports both values and sides with neither. The formal comparison stays in `goals[].formal_comparison` and `discrepancies`.
- Whether documents are complete is a question for a person. It has two sides. A rule can ask for a datum that the documents do not mention: that reading is `unconfirmed`. A document can state a fact that no rule covers: the review returns it in `unused`. If the model knows that this kind of quantity normally depends on it, its status is `rule_missing` and the completeness link is `open`. Otherwise the fact is only shown. Gate checks that the account exists and that every quote is real. It does not judge whether a fact matters.
- Whose value a sentence states is the model's reading. The proposal declares in `subjects` every person, object or period that the documents give values for. Gate compares the declared owner of each value with that list. It does not guess names from capital letters. If the sentence that holds the value names another declared subject and not the owner, Gate rejects the premise. If another declared subject is the last one named before the value, the reading is `inferred` with reason `owner_unclear`. Otherwise it is `cited`. `event_unclear` works in the same way for the moment or event of a value and never rejects a premise.
- The scale of a number is part of the datum. A table in millions writes 772 in the cell and `in millions` in the heading. The proposal gives the number as written in `value`, the multiplier in `scale_factor` and the exact words that state it in `scale_quote`. Gate checks that the number is written in the cited text, that the factor is a power of ten and that the words are in the same document. Then it multiplies. What the words mean, and that they govern this number, is the model's reading, so the level is `cited` with reason `scale_read_by_model`. The review receives the factor and the words and can answer `other_value`. A goal uses the same fields for the scale that the answer states, and Gate compares rounding at that scale. If the value of a goal is the written number times a power of ten that the answer does not state, the reading is `inferred` with reason `scale_undeclared`.
- If the answer states no scale and the formula removes the declared scale again, the result has the item `scale_undeclared` at level `inferred`, with the scale of the source in `left_out`. Gate follows the joint effect of the numbers that the formulas multiply and divide by, across all steps.
- If the words in `scale_quote` are words that the number reader of Gate understands, they cannot mean another multiplier. The error is `SCALE_WORDS_DISAGREE`.
- A bare number in the answer can take the scale and the unit of a source: `scale_quote` then quotes the source. The result has the item `scale_undeclared`, because the answer does not state them. An answer with a word after the number cannot take another scale.
- If the unit of a number is in a heading, a note or another cell, the proposal quotes the words in `unit_quote`. If the unit registry recognizes the unit in those words, the provenance is `quoted` and the item is `unit_read_by_model` at level `cited`. Otherwise the unit stays `unit_inferred` and the item shows the words. That the words govern this number is the model's reading, which the review checks.
- If the answer does not state the unit that the proposal declares for it, or states another one, the result has the item `unit_undeclared` at level `inferred`.
- If the answer writes a unit or a scale and the proposal declares neither, the result has the item `unit_left_out` at level `inferred`.
- If the answer states one currency and the sources give another, the comparison has the item `different_currency` at level `open`. The result shows both amounts. It is not a contradiction, because an exchange rate could relate them.
- If a derivation adds data, the review gets one more ID in `account_ids`, the goal ID followed by `:parts`. It asks whether the sources list another part of the same whole that the derivation leaves out. The answer `incomplete` needs an exact quote and gives the item `parts_missing` at level `open`. Words such as total or average in the claim decide nothing.
- A level minus a level can be declared as a change, such as percent minus percent in percentage points. A level plus or minus a change is a level. `a / b * 100` with the unit percent is the percentage, and it is not scaled again.
- A reading with `boolean_basis` `not_mentioned` is `absent_by_rule` (`cited`) if `default_rule_id` names a quoted rule that says how to treat what the sources do not mention. The rule that uses the datum cannot be that rule. Without one, the item stays `not_mentioned` (`unconfirmed`). If the source says that something was not examined or is unknown, the reading is `not_examined` (`unconfirmed`), and no such rule covers it.
- Gate asks only about what can change the answer. For a yes/no reading that no source settles, and for another value with its number and unit in the quoted passage, Gate repeats the verification with that value, alone and together with the other doubts of this kind. If the answer stays the same, the item is `same_answer` (`demonstrated`) and nobody has to confirm it. If Gate cannot repeat it, it asks.
- **A doubt that no derivation can settle.** When the sources leave a datum open, such as an ambiguous finding or a measurement under other conditions, the calculation stands and that datum is one question for the person (`unsettled`). It is not asked if the opposite yes/no reading gives the same answer. An objection of the review that the model does not resolve (`objection`), or a datum that the derivation does not have (`input_missing`), is shown with the calculation at the level `open`: nobody can confirm it away, `claim_assessment` is `review_required`, and the command line returns 3. A review that cannot be read, or any of these with an action policy, still escalates.
- A number that stands alone between parentheses can be negative. The text does not say it, so the sign is the model's reading. A negative value is accepted and recorded as `sign_read_by_model` (`cited`). A positive value is accepted with the item `sign_unclear` (`inferred`), which a person can confirm.
- An assumption that the model declares for the whole proposal is an item of the chain, like an assumption declared for one step.
- The review answers for every datum it used, not only for the facts it left out. `account` has exactly one entry for each ID in `account_ids`: the facts and the questions. The status is `settled`, `other_value` (another passage gives another value for the same datum, even if the model is sure that the value in use is the right one), `rule_missing` (the established method limits or changes this step and the sources do not say so) or `incomplete`. `other_value` makes the reading `inferred`. `rule_missing` and `incomplete` leave the completeness link `open`. Every status except `settled` must quote a source. Gate checks that the account is complete and that the quotes are real. The answer to each question is the model's.
- Each entry in `unused` states a fact before a judgement. `other_value_of` holds the ID of the datum for which the passage gives another value, or an empty string. `status` says whether the passage matters. If `other_value_of` is set, the reading of that datum is `inferred` whatever `status` says: the sources give two values and the model chose one. Two values belong to different data only when the sources state another subject, moment or property.
- `assurance.not_examined` lists the links that Gate does not check. `completeness` means Gate does not know whether the documents lack a rule or an important fact. The report and card always say so.
- The MCP report adds the source link: `demonstrated` when the server read the file, `cited` when the text was supplied in the call.
- `deltoryx_confirm(run, codes)` records what a person confirms, one item at a time. The card shows a checkbox for each absent datum and each deduction of the model that a person can settle. There is no control to confirm everything. The server creates one code per item and sends the codes only in `_meta`, which the card reads and the model does not receive. The button writes the user's message with the codes of the ticked items. An item that is confirmed becomes `cited`, never `demonstrated`. A missing rule, an incomplete formula or a different result cannot be confirmed. The confirmation is saved as `confirmation.json` next to the receipt. The Gate result does not change. Clients without the card cannot confirm.


The source_rule_review_v11 projection omits original claims, goal values, polarity, comparison results, free-form operation descriptions and coverage spans. It keeps sources, admitted facts, goal signatures, conditions, executable expressions and applicability checks. Trace review entries record the projection digest. Objections require a category and exact source quotation. Invalid review output enters the repair budget and unresolved concerns escalate. This checks citation presence only. Meaning remains model-dependent. A model may repeat an answer in a free-text label or in a constant. The reviewer cannot detect a missing goal from the original sentence. Inspect claim coverage separately.

1. The planner names missing evidence with a description. Compatible predicate and field labels are retained. The verifier checks cited premises even when absent from operands.
2. Steps declare an applicability array. Each guard binds a cited fact_id to an operator (eq, ne, gt, ge, lt, le), value and matching unit. A checked selector contributes to the result grade. Use an empty array for unconditional rules or branches evaluated inside the expression.
3. The built-in planner sends eligible proposals to the same model for a source and rule review. A review can request repair within the existing budget. Unresolved objections block automatic action. Review cannot certify semantic correctness or replace formal checks. Missing selectors can escape both model calls.

Inspect trace.attempts[].review for responses and usage. Attempt usage includes review. Trace calls include reviews, while retries count repeated synthesis attempts. The decision payload distinguishes semantic_review and claim_assessment from formal comparison.

### Repair continuity

Each named synthesis attempt records `validation_state`. The proposed digest identifies the compiler input (effective, merged or raw proposal in that order). The validated snapshot contains captured goal signatures, literal or quote bindings independently checked by the core, and rule links from verified steps. Rejected codes refer to the full issues in the same attempt. An uncaptured task cannot supply defaults. Semantic objections invalidate the snapshot. Capturing a signature establishes its structure, not the truth of the assertion.

Only the snapshot can supply missing fields. An observation must keep its identity to inherit a source anchor or unit. A patch explicitly names reusable source facts in `reuse_facts` and supplies all goals again. Computations, assumptions, inferred units and gaps require fresh submission. Validated rule links must be resubmitted or explicitly reinterpreted. The receiver checks the whole candidate again. `repair_contract.base_digest` identifies the snapshot, and `candidate_digest` identifies the resulting proposal. A malformed attempt cannot replace the last checked snapshot. A fresh escalation starts without inheritance. Cross-turn objective links are independent of these attempt-local checks.

### Reproduced conclusions

Use `verify_claim` with an objective (question and value_type), response_kind="answer", and the preceding live GateResult as previous_result when checking the revised assertion. Each verification builds a fresh plan from the sources. The publication check runs in the decision layer after verification. The planner and semantic reviewer receive no prior calculated answer.

Read `decision.payload.gate_conclusion` for the separately attributed Gate answer. A null result is explained by `conclusion_check`. A `gate-conclusion-1` record requires two consecutive linked, fully covered, single-goal formal refutations without semantic objections, identical positive factual scope and repeated submitted value, an exact matching derived value after registered unit conversion, and rechecked prior obligations. Rounding-only compatibility, incomplete proofs, a changed predicate, or unresolved links withhold publication. Numeric equality uses recorded rational values where available.

The record includes both verification digests, evidence spans, executed steps, the weakest grade and combined assumptions. Follow each digest to the corresponding verification receipt and its parent plan for full expressions and parameters. The digest covers the canonical record excluding its own digest field. This is a consistency check, not a signature. Reproducibility is conditional on the sources and model interpretation. The original confidence interval remains about the submitted claim. The Gate answer requires review, grants no action permission, and leaves the submitted answer and its score intact.

### Measurement availability and exact equivalence

Use a unit-neutral field name X for a Boolean presence goal. Set predicate to `present:X`, goal unit to null and optional `requested_unit` to the required measurement unit. Cite a positive literal with predicate X, matching subject, revision, scope and conditions, in its original unit. Apply `is_present` directly to that literal. The reviewer checks that the observation describes the requested field and event. A matching dimension alone cannot identify the observation.

Read `verification.payload.goals[].availability` for the status. A grounded literal with no requested unit yields `present`. Verified measurements yield `present_equivalent` for a factor of one and `present_convertible` otherwise. The record includes source ID, observed value and unit, requested unit, exact factor, exact ratio and displayed result. Inferred units do not establish a requested conversion. A missing witness leaves an unresolved obligation. An invalid mapping is unverified. Check the semantic review and decision before using any witness.

Publication compares registered numeric quantities in one dimension using exact rational factors. Both original labels stay in the proofs. Unregistered units, different dimensions, and one-sided units fail closed. The physical registry separates mmol/L from mEq/L. For context-dependent conversions, cite the source rule with its applicability and express the numeric relationship as a typed formula. Such rules never become global aliases.

### Semantic identity

The model can declare a stable, unit-neutral `concept` on observations and goals. Gate generates `semantic_id` from the concept, entity, event, revision mode, scope, conditions and relational qualifiers. It excludes local names, predicates, units, readings and source spans. The identifier denotes a property within the current context. It neither equates two readings nor certifies the model's interpretation. Never supply an internal identifier in a proposal. Rule quotes do not act as observations.

For a Boolean presence goal use `present:<label>`, a matching concept, optional requested_unit and a `witness` containing the local name of one literal. Leave steps and missing empty. Gate compiles the reference to is_present and checks binding, polarity, scope and conversion. Without an explicit concept the exact predicate contract still applies. Unknown or conflicting references fail closed. Never infer identity by stripping units from text.

Validated source anchors may follow a renamed literal only when the property, document, value, unit, polarity and revision are unchanged and the match is unique. Rebinding and verification remain mandatory. Cross-turn witness links require a fresh source check, exact equivalent values and the same document revision. Explicitly matched properties can appear in different spans. The semantic reviewer receives the concepts, events and original labels to check the mapping.

### Planner 33

A refuted absence claim may carry `decision.payload.prior_answer_for_review`. It links a single earlier calculation and the current presence witness under the same objective and sources. It never satisfies the original objective, changes authorization or counts as a reproduced `gate_conclusion`. Inspect the grade, assumptions and pending checks before using it.

Mixed sums and differences use exact registered scale factors, recorded under `details.exact_conversions`. An additive root uses the declared unit when present. Nested sums use the first operand's unit. Unconditional quoted quantities may be embedded in dependent formulas. The compiler records their consumers in `bound_quantities` and transfers every citation. Repeated checks on the same fact count once in a conjunction certificate. Each original check still executes.

### Planner 34

With a bound objective, repeat the original claim using a fresh `verify_claim` call linked through `previous_result`. The current `decision.payload.objective_resolution` is separate from the solver response. It can return a reproduced calculation after two matching complete proofs with rechecked obligations, an evidence gap when both reviews cite the same missing concept in the same source, or an unresolved result. An evidence gap leaves the objective open. It does not prove absence. No resolution authorizes an action.

A presence witness may preserve a previous calculation for inspection even under partial coverage. Its coverage and lack of sufficiency are explicit. A malformed review permits one review retry on the same input. The original response stays in `rejected_reviews`. Objections and provider failures are never treated as formatting errors.

### Planner 35

For a bound objective, a refuted absence claim and an unanswered question have different proof obligations. Repeated reviews citing the same other missing requirement can justify abstention. When the decision instead requests `next_action=derive_question`, use the original question verbatim with `response_kind=question` and the same objective and sources. A single refuted absence or a failed planning attempt can trigger this search. Make a fresh linked pair of calls, using the repeat result as the parent of the first call. The continuation cannot recursively trigger another search. Check the objective key before using the resolution. A question has a null asserted value. Its receipt uses `formal_comparison=not_evaluated` and can record `proof_verdict=derived`. No claim has been accepted and no action is authorized.

The compiler expands bounded integer powers of named inputs. Registered product and quotient labels with known components use an exact rational factor. Opaque components retain the interpreted treatment. The review identifies static selectors and the verifier checks them against executed guards. The model remains responsible for identifying which branches exist. The independent resolution can publish the exact reproduced value even when the submitted decimal is compatible with rounding. The original comparison remains unchanged.

### Conditional proof metadata

For formula steps, selector_source is an optional observation name on a computed selector. Use a separate applicability guard on the consuming rule to retain the literal source threshold. The compiled step links to the source fact ID. In exact-expression-3, operation_certificate.decisions records the executed branches and selector_nonzero retains local domain checks. A reproduced conclusion can expose branch_proofs, equivalence_scope and interpretations. In source_rule_review_v16 each interpreted unitless text fact receives a fact_id, a verbatim quote and a reason. The source-side assessment remains conditional on model interpretation.

### Reading a conditional certificate

1. Inspect `verification.payload.goals[].operation_certificate` for each goal. When present, `decisions` records executed choices and `selector_nonzero` retains domain restrictions. A missing decision gives no evidence that a branch was tested. Check `verification.payload.interpretations` for source wording and reasons.
2. Keep the same objective and sources and supply the prior result as `previous_result` for a fresh derivation. Check `decision.payload.objective_progress.status`. A satisfied comparison can still leave an obligation open.
3. Inspect `decision.payload.objective_resolution.certificate` when offered. For a reproduced conditional result, look for `status=demonstrated_and_reproduced`, the two `branch_proofs` and `equivalence_scope=executed_branches_under_verified_conditions`. Compare the objective, answer and assumptions with the request. A selector alignment or contextual corroboration caps the grade at E.

The certificate is for review. It preserves the submitted answer and carries `review_required=true`, `automatically_substituted=false` and `authorized=false`. See [how conditions are checked](gate_layers_architecture.md#planner-38-conditional-certificates).
