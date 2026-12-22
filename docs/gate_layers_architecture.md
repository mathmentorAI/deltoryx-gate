# Deltoryx Gate: Six-Layer Architecture

Status: implemented on the public v4 pipeline; last updated December 15, 2026. Contract `gate-layers-1`. This is the sole product implementation available. Evaluation evidence and its limitations are published per run, separated from deterministic engineering checks.

The LLM is responsible for interpreting the claim, reading sources semantically, and synthesizing an explicit case-specific derivation. The deterministic core is responsible for source references, formal contracts, and executing that derivation. The host application is responsible for deciding which actions to permit under those guarantees.

A formally valid derivation can still answer the wrong question. The receipt records what was interpreted and what was checked; formal execution never certifies that the model interpreted the original prompt faithfully.

## Implemented Pipeline

```mermaid
flowchart TD
    A[Request & sources] --> B[1. Context & provenance]
    B --> P[Preflight capacity envelope check]
    P -- Sufficient or degraded allowed --> C[2. Task interpretation · LLM]
    P -- Insufficient & enforce_capacity --> X[Early ESCALATE: capacity_blocked]
    C --> D[3. Evidence & premises]
    D --> E[4. Derivation synthesis · LLM]
    E --> F[5. Deterministic verification]
    F --> G[6. Policy & presentation]
    F -. Repair feedback .-> E
    E -- Output truncated --> Z[Early ESCALATE: capacity_limit]
    G --> H[Informative receipt or explicit policy decision]
```

All layers live in the same library — they are not separate microservices or autonomous subagents. A single planner call yields task, premises, and plans (or two calls under `synthesis_mode='decomposed'`). By default the orchestrator allows up to two repair retries (`max_retries=2`, configurable in `[0, 5]`, with optional escalated `repair_model` / `repair_synthesis_mode`) and preserves every raw attempt, including defective and truncated ones.

| Layer | Module(s) | Artifact | Guarantee & Responsibility |
| --- | --- | --- | --- |
| 1. Context | `context.py` | `ContextBundle` | Preserves original claim, source texts, hashes, external revisions, file paths, and available coordinates. Does not guarantee corpus completeness or external truth. |
| 2. Interpretation | `task_interpretation.py` | `TaskSpec` | Captures structured goals (`subject`, `predicate`, `value`, `polarity`, `revision`, `conditions`, `scope`) and computes mechanical `claim_coverage` — treating pure location spans already represented in `goal.scope` as covered. Semantic equivalence remains attributed to the LLM. |
| 3. Premises | `premise_builder.py`, `premise_grounding.py` | `PremiseSet` | Distinguishes `quote`, `diff_presence`, `literal`, and `interpreted`, re-checks references, separates own-source tokens from other documents (*anti-entity-swap*), and inherits colon-terminated block headers (`event_source_overlap`). |
| 4. Synthesis | `plan_synthesis.py` | `DerivationPlan` | The LLM links premises and operations per goal under prompt **`gate-layers-planner-38`**, declaring missing premises (`conclusion_id=null`) and runtime `proposed_operations`. Composition relevance belongs to the model. |
| 5. Core | `verification_core.py`, `_formal_utils.py`, `confidence.py` | `VerificationReceipt` | Re-verifies references, dependencies, types, units, conditions, and execution; supports annualized currency compatibility (`annual_period_currency_unit_assumed`); emits formal `[0, 1]` bounds plus optional 95% Wilson empirical calibration. |
| 6. Decision | `decision_policy.py` | `DecisionReceipt` | Defaults to informative mode (`policy-3`). Evaluates optional confidence/width thresholds, explicit `escalation_category` (`insufficient_evidence`, `planner_defect`, `confidence_threshold`, `policy_requirement`, `capacity_limit`, `infrastructure_error`), `capacity_advisory`, and plain-language `human_summary`. |

Core modules reside under `src/claimlayer/v4/`. `orchestration.py` coordinates execution (including fail-fast capacity gating in `capacity.py` and diagnostics in `doctor.py`), while `planner.py` retains the canonical evaluation entrypoint. `deltoryx_gate.v4` re-exports the exact same implementation without any fork for Deltoryx Code.

## Contracts & Provenance

Every artifact carries `schema_version`, `kind`, `artifact_id`, `content_digest`, `producer`, `parents`, and `payload`. State is stored as canonical immutable JSON; accessors return deep copies so mutating caller objects cannot alter an existing receipt.

Parents are bound by ID and digest. Altering context or task invalidates downstream dependencies. The verifier always re-reads source data directly from references rather than trusting any model-emitted "verified" boolean.

External source revisions (such as a reviewed Git SHA) remain distinct from the content digest of the submitted source text. Line citations are 1-indexed relative to the delivered source text, while retaining original coordinate metadata when supplied.

Hashes attest content identity, not issuer authenticity or empirical truth. Neither formal verification bounds nor receipts claim an uncalibrated global probability.

## Evidence, Interpretation & Operations

Four premise classes are supported:

- `quote`: verified original source excerpt (`text_span` predicate).
- `diff_presence`: line presence checked directly against a unified diff (`text_present`).
- `literal`: structured value checked via deterministic normalization and extraction checks.
- `interpreted`: LLM interpretation anchored to a verified reference; its asserted value remains attributed to the model.

When `file` or `side` is omitted in `diff_presence`, they are inferred solely if the entire cited line range falls inside a single-file, single-sided diff hunk, and are recorded in `diff_presence.inferred_fields` (`diff_structure`). Contradictory declarations are never overwritten and ambiguous multi-file spans are rejected.

The core re-verifies every reference. An invalid premise compromises only the goals depending on it, leaving independent goals diagnosable.

`identity` preserves subject, predicate, conditions, and scope — preserving explicit revision qualifiers under `gate-layers-planner-38` — and cannot coerce `text_present` into a claim about unit-test assertions. `count_lines` records range, filter, diff side, and newline convention inside the computed proposition `scope`, ensuring partial or filtered counts never match unqualified total-file goals without an application-supplied `CountDefinition`. Incompatible dimensions or unknown units remain formal defects rather than source refutations.

The core exposes a minimal deterministic catalog of 19 operations (`operations.py`: 4 temporal operations, 5 exact `Decimal` arithmetic operations, `count_lines`, 6 unit-aligned comparisons, `unit_conversion`, `identity`, and `rule_application`) alongside a closed expression language (`reconstruction.py`). Arbitrary Python execution and open-ended semantic lookups are disabled inside the verifier.

For domain-specific or conditional logic outside the minimal catalog, Gate compiles model formulas into closed runtime expressions in `proposed_operations` over typed AST nodes (`{"input": "x"} | {"const": scalar|null} | {"op": primitive, "args": [...]}`). Evaluating to `null` produces `missing_input` (`PROPOSED_EXPRESSION_CONDITION_NOT_MET`) and marks the goal `incomplete`. Executed `proposed_operations` receive grade `C` (or lower if grounded on `interpreted` premises); unexecutable named operations fall to grade `D`.

## Active Synthesis Prompt & Validated Default Profile

The active synthesis prompt is **`gate-layers-planner-38`** (`plan_synthesis.py`):

- The wire format uses facts and goals with nested steps. The compiler constructs the internal task, premises, proposed operations and plans.
- A local patch explicitly selects validated facts and resubmits all goals and steps. Full responses must preserve the goal signatures unless reinterpretation is explicit.
- **Own-document provenance & block-header inheritance in Layer 3 (`premise_grounding.py`)**: distinguishes tokens from the cited `document_id`, matching `diff_binding` file, and structural section headers (`_preceding_block_header_tokens` / `event_source_overlap`) from foreign documents or unreferenced clauses (*anti-entity-swap*).
- **Layer 5 financial & annualized unit verification**: `_verify_financial_derivation_assumptions` attaches explicit linear/constant-principal modeling assumptions instead of rejecting valid arithmetic for unstated jargon (while still refuting contradictions against explicit `correspondence_facts` or when `require_explicit_assumptions=True`). Comparisons between `ratio_difference` (`percentage_point`/`basis_point`) and `annual_rate_difference` (`percentage_points_per_annum`) record `annual_rate_spread_unit_assumed`, and `_annualized_currency_dimensions_compatible` permits `currency:X` vs `currency_rate:X/year` comparisons when backed by an annual-rate input (`annual_period_currency_unit_assumed`).
- **Synthesis modes & escalated repair**: supports `single` and `decomposed` modes plus optional `repair_model`, `repair_synthesis_mode`, and `allow_fresh_task_on_escalation`.
- **Validated default configuration**: `nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA NIM (`https://integrate.api.nvidia.com/v1`), `enable_thinking=True`, `max_tokens=32768`, `timeout=300.0`, `temperature=0`, `max_retries=2`.

## Capacity Envelope Advisor & Fail-Fast Execution

Running complex, thinking-enabled verification under undersized `max_tokens`, tight HTTP timeouts, or heavy source truncation wastes provider budget and misclassifies resource exhaustion as a domain verdict. Gate 4.0.0 separates infrastructure capacity from evidentiary judgment:

1. **Preflight check (`capacity.py` / `assess_capacity_envelope`)**: inspects corpus bytes vs `max_source_chars`, `max_tokens`, `enable_thinking`, `reasoning_effort`, timeouts, concurrency, and `partial` source flags. Under default `enforce_capacity=True`, `verify_claim` aborts with **zero LLM calls** when status is `insufficient`, setting `trace.status="capacity_blocked"`, attaching `trace.capacity_remediation` and `capacity_advisory`, and emitting `ESCALATE` (`escalation_category="capacity_limit"`). Callers can override with `enforce_capacity=False` / `--allow-degraded-capacity`.
2. **Runtime truncation detection (`adapters.py` -> `ModelOutputTruncatedError`)**: when a provider stops with `finish_reason == "length"`, `orchestration.py` halts retries immediately instead of burning remaining attempts, attaches `diagnose_runtime_capacity` remediation guidance, and escalates cleanly under `escalation_category="capacity_limit"`.
3. **Plain-language decision summary**: `decision.payload["human_summary"]` summarizes verdict, formal bounds, and concrete parameter remediation whenever capacity limits or evidence gaps intervene.

## Statuses & Repair Semantics

`VerificationReceipt.payload.goals` records per-goal state:

| Field | Values |
| --- | --- |
| `derivation_status` | `valid`, `invalid`, `incomplete`, `not_run` |
| `formal_comparison` | `satisfied`, `contradicted`, `undetermined`, `not_evaluated` |

`semantic_coverage` remains `not_assessed`: counting goals cannot prove an LLM did not omit part of a nuanced request. Layer 2 does compute mechanical `claim_coverage` (`UNCOVERED_CLAIM_SPANS`), excluded from plan-repair feedback so the frozen task stays fixed; `ActionPolicy` requires full coverage by default (`require_full_claim_coverage=True`).

Each diagnostic separates stage, detector, and repair owner. Infrastructure failures and capacity limits remain strictly distinct from `insufficient_evidence` or `planner_defect`. Exhausting retries never converts an invalid or incomplete plan into a valid verdict.

## Default Policy, `[0, 1]` Bounds & Authorization (`policy-3`)

Layer 5 (`confidence.py`) computes formal evidence bounds in `[0, 1]` (`kind="formal_evidence_bounds"`, conditioned on `model_task_interpretation`) from grades `A`–`E` (`A=1.0`, `B=0.9`, `C=0.75`, `D=0.4`, `E=0.35`), scaling lower bounds by `claim_coverage_ratio`. Grade `A` satisfaction yields `[1.0, 1.0]`; grade `A` refutation yields `[0.0, 1.0]`? No — grade `A` refutation yields `[0.0, 0.0]` (directional refutation certainty `1 - upper = 1.0`); `incomplete` or defective derivations collapse to `[0.0, 1.0]`. When a `DomainProfile` provides measured `EmpiricalCalibration(wilson_bins=...)`, 95% Wilson bounds are attached alongside formal bounds (`calibration_status="uncalibrated"` otherwise).

Without an `ActionPolicy`, a complete formal verification returns `INFORM`, `scope="report"`, `authorized=false` (unless optional thresholds `min_confidence_lower` / `max_uncertainty_width` trigger `ESCALATE` with `escalation_category="confidence_threshold"`). Non-complete runs return `ESCALATE` with one of `insufficient_evidence`, `planner_defect`, `confidence_threshold`, `policy_requirement`, `capacity_limit`, or `infrastructure_error`.

Authorization (`PASS`) requires an explicit application-owned `ActionPolicy` binding `policy_id`, `version`, `accept_model_interpretation=True`, grade threshold, `operation_id`, payload digest, and context digest (`decision_is_current`).

## Single Public Interface

The package ships as `deltoryx-gate` 4.0.0 under public contract `gate-layers-1`. Imports `deltoryx_gate` and `claimlayer.v4` resolve identically.

- **Python**: `claimlayer.v4.planner.verify_claim`
- **HTTP**: `POST /api/v1/v4/claims/verify`, `POST /api/v1/v4/capacity/check`, `GET /api/v1/v4/config`
- **CLI**: `deltoryx-gate verify-claim`, `deltoryx-gate check-capacity`, `deltoryx-gate doctor`

See [Contract, Integration & Capacity API](gate_layers_api.md) for schemas and flags.

## Evaluation Boundaries

Deterministic `pytest` checks validate contracts, provenance, unit checks, capacity advisors, authorization, and HTTP framing; they are not a measure of live LLM accuracy. Live evaluations enter through `verify_claim` or the v4 HTTP API using a real LLM without reference answers, manual plans, response caches, or mock fallbacks. See `evidence/gate_layers/README.md` in the platform repository for historical receipts and current `HEAD` status.

## Planner 17 evidence and repair contract

Layer 3 binds units to their numeric spans. It rejects omitted explicit units, contradictory bindings and clipped quantities. Labels can be null. A positive match to a competing source or quantity clause still requires repair. A label match alone does not establish semantic equivalence.

The premise receipt records `value_provenance` and `unit_provenance` independently. Unit origins are `explicit`, `converted`, `shared`, `inferred` and `none`. Inference leaves a literal magnitude intact and propagates grade E through dependent steps. Layer 6 lists these assumptions in `unit_interpretations`.

Single-call repair can reference checked source bindings by name in `reuse_facts`. The check is local to one verification. A fresh proposal must include all goals, steps and gaps.

Unqualified arithmetic, date offsets and unit conversions accept a null output. The conclusion edge declares the model's mapping to the goal. The core only derives the value from operands and preserves inherited conditions. Identity remains strict.

Native multiplication and division reject unsupported compound dimensions. Closed expressions preserve simple units and require a declared result for unresolved compound dimensions. These declarations are model interpretations with grade E. Gate does not prove general dimensional algebra for arbitrary formulas.

### Dimensional expressions and repair

Represent unit-bearing constants with a numeric value and a registered unit. Divide a quantity by one unit of the required dimension to obtain its scalar magnitude. A conversion requires a destination unit. Missing conversion parameters are repairable formal errors. The model determines whether a source supports normalization and selects the operands. The core checks compatibility and executes the calculation.

For two readings with one trailing unit, the model may cite the exact pair as `shared_unit_span` on the earlier literal. The binder checks the numeric pair and the explicit suffix inside the original quote. The semantic interpretation retains grade E. This annotation is optional in unstructured proposals and nullable in the structured schema.

## Planner 18 · Goal-directed reconstruction

The model starts from the original assertion, identifies the rule and required inputs, and recursively grounds them. A goal with no conclusion must identify its open obligations. The core follows conclusion IDs backwards, separates operand leaves from rule citations, rejects disconnected steps and validates the graph before executing in topological order. A derived result is compared with the frozen proposition including conditions and revision. A failed search is never a refutation.

Each executable model-composed operation requires a source rule cited through step.rule_sources. These IDs refer to grounded quote premises and do not change operand arity. The expression must use its declared inputs, including through local bindings. This structural check cannot establish mathematical dependence in every branch, semantic relevance of a quote, or completeness of all implicit assumptions. Built-in operations may also cite source relationships. Conditions remain local hypotheses. They cannot establish existence or authorize an unconditional action. This is bounded proof reconstruction over the available calculus, without a completeness guarantee for first-order logic.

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


The source_rule_review_v11 projection omits original claims, goal values, polarity, comparison results, free-form operation descriptions and coverage spans. It keeps sources, admitted facts, goal signatures, conditions, executable expressions and applicability checks. Trace review entries record the projection digest. Objections require a category and exact source quotation. Invalid review output enters the repair budget and unresolved concerns escalate. This checks citation presence only. Meaning remains model-dependent. A model may repeat an answer in a free-text label or in a constant. The reviewer cannot detect a missing goal from the original sentence. Inspect claim coverage separately.

1. The planner names missing evidence with a description. Compatible predicate and field labels are retained. The verifier checks cited premises even when absent from operands.
2. Steps declare an applicability array. Each guard binds a cited fact_id to an operator (eq, ne, gt, ge, lt, le), value and matching unit. A checked selector contributes to the result grade. Use an empty array for unconditional rules or branches evaluated inside the expression.
3. The built-in planner sends eligible proposals to the same model for a source and rule review. A review can request repair within the existing budget. Unresolved objections block automatic action. Review cannot certify semantic correctness or replace formal checks. Missing selectors can escape both model calls.

Inspect trace.attempts[].review for responses and usage. Attempt usage includes review. Trace calls include reviews, while retries count repeated synthesis attempts. The decision payload distinguishes semantic_review and claim_assessment from formal comparison.

### Publication after repeated refutation

Layer 6 can publish a separate `gate-conclusion-1` record. The prior linked receipt is consulted only after the current proof has completed. An independently computed result alone is insufficient. Both assertions must represent the same factual proposition and repeated answer. Both proofs must close against cited sources and agree exactly. See [the publication contract](gate_layers_api.md#reproduced-conclusions).

### Planner 28

The model identifies the field and the desired unit independently. The core validates the original literal and computes exact scale factors using the active domain registry. Availability is distinct from a numeric answer. Missing evidence leaves the question open. A verified conversion can accompany a correction request. Cross-turn links and publication use exact quantity equivalence and retain the original sources and units.

### Planner 29

Property identity and evidence identity have separate lifetimes. The model declares co-reference. Gate derives scoped property identifiers and keeps source anchors, proof nodes and local aliases distinct. A presence goal can link to a named literal through witness. The compiler constructs the presence step. The verifier checks the underlying literal, the shared property and the requested unit. A presence check cannot discharge a request for the value. Review, continuity, repair and publication preserve this distinction. See [the semantics contract](gate_layers_api.md#semantic-identity).

### Planner 30

The objective binds its concept registry to the question, sources, metadata, date and unit profile. Pass the previous live GateResult with the same objective to continue a chain. Handles such as `@c1` are local to that chain. A model can reuse a handle with a new label or unit. Gate checks the scoped identity before compilation. Fresh concepts still require semantic interpretation. Repair snapshots expose checked signatures and anchors within the current turn. Only reviewed mappings enter the next turn. No global cache or answer reuse is involved.

Source review v8 checks the original objective even when the solver only claims a missing input. The reviewer cites required inputs it finds unavailable in `unmet_inputs`. Gate verifies the citation, leaves the requirement open and blocks certification while it remains open. The citation identifies the rule and cannot establish absence. Prior results, literal operands, rule citations, applicability inputs, witnesses and gaps are rechecked against the current answer graph. Repair gaps are tracked separately in `objective_progress.repair_checks`. Links require fresh evidence, with overlap for rules and source identity and quantitative equality for literal observations. Rejected proposals cannot attest to an obligation. The reviewer may miss an input or choose a different concept, so these checks cannot certify semantic completeness.

### Planner 31

Each reviewed answer adds semantic, evidence and operational obligations to its objective chain. The reviewer links the result and supporting observations, guards and rules to the new proof. Gate associates each obligation with its own answer goal. The operation certificate and previous values stay outside the model payload. Gate checks the operational obligation using the corresponding result link. Both a satisfied correction and publication of a reproduced alternative require all three classes to close.

The operational certificate compares bounded sparse polynomials with rational coefficients and monomial divisors. It retains nonzero domains, independent input identities, guards, assumptions and output units. It compares catalog nodes such as date offsets by congruence. Unsupported primitives, ambiguous variables and resource limits leave equivalence open. The previous path does not supply evidence for the current calculation. A registered scale literal is operational only when its explicit definition matches the registry exactly and its use is a symbolic linear conversion for arbitrary input. Changes to ordinary observed values remain subject to fresh source checks.

A presence witness may name an optional `conversion_rule` quote containing one proportional equality. Gate checks the source pair and direction and computes a rational factor. The reviewer interprets applicability to this particular field, with grade E for contextual conversions. This does not register a new unit alias. The source relation cannot override a registered conversion. Offsets and general functions require separate derivations.

### Planner 32

The named compiler normalizes wire structure before patch merging, handle resolution and restoration. Both synthesis modes use the same normalization rules. An empty reuse declaration with facts and goals goes through full compilation, even when marked as a patch. A real patch still requires an available checked snapshot. Only identical duplicates collapse. Unknown reuse targets, contradictory fields and non-identical redefinitions fail closed. Repeated contract errors disable patch reuse on the next repair.

Supported rewrites include quote and subject field aliases, explicit predicate names for unnamed facts, redundant measurement units, presence operator separation, singleton reference lists, conversion parameter placement and formula argument order determined by the expression. Positional catalog inputs preserve order and multiplicity. Normalization never supplies evidence, derives a missing value, selects a rule or resolves a semantic ambiguity.

Each synthesis attempt retains the original proposal. The normalization record contains the input digest, ordered changes and, on success, the normalized digest and mode. Changed proposals retain a normalized snapshot. Patch merging and subsequent restoration have separate records. A successful normalization is not a verification verdict. Count malformed responses separately from rejections, source review and final objective status.

For a date objective with an explicit ISO day, the target date must occur in the assertion quote. An abstention on a date or quantity can carry Boolean presence checks and open goals, never a new answer value. Ambiguous source references require repair. A missing fact name can use a unique explicit concept only when the exact symbol is already referenced in the proof.

### Local selector alignment

Planner 36 asks the source reviewer to assess a literal and an interpreted category only when they share an unambiguous literal anchor within overlapping source spans. The reviewer sees the labels and source context without the submitted answer or prior calculation. Its judgment applies to that observation and turn only.

Layer 5 requires the same scoped semantic identity, entity, event, revision, positive polarity and linked result. Only unitless categorical equality guards used exclusively for applicability qualify. Gate checks both original fingerprints and compares the entire operation form under a one-to-one substitution of guard keys. Arithmetic inputs, assumptions, domains and other guards must remain identical. Every rule and input still needs a fresh check. The receipt records the pair, justification, source offset and keys. A conclusion using this interpretation has grade E and requires review. If the two linked calculations agree but input or operation obligations remain open, objective_resolution may include a provisional calculation with the pending checks. It grants no authorization and cannot count as reproduction.

### Planner 37 identity contract

The scoped property identifier is assigned by Gate to each named goal and each literal or interpreted observation. The concept is a model-declared label. Its spelling is normalized for Unicode composition, case, spaces and separators. Entity, event, revision, scope, qualifiers, direction and anchor remain binding. The same property can have several readings. Missing identifiers cannot prove co-reference.

The common implementation in `semantic_identity.py` supplies typed keys for values, guard thresholds and repair constraints. Exact numeric readings use `quantity_key` in the active registry, including rational carries. Implicit epsilon comparisons have been removed from the catalog, proposed expressions, conflict detection and assertion comparison. Explicit tolerances, display rounding and the benchmark's acceptance window remain separate policies. A text category preserves punctuation and accents. Source spans, IDs, physical units and evidence roles remain subject to their own binding requirements. Named inputs must distinguish case-sensitive codes with an explicit scoped concept or structured value.

The operation certificate uses base-scale variables with explicit local scale factors. Evidence provenance is still part of the proof. A reviewed local recoding can redirect a link from its literal mention to its unique executed selector when both refer to the same anchored observation. Both references are recorded. No global thesaurus is inferred. Missing claim coverage can trigger a targeted synthesis retry within the existing budget. Extended quotations must be exact source substrings of the original claim and must preserve the frozen goals. Coverage is a mechanical check and does not establish semantic completeness.

### Planner 38 conditional certificates

The closed expression interpreter records the predicate, its input readings and the selected arm for each evaluated conditional. Extrema record their operands and the first winning index. A branch record comes from execution. The planner cannot submit a verdict. The certificate normalizes only the selected expression. It binds the condition to the symbolic values of its arguments and the observed truth value. Extrema retain the ordered candidate expressions and selected index. Unselected alternatives are not evaluated. This establishes equivalence on the recorded paths, without asserting a global identity of the complete piecewise functions.

A formula computing an intermediate selector may declare an optional selector_source naming an independently cited literal observation. The source reviewer checks co-reference. The consumer must also have an executed applicability guard on that observation for contextual substitution. Gate requires compatible dimensions, an unqualified source, a unique display quantum and a calculated reading inside the corresponding rounding interval. The whole interval must entail the same branch and the static inequality must imply the executed comparison. These checks use exact rational endpoints and distinguish strict from inclusive bounds. Other conditions stay in the comparison. Selector-only denominator obligations are retained separately with their nonzero bindings. Contextual corroboration limits a published certificate to grade E and requires review. All prior source and result obligations still apply.

An ordinary translation may be an interpreted category. The source reviewer returns the exact original wording and its justification for each such reading. A missing, duplicate or unanchored explanation cannot close the review. Arbitrary code assignments and policy exceptions still require source evidence. Review rationales do not create global synonyms.

Following the initial Planner 38 handoff, commit `113395a` completes four supporting mechanisms inside this same architecture: (1) canonical base-unit normalization of complementary inequality guards (`truth=False` via `NEGATED`, swapped constant/operand) and elimination of strictly implied redundant bounds on the same scoped operand and dimension while preserving strict endpoints, denominator `nonzero` obligations, and the full `decisions` audit trail (`branch_proof.py`, `equivalence.py`); (2) per-step sub-span citation tracing (`cited_ratios(..., standalone=True)`, `registry_citation`, `bind_objective`) linking every executed `unit_conversion` inside a multi-conversion table to its individual source equality while rejecting mixed prose or conditions (`quantities.py`, `equivalence.py`, `continuity.py`); (3) coordinated multi-value clause grounding with sole-document-subject inheritance and strict competing-entity rejection (`premise_grounding.py`); and (4) deterministic `UNUSED_SOURCE_OBSERVATION` rejection in `verification_core.py` when an otherwise valid proof extracts a selector observation with `semantic_id` that participates in neither `operand_leaves` nor `applicability_leaves` (exempting paired same-concept/same-span aliases and incomplete proofs), alongside reverse `symbols` mapping and an untrusted `previous_proposal` draft inside `repair_feedback` in `orchestration.py` without promoting unreviewed proposals into `validated`.

Commits `9163001` and `57cae52` extend this same architecture with: (5) two-operand `min`/`max` equivalence onto normalized `choose(a < b, a, b)` branch guards while preserving strict discontinuous boundaries (`branch_proof.py`) and allowing valid `is_present` refutations on `abstention` turns (`obligations.py`); (6) compiler support for cited dimensionless/guarded constant helper steps (`unit=None` scalars and `qty(val, null)`) with rule/applicability propagation to unconditional consumers plus step-scoped formula error reporting (`intermediate.py`); and (7) active-branch dependency pruning (`branch_dependencies` in `branch_proof.py`, `active_leaves` in `equivalence.py`, and filtered prior obligations in `continuity.py::bind_objective`) so untaken `choose(...)` arms never leak dead guards, dead rules, or dead inputs into operation equivalence certificates or cross-turn obligations.

### Canonical dimensional algebra, semantic obligations & honest escalation (post-`9028714`, `gate-layers-planner-51` frozen)

Without changing `gate-layers-planner-51`, four core improvements align Layers 3, 5, and 6 around a single dimensional and semantic contract:

1. **Canonical dimensional signature algebra (`quantities.py`, `reconstruction.py`, `operations.py`, `verifiers.py`, `equivalence.py`)**: `DimSignature(exponents, factor, unit_hint)` and the helpers `dim_signature`, `mul_signatures`, `div_signatures`, and `resolve_signature_unit` replace divergent unit-handling paths across expression evaluation, native `mul`/`div` catalog execution, `ArithmeticVerifier`, and polynomial equivalence certification. Dimensionless dimensions (`count`, `multiplier`, `score_points`) carry empty exponents `()`, while `ratio` (`percent`, `fraction`) scales by `factor/100` in multiplicative contexts only. Intermediate `mul`/`div` subexpressions preserve exact rational exponents so cancellations (e.g. `count * EUR -> EUR`, `EUR / count -> EUR`, `((a / b) * b) - c`, `min * EUR/hour -> EUR`) succeed cleanly, while incompatible additive sums (`count + EUR`, `EUR + USD`), unresolved compound sums in non-compositional `STANDARD_UNITS`, unscaled same-dimension products (`ft * in` -> `UNDECLARED_COMPOUND_UNIT`), and `percent` 100× double-scaling remain strictly rejected. One-step formulas (`a * b - c`) and multi-step native derivations (`mul(a, b)` followed by `sub`) normalize to identical `exact-expression-3` forms under `equivalence.py`.
2. **Compositional source-anchored rate units (`vocabulary.py`, `premise_grounding.py`)**: `STANDARD_UNITS` and `SPANISH_UNITS` remain strictly immutable (`compositional=False`, unchanged fingerprints). In compositional profiles (`self._compositional=True`, e.g. `PHYSICAL_UNITS.with_source_units(...)`), `_parse_expr_factors` and `_lookup_source_opaque_unit` resolve source-anchored rate denominators (`<unit>/<noun>`, e.g. `EUR/seat`, `mg/dose`) with minimal regular singular/plural alignment (`seats` ↔ `seat`) without colliding across distinct nouns (`boxes` vs `EUR/item`). `premise_grounding.py` accepts verbatim rate matches via `unit_registry.lookup(src).dimension` when `src != "__compound__"` so `"50 EUR per seat"` grounds as `unit_provenance="explicit"` (Grade A) in compositional mode, while keeping compound spans (`"3 years 6 months" == 42 months`) intact and keeping unanchored `"count"` labels in `STANDARD_UNITS` at `unit_provenance="inferred"` (Grade E).
3. **Semantic mandatory obligation generation (`justification.py`, `verification_core.py`, `evaluation.py`, `verifiers.py`)**: `InferenceStep` carries optional `expression_ops: tuple[str, ...]` (omitted from `canonical_payload()` when empty), populated from proposed expression ASTs in `verification_core.py` and forwarded to `mandatory::conclusion` in `evaluation.py`. `infer_conclusion_semantic_domain` triggers `mandatory::aggregations` only on genuine population aggregations (`_AGGREGATION_OPS` or population parameters, `event_id` premises, or pure-additive steps over dimensionally homogeneous premises with aggregation predicate or collection context) — never on non-additive scalar equations merely containing `"total"` with arity `>= 3`. `AggregationVerifier` adds a defensive `NOT_A_POPULATION_AGGREGATION` guard when `expression_ops` contains non-additive operators, and `is_age_or_duration` no longer fires from free-text fallback when the conclusion carries a non-temporal unit.
4. **Honest escalation classification & alias transparency (`proof_search.py`, `decision_policy.py`, `orchestration.py`, `obligations.py`)**: `proof_verdict` treats open evidence-gap mandatory obligations (e.g. `UNVERIFIED_POPULATION_COMPLETENESS`, `SUBTOTAL_PRESENTED_AS_TOTAL`, temporal precision gaps) as `undetermined`, routing them in `decision_policy.py` to `escalation_category="insufficient_evidence"` with the specific obligation reason codes appended, while keeping structural, rule, and source defects under `planner_defect`. `orchestration.py` enriches `UNRESOLVED_PROOF_OBLIGATION` with concrete obligation IDs, families, and reasons. `obligations.py::review_payload` exposes `proposed_unit` only when the registry canonicalizes a unit alias (`proposed_unit != unit`), and `REVIEW_PROMPT` instructs the independent reviewer not to flag verified 1:1 registry alias canonicalizations (e.g. `mg/mL` ↔ `g/L`, `mIU/L` ↔ `uIU/mL`) as `unit_mapping` defects.
