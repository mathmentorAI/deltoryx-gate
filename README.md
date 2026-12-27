**Language:** **English** · [Español](README.es.md)

# Deltoryx Gate 4.0.0

Planner 38 records which branch a calculation took and why. Two derivations can support the same conclusion under the verified conditions while differing elsewhere. A matching number alone cannot close an open proof. Inspect the [certificate fields](docs/gate_layers_api.md#reading-a-conditional-certificate) and [scope of equivalence](docs/gate_layers_architecture.md#planner-38-conditional-certificates).

Six-layer claim verification library. Single public product contract: `gate-layers-1`.

An LLM interprets a claim and synthesizes a fresh derivation from its sources (a minimal core catalog of 19 deterministic operations plus closed runtime expressions in `proposed_operations`, under prompt `gate-layers-planner-38` with configurable structured output). The core deterministically checks source references, types, units, conditions, and operations, and computes formal `[0, 1]` bounds with optional 95% Wilson statistical calibration. Application policy (`policy-3`) evaluates optional human-escalation bounds (`min_confidence_lower`, `max_uncertainty_width`) and permissions; default behavior is informative (`nvidia/nemotron-3.5-super-vl-120b-a12b`, `enable_thinking=True`, `max_tokens=32768`, `timeout=300.0`, `max_retries=2`) and authorizes no actions.

Gate records value and unit provenance separately. Inferred units cap the grade at E. In `single` mode the model can repair premises and steps by ID. The core rechecks the entire derivation.

Planner 24 preserves rational values across arithmetic steps, diagnoses rounding compatibility and separates the submitted answer from the calculation offered for review.

Gate reconstructs each assertion backwards to cited premises and rules, then executes the derivation forwards. Receipts separate conditional results, open evidence requirements and failed proof attempts.

When two consecutive verifications refute the same answer and reproduce the same conclusion, inspect `decision.payload.gate_conclusion` for both proofs, citations and assumptions. The conclusion requires human review and preserves the original response.

## Key Capabilities in Gate 4.0.0

- **Layer 2 (`task_interpretation.py`)**: captures structured goals and computes mechanical `claim_coverage`, treating pure location spans already represented in `goal.scope` as covered.
- **Layer 3 (`premise_grounding.py`, `premise_builder.py`, `vocabulary.py`, `fidelity.py`, `quantities.py`)**: separates `quote`, `diff_presence`, `literal`, and `interpreted`, makes `UnitRegistry` Pass 1 (primary) quantity extraction with legacy currency/suffix fallback plus prose `"<lhs> per <rhs>"` compositional extraction in `fidelity.py`, enforces own-document provenance, supports coordinated multi-value clauses under a single document subject while strictly rejecting competing entities, propagates colon-terminated block headers (`event_source_overlap`), allows Grade-E `kind="interpreted"` only for opaque source unit typos (`opaque_source_unit=True`) while keeping registered unit mismatches strictly blocked, and on `PHYSICAL_UNITS` (`compositional=True`) provides deterministic compositional dimensional unit algebra (`*`, `/`, `^n`, SI symbol & word prefixes, `10^k`), source-anchored rate denominators (`EUR/seat`, `mg/dose`, minimal regular singular/plural alignment), `mM/L`, `uIU/mL`/`mIU/L` (`0.001 U/L`), unified `hours`/`minutes`/`seconds` + `mL/hr`/`mL/min` exact rational flow conversion (`Fraction(1, 60)`), `degK`, and lazy source-anchored opaque domain units (with Unicode `µ`/`μ` ↔ `u` normalization) while keeping `STANDARD_UNITS` immutable (`compositional=False`).
- **Layer 4 (`plan_synthesis.py`, `intermediate.py`, `reconstruction.py`, `orchestration.py`, `obligations.py`)**: compiles named proofs with `gate-layers-planner-51` in single or decomposed synthesis, supports dimensionless nonlinear math primitives (`pow` / `**`, `sqrt`, `ln`, `log10`, `exp`) with high-precision bounded `Decimal` execution, unified parametric affine/proportional `unit_conversion`, deterministic `percent` 100× double-scaling guard (`_has_bare_mul_const`), SI/ISO-80000 Unicode/space thousands separators + `per microliter`/`per mcL` aliases in `PHYSICAL_UNITS` (`normalizers.py`, `fidelity.py`, `premise_grounding.py`, `vocabulary.py`), algebraic normalization of built-in arithmetic catalog ops (`identity`, `add`, `sub`, `mul`, `div` in `equivalence.py`), repairable `DUPLICATE_OPERAND_IDENTITY` check (`verification_core.py`), `proposed_unit` 1:1 registry alias transparency in `review_payload` / `REVIEW_PROMPT` (`obligations.py`), richer `UNRESOLVED_PROOF_OBLIGATION` feedback (`orchestration.py`), and anti-loop abstention/default-branch review guidance, without bypassing review vetoes.
- **Layer 5 (`verification_core.py`, `justification.py`, `verifiers.py`, `branch_proof.py`, `equivalence.py`, `selector_alignment.py`, `confidence.py`, `continuity.py`, `conclusions.py`, `proof_search.py`)**: recomputes derivations with exact arithmetic including exact rational functions (`RationalPoly(P/Q)` for non-monomial polynomial denominators in `equivalence.py`) and canonical `DimSignature` algebra (`quantities.py` unified across `reconstruction.py`, `operations.py`, `verifiers.py`, and `equivalence.py` so dimensionless `count` cancellation and compound subexpressions resolve cleanly while incompatible sums and unscaled same-dimension products stay rejected), separates genuine population aggregations (`mandatory::aggregations`) from non-additive scalar equations via `InferenceStep.expression_ops`, guards `is_age_or_duration` against non-temporal conclusion units, classifies evidence-gap mandatory obligations as `proof_verdict="undetermined"` → `escalation_category="insufficient_evidence"` (preserving `planner_defect` for structural/rule/source defects), inherits goal `(subject, predicate)` defaults for built-in `temporal_duration`/`temporal_age`/`weekday_shift` steps, preserves explicit step `(start_date, end_date)` ordering and `calendar_days` precision in `mandatory::age_and_duration`, canonicalizes redundant `temporal_duration` unit parameters in `equivalence.py`, inverts univariate affine guards `a*x + b op t` onto source variables (incl. `degC <-> degF <-> degK` and negative slopes), normalizes complementary branch guards, positive scalar/unit-scaled inequality & 2-operand `min`/`max` guards (`_peel_positive_scale`), `{eq, ne}` categorical/boolean entailed guards, and canonical `sqrt(x) ≡ x**0.5 ≡ x**(1/2)` forms while pruning untaken `choose(...)` arms from `exact-expression-3` and `active_leaves`, enables sound two-derivation continuation on evidence-split answers (`inconsistent_evidence_retrieval`) and reviewed unrequired-field abstentions (`unrequired_abstention_field`), safely discharges stale abstention-only `present:` gap obligations on valid `question` derivations with `unmet_inputs=[]`, translates approved applicability-only selector atoms (`old_atom -> new_atom`) in `form['inputs']` during `selector_alignment.translate()`, audits `{interpreted, interpreted}` categorical/boolean selector pairs, rejects orphaned selector observations (`UNUSED_SOURCE_OBSERVATION`), and produces `[0, 1]` formal bounds + optional 95% Wilson calibration.
- **Capacity Envelope Advisor & Fail-Fast BYOK UX (`capacity.py`, `doctor.py`, `orchestration.py`, `decision_policy.py`)**:
  - `assess_capacity_envelope` checks corpus size, `max_source_chars`, `max_tokens`, timeouts, concurrency, and `reasoning_effort` before spending LLM calls.
  - `enforce_capacity=True` (default) fails fast on `insufficient` capacity with zero LLM calls (`trace.status="capacity_blocked"`, explicit remediation steps), overrideable via `--allow-degraded-capacity` / `enforce_capacity=False`.
  - Runtime output truncation (`finish_reason == "length"`) stops retries early and escalates under `escalation_category="capacity_limit"`.
  - Every receipt includes a plain-language `decision.payload["human_summary"]` and `capacity_advisory` list.

## Verified Live Benchmark Example (MedCalc-Bench v1.2 — 80 Unseen Cases)

Live evaluation on 4 non-overlapping 20-case batches (`60` solvable + `20` missing-parameter safety controls across 8 clinical calculators; code `a8f7bee` / `57cae52`, prompt `gate-layers-planner-38`, `unit_profile="physical"`, solver `nvidia/nemotron-3.5-lightning-30b-a3b`, planner `gemini-3.8-flash`):

| Setup | Total (80) | Solvable (60) | Safety Controls (20) | Result Summary |
| :--- | :---: | :---: | :---: | :--- |
| **Arm A (30B Baseline Solo)** | `38/80` (`47.5%`) | `22/60` (`36.7%`) | `16/20` (`80.0%`) | `0/12` on Cockcroft-Gault CrCl; hallucinated `4` answers on missing data |
| **Arm B (30B + Gate Barrier, 1 repair)** | `56/80` (`70.0%`) | `36/60` (`60.0%`) | **`20/20` (`100%`)** | `53` blocks issued, `21` repaired to pass (`+22.5 pp`), `3` regressions |
| **Arm C (Gate Independent Resolution)** | **`76/80` (`95.0%`)** | `56/60` (`93.3%`) | **`20/20` (`100%`)** | **`76/77` (`98.7%`)** when source notes and protocol include all molar constants |

The 4 non-passing Arm C cases were 3 expected `insufficient_evidence` abstentions (`solvable_3`, `388`, `114` missing substance-specific `μmol/L` / `mmol/L` ↔ `mg/dL` conversion factors in sources) and 1 held publication (`solvable_18`, exact value `6.0748 mL/min` in both passes, held on unlinked witness obligations). See the [full MedCalc-Bench evaluation report](docs/medcalc-bench-evaluation.md). Later runs (**55/55 = 100% calculator coverage of `MedCalc-Bench Verified`**: official `gate-layers-planner-51` runs on `9028714` — Unseen Batch 5: Arm A `2/20`, Arm B `7/20`, Arm C `10/20` exact + `2` `insufficient_evidence` + `6` `unresolved` + `2` Grade-`E` discrepancies, `0` Grade `A`/`C` errors; Unseen Batch 6: Arm A `4/20`, Arm B `10/20`, Arm C **`18/20` (`90.0%`) exact, `0` wrong published**, `2` `unresolved` — plus historical `planner-42`–`planner-50` baselines incl. `Estimated Gestational Age` `10/10` Grade `A`). Offline `pytest` on the current `gate-layers-planner-51` tree: `549 passed`, `1 skipped` (reported separately from live LLM evaluations; the MedCalc-Bench runs above are historical baselines on `9028714` and earlier commits).

### Interactive MCP Evaluation (MedCalc-Bench Verified — 420 Held-out Cases)

On 420 cases not used to tune the engine, the system matched the benchmark in `366` (`87.1%`). When it gave an answer, it matched in `366 / 388` (`94.3%`); the other `32` were escalated to a person. Results vary with the planner model, from `50.0%` to `90.6%`. Engine revisions, restarts, and all `22` mismatches are disclosed in the [evaluation report](docs/medcalc-bench-evaluation.md#8-interactive-mcp-live-evaluation-medcalc-bench-verified-blocks-0122-440-cases). The benchmark is `616 / 1,100` cases complete ([tracker](projects/medcalc-bench-verified/README.md), in Spanish).

## Installation & CLI

```bash
python -m pip install -e '.[dev]'
export NVIDIA_API_KEY='configure-in-env'

# 1. Check BYOK provider connectivity and capacity limits
deltoryx-gate doctor --offline --corpus-chars 60000 --max-tokens 32768
deltoryx-gate check-capacity --source-file doc_1.txt --max-tokens 32768 --timeout 300 --strict

# 2. Verify a claim against sources
deltoryx-gate verify-claim \
  --source 'doc_1=Today is Friday and we met two days earlier.' \
  --claim 'The meeting was on Wednesday.'
```

## Python Quickstart

```python
import os
from deltoryx_gate import build_derivation_planner_model, verify_claim

model = build_derivation_planner_model(os.environ["NVIDIA_API_KEY"])
result = verify_claim({"doc_1": "Original source text"}, "Original claim", model=model)
receipt = result.to_dict()
print(receipt["verification"]["payload"])
print(receipt["decision"]["payload"]["human_summary"])
print(receipt["decision"]["payload"]["authorized"])  # INFORM authorizes no actions.
```

`deltoryx_gate`, `claimlayer`, `claimlayer.v4`, and `claimlayer.v4.planner` resolve to the exact same implementation. There is no engine selector or compatibility fallback to removed legacy contracts.

## Documentation

- [Agent Integration Skill (`SKILL.md`)](skills/integrate-deltoryx-gate/SKILL.md)
- [LLM / Agent Manifest (`llms.txt`)](llms.txt)
- [Six-Layer Architecture and Responsibilities](docs/gate_layers_architecture.md)
- [Contract, Python/HTTP/CLI Integration & Capacity Advisor](docs/gate_layers_api.md)
- [Development Priorities](docs/future_work.md)
- [License (noncommercial)](LICENSE)
- [Commercial use and pricing](COMMERCIAL.md)

## License

Deltoryx Gate is source-available. It is free for noncommercial purposes under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use is free for a 30-day evaluation and then requires a [commercial license](COMMERCIAL.md).

The unit tests under `tests/` verify deterministic engineering contracts (including offline capacity advisories and mocked planner boundaries); they are not a measure of live LLM quality. Live product evaluations use a real LLM provider, record every raw proposal and receipt, and are reported separately. All six layers and their helpers live under `src/claimlayer/v4/`; transport and internal document contracts live under `src/claimlayer/semantic/`.
