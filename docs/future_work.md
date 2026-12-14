# Gate 4.0.0 Development Priorities

Work continues exclusively on the [six-layer architecture](gate_layers_architecture.md) and contract `gate-layers-1`. These priorities improve the current implementation without adding another engine or alternate product path.

## Conditional proofs after planner 38

Keep one semantic identity for each scoped observation across compilation, verification, repair and reproduction. Extend the existing equivalence mechanism for complementary inequalities and implied bounds on the same quantity. Preserve strict endpoints, units, entity, event and denominator constraints. Verify that distinct quantities with equal readings remain distinct.

Track citation coverage separately when several registered conversions share a source passage. Require evidence for each factor. Exercise rounded selectors with fresh model calls on both sides of a boundary and record whether corroboration actually ran. See [conditional certificates](gate_layers_architecture.md#planner-38-conditional-certificates).

## Other priorities

1. **Multi-file PR & code-diff review (`--suite ocr`) — higher-capacity model/API profile.** In historical run `6031a7f` (`gate-layers-planner-11`, prior to `gate-layers-planner-12` and capacity gating), `--suite temporal` reached **14/14**, whereas 22-file code diffs (`~34.5k` input tokens plus `15k–31.5k` thinking tokens) hit `6/12` `TimeoutError` at `300s` and `3` output truncations under NVIDIA NIM limits. Multi-file diffs require higher long-context, output-budget, and timeout capacity (now explicitly detected and prevented by `check-capacity` / `doctor` / preflight `capacity_blocked`); once a higher-capacity provider is configured, remaining minor core items from diagnostics (e.g. `revision_mode` propagation from `diff_binding`, underscore numeric literals, `count_lines` scope alignment, and `EVENT_VALUE_MISMATCH` on code blocks) should be addressed and re-evaluated on the live suite.
2. **Layer 4 synthesis latency & token efficiency.** Reduce reasoning token consumption via tuned `decomposed` synthesis, targeted multi-file context selection, and repair prompts while preserving zero false positives.
3. **Measured empirical calibration (95% Wilson bounds).** Collect independently adjudicated historical counts by domain and reliability grade (`wilson_bins`) to populate `empirical_confidence_interval` alongside formal `[0, 1]` bounds.
4. **Production operational hardening.** Add async job queues for long thinking calls, multi-tenant authentication, live PR/document connectors, and threshold-breach telemetry (`confidence_threshold`, `capacity_limit`).

Deterministic engineering checks are reported separately from live LLM product evaluations. See [Contract & Integration API](gate_layers_api.md) for current guarantees and capacity tooling (`assess_capacity_envelope`, `deltoryx-gate check-capacity`, `deltoryx-gate doctor`).
