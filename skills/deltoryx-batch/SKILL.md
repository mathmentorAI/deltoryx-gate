---
name: deltoryx-batch
description: Run Deltoryx Gate MCP verifications cheaply and concurrently over one or many cases (e.g. MedCalc benchmark batches). Use when the user asks to verify several cases or a benchmark batch with Deltoryx Gate.
---

# Deltoryx Gate batch runner (low-token parallel mode)

Goal: same Deltoryx Gate verdicts, far fewer tokens and faster wall-clock time.

## 1. One fresh context per case (parallel waves of 5)
- Never run several cases in the same conversation context: each Gate request sends ~9k tokens of system prompt + schema, and multi-turn context accumulates quadratically.
- The coordinator only dispatches: for each case launch ONE subagent (`invoke_subagent`, TypeName `self`, or host equivalent) whose prompt contains only the staged ground-truth-free case file, the rules below and the output format.
- Deltoryx Gate MCP supports concurrent isolated sessions (`session_id` per audit). To speed up batches without hitting burst rate limits (429), run **up to 5 subagents in parallel** (rolling pipeline or waves of 5).
- The coordinator never reads Gate payloads itself; it only collects the short per-case summary and scores receipts offline against reference limits afterward.

## 2. Cheap planner model
- Launch the per-case subagents with a fast/low-cost model (`flash` in Antigravity, or medium/high reasoning where needed for formal reliability) unless the user asks for another model.
- In `deltoryx_plan`, pass the real model identifier of the subagent if known, else `unknown`.
- If the planner produces repeated invalid proposals (>2 repairs) for a case, rerun only that case with a stronger model.

## 3. Get it right first time (avoid repairs)
Known causes of repair rounds:
- **Complete enclosing sentences in `evidence.quote`**: never quote partial clauses that drop leading/trailing conditions or negations (prevents `TRUNCATED_CLAUSE_CONTEXT`).
- **Conditionals**: always use `choose(cond, a, b)` or `cases(cond1, val1, ..., default)` inside expressions — never Python keyword `if(...)`.
- **Unregistered composite units**: never invent composite units not in the payload `units` list; make inputs dimensionless first before scaling.
- **Literal numbers and units**: use `kind: "literal"` whenever both the number and its unit are written in the source.
- **Interpreted boolean criteria**: declare `boolean_basis` as `"stated"` (with verbatim quote), `"inferred"` (with verbatim quote and short `basis_note`), or `"not_mentioned"` (without a subject quote, optionally setting `default_rule_id` to a `quote` fact name).
- **Dimensionless scores vs claimed unit**: compute scores/indices in `points` (multiply by `qty(1,'points')`) or as `null`; keep `goal.unit` copied verbatim from the claim.
- **Categorical tables**: encode with `cases(...)` inside the formula and cite each rule line as a `quote` fact.
- Reuse `@cN` refs from `concept_registry` on any repair, and reuse unchanged fields listed in `request.unchanged` from the earlier request in the same session.
- Review turns: return only the required arrays; keep `interpretations` to one sentence each.

## 4. Per-case procedure (subagent)
1. Read only the blinded case JSON (never ground truth). Compute a candidate answer and write a single concise `claim` with unit.
2. Call `deltoryx_verify(..., unit_profile="auto", response_kind="answer")`.
3. Answer every live challenge with `deltoryx_plan` (proposal, review, repair).
4. Call `deltoryx_report(session=..., language=...)`.
5. Return ONLY one JSON line:
`{"case_id":..., "run_id":..., "disposition":..., "resolution":..., "grade":..., "rounds":N, "repairs":N, "gate_value":..., "gate_unit":..., "escalation_category":..., "issues":[...]}`
No clinical recommendations.
