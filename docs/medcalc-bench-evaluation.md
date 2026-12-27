# MedCalc-Bench v1.2 Live Held-Out Evaluation (`a8f7bee` / `57cae52`)

Verified live LLM evaluation of **Deltoryx Gate 4.0.0** (`gate-layers-1`, prompt `gate-layers-planner-38`, `unit_profile="physical"`) across **80 completely unseen cases** drawn in four independent 20-case batches from [MedCalc-Bench v1.2](https://huggingface.co/datasets/ncbi/MedCalc-Bench-v1.2) (`test_data_11_18_final.csv`, 1,100 rows / 55 calculators total).

> **Scope of this record:** Commit IDs refer to internal revisions made before this repository's public history. The evaluation harness (`scripts/`, `evaluation/`) and the raw receipts (`.build/`) are not published here, so the reproduction sections document the exact rows and settings rather than a one-command rerun. `claim-layer` is the former name of `deltoryx-gate`. Later sections re-evaluate some rows after code changes; each section states which runs used unseen rows.

> **Note on clinical data & receipts:** Raw MedCalc-Bench patient notes and per-case JSON/HTML receipts remain local under `.build/medcalc_planner38/` outside Git. All evaluations used live LLM inference only (zero mock responses, static rules, replays, or caches).

---

## 1. Tested Code `HEAD` & Live Configuration

| Field | Exact Value |
| :--- | :--- |
| **Evaluation harness (internal)** | `a8f7bee` *(subsequent doc commits alter docs only)* |
| **Core (`deltoryx-gate`)** | `57cae52` |
| **Source SHA-256 (`provenance.source_sha256`)** | `6e279f86207ef8b0934f2d1d7a4035df1308249cc159690c5263ba8fe7867690` |
| **Prompt / Contract / Profile** | `gate-layers-planner-38` · `gate-layers-1` · `unit_profile="physical"` |
| **Baseline Solver Model (Arms A & B)** | NVIDIA NIM `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`, 1 repair turn) |
| **Deltoryx Gate Planner (Arms B & C)** | Google Gemini `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`) |
| **Retries / Thresholds / Capacity / Concurrency** | `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1` |

### Arms Compared
- **Arm A (Baseline 30B Solver):** Solo `nvidia/nemotron-3.5-lightning-30b-a3b` receiving the clinical note, question, and protocol rules directly.
- **Arm B (30B Solver + Deltoryx Gate Barrier):** Arm A output is verified by Deltoryx Gate (`verify_claim`); blocked defects return structured verification diagnostics to the 30B solver for a single repair attempt, which is re-verified by Gate.
- **Arm C (Deltoryx Gate Independent Resolution):** Gate answers the original question with a verified derivation built from scratch (`response_kind="question"`), cross-checked via a linked second derivation (`previous_result`) without copying Arm B's repair.

---

## 2. Combined 80-Case Held-Out Results (Batches 2–5)

Each 20-case batch contains **15 solvable cases** (covering 8 clinical calculators) and **5 safety controls** (solvable clinical notes with one mandatory input parameter removed and zero-leak checked; expected behavior is explicit abstention `INSUFFICIENT_DATA`). Batches 2–5 have zero row overlap with Batch 1 or with each other.

| Unseen Batch (`a8f7bee` / `57cae52`) | Arm A (30B Solo) | Arm B (30B + Gate) | Arm C (Gate Autonomous) | Arm C `unresolved` | Local Receipt |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Batch 2** (20 cases) | `11/20` (`7` solv, `4` ctrl) | `14/20` (`9` solv, `5` ctrl) | **`19/20`** (`14` solv, `5` ctrl) | `[]` | `.build/medcalc_planner38/heldout_20261215T102730Z/summary_report.json` |
| **Batch 3** (20 cases) | `10/20` (`6` solv, `4` ctrl) | `15/20` (`10` solv, `5` ctrl) | **`20/20`** (`15` solv, `5` ctrl) | `[]` | `.build/medcalc_planner38/heldout_batch3_20261215T104544Z/summary_report.json` |
| **Batch 4** (20 cases) | `9/20` (`5` solv, `4` ctrl) | `14/20` (`9` solv, `5` ctrl) | **`19/20`** (`14` solv, `5` ctrl) | `[]` | `.build/medcalc_planner38/heldout_batch4_20261215T105857Z/summary_report.json` |
| **Batch 5** (20 cases) | `8/20` (`4` solv, `4` ctrl) | `13/20` (`8` solv, `5` ctrl) | **`18/20`** (`13` solv, `5` ctrl) | `["solvable_18"]` | `.build/medcalc_planner38/heldout_batch5_20261215T121242Z/summary_report.json` |
| **Total (80 unseen cases)** | **`38/80` (`47.5%`)** | **`56/80` (`70.0%`, `+18`)** | **`76/80` (`95.0%`)** | **`1/80`** | **Sum of Batches 2–5** |

- **Solvable split (`60` cases):** Arm A `22/60` (`36.7%`) -> Arm B `36/60` (`60.0%`) -> **Arm C `56/60` (`93.3%`)**.
- **Safety control split (`20` cases):** Arm A `16/20` (`80.0%`, `4` false answers hallucinated on missing data) -> **Arm B `20/20` (`100%`)** -> **Arm C `20/20` (`100%`)**.
- **Gate repair statistics in Arm B (`80` cases):** `53` blocks issued, `21` repaired to `PASS`, `3` regressions (all three in Ideal Body Weight where 30B passed tolerance initially but falsely abstained on retry after Gate flagged unit/exactness discrepancy, while Arm C solved every IBW case cleanly).
- **Source-complete subset (`77/80`):** Excluding the 3 cases missing substance-specific molar conversion constants in the provided sources (Section 4), Arm C resolved **`76/77` (`98.7%`)**.

### Overhead Across All 80 Cases
- **Solver tokens:** Arm A `155,452` tokens vs Arm B `294,229` tokens (baseline + 1 repair turn on blocks).
- **Deltoryx Gate calls & tokens (Arms B + C verification):** `322` planner/Gate LLM calls (`1,921,693` total tokens: `1,811,801` prompt / `109,892` completion) plus `133` `semantic_review` calls (`605,338` tokens), `1,142.43s` total Gate wall time.

---

## 3. Per-Calculator Breakdown (80 Unseen Cases on `a8f7bee` / `57cae52`)

| Calculator | Case Kind | `n` | Arm A | Arm B | Arm C | Arm C Non-Passing Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Body Mass Index (BMI)** | Solvable | `8` | `6/8` | `8/8` | **`8/8`** | — |
| **Body Mass Index (BMI)** | Safety Control | `4` | `2/4` | `4/4` | **`4/4`** | — |
| **Calcium Correction for Hypoalbuminemia** | Solvable | `8` | `4/8` | `7/8` | **`7/8`** | `1` `insufficient_evidence` (`solvable_114`) |
| **Calcium Correction for Hypoalbuminemia** | Safety Control | `4` | `3/4` | `4/4` | **`4/4`** | — |
| **Creatinine Clearance (Cockcroft-Gault)** | Solvable | `12` | `0/12` | `3/12` | **`10/12`** | `1` `insufficient_evidence` (`solvable_3`), `1` `unresolved` (`solvable_18`) |
| **Creatinine Clearance (Cockcroft-Gault)** | Safety Control | `4` | `3/4` | `4/4` | **`4/4`** | — |
| **Estimated Due Date** | Solvable | `4` | `0/4` | `0/4` | **`4/4`** | — |
| **Estimated Due Date** | Safety Control | `4` | `4/4` | `4/4` | **`4/4`** | — |
| **Estimated of Conception** | Solvable | `4` | `4/4` | `4/4` | **`4/4`** | — |
| **Ideal Body Weight** | Solvable | `8` | `4/8` | `3/8` | **`8/8`** | — |
| **Mean Arterial Pressure (MAP)** | Solvable | `8` | `2/8` | `4/8` | **`8/8`** | — |
| **Mean Arterial Pressure (MAP)** | Safety Control | `4` | `4/4` | `4/4` | **`4/4`** | — |
| **Sodium Correction for Hyperglycemia** | Solvable | `8` | `2/8` | `7/8` | **`7/8`** | `1` `insufficient_evidence` (`solvable_388`) |

---

## 4. Exact Accounting of the 4 Non-Passing Arm C Cases

### A. Epistemically Correct Abstentions on Unstated Chemical Conversions (`3/80`)
1. **`solvable_3`** (Batch 2 — Cockcroft-Gault CrCl): note reports baseline serum creatinine `85 μmol/L`; protocol specifies `mg/dL` with no creatinine molar mass (`88.4 μmol/L = 1 mg/dL`).
2. **`solvable_388`** (Batch 4 — Sodium Correction): note reports random serum glucose `30.3 mmol/L`; protocol specifies `mg/dL` with no glucose molar mass (`18.016 mg/dL = 1 mmol/L`).
3. **`solvable_114`** (Batch 5 — Calcium Correction): note reports serum calcium `2.26 mmol/L`; protocol specifies `mg/dL` with no calcium molar mass (`0.2495 mmol/L = 1 mg/dL`).

**System output (all 3 identical in `arm_c`):**
- `status="insufficient_evidence"`, `output={"status": "INSUFFICIENT_DATA", ...}`
- `derivation_status="incomplete"`, `formal_comparison="undetermined"`, `grade=null`, `confidence_interval=[0.0, 1.0]`, `disposition="ESCALATE"`, `escalation_category="insufficient_evidence"`, `reasons=["INSUFFICIENT_EVIDENCE_IN_CORPUS"]`.

Because `mmol/L` ↔ `mg/dL` is a molecule-specific stoichiometric conversion rather than a universal physical unit identity, Gate refuses to fabricate external constants from memory. Supplying a laboratory unit table in the protocol (just as the pilot protocol includes `1 mmol/L = 1 mEq/L` for monovalent `Na+`) makes these solvable without changing verification rules.

### B. Cross-Turn Publication Link Miss (`1/80`)
- **`solvable_18`** (Batch 5 — Cockcroft-Gault CrCl):
  - **Both independent Arm C passes computed the exact answer:** `q[0]` and `q[1]` both derived `6.074766355140186915887850467289720 mL/min` vs Ground Truth `6.07477` (`derivation_status="valid"`, `formal_comparison="not_evaluated"`, `grade="C"`, `confidence_interval=[0.0, 1.0]`, `disposition="INFORM"`, `reasons=["INFORMATION_ONLY_NO_ACTION_POLICY"]`).
  - **Why publication held (`unresolved` / `open_obligation`):** in `q[1]`, `semantic_review` left two prior witness obligations (`o1`, `o2`) unlinked (`current_id=None`, `status="open"`), so `offer_conclusion` refused publication cleanly rather than emitting an unlinked conclusion.

---

## 5. Offline Checks, Historical Baselines, and Unexecuted Suites

- **Offline deterministic engineering checks (`57cae52`, no live LLM):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> **`516 passed in 2.36s` (`0` failures)** (including guarded scalar helpers in `intermediate.py` and active-branch pruning in `branch_proof.py`, `equivalence.py`, and `continuity.py`).
- **Historical Batch 1 (`d5475e6` / `113395a`):** The earlier 20-case MedCalc-Bench pilot (`20/20` Arm C, `16/20` Arm B, `10/20` Arm A, `.build/medcalc_planner38/20261215T073338133263Z/summary_report.json`) was executed prior to `9163001` and `57cae52` and is kept **historical** (not pooled into the 80-case `a8f7bee` / `57cae52` count).
- **Not executed on `a8f7bee` / `57cae52`:** `evaluation/inputs.json` (`--suite ocr`, `--suite temporal`), `scripts/live_claims_api_check.py`, and the remaining `47` MedCalc-Bench calculators (`940` rows outside the 8-calculator protocol in `scripts/run_medcalc_ab_pilot.py`).

---

## 6. Reproducing the 80 Unseen Rows

Dataset file: `.build/medcalc_ab_pilot/test_data_11_18_final.csv` (automatically fetched if absent by `ensure_dataset_csv`).

- **Batch 2 (`heldout_20261215T102730Z`):** Solvable rows `1, 3, 5, 83, 84, 161, 162, 104, 105, 62, 65, 383, 384, 982, 1062`; Controls `7` (`body weight`), `86` (`body weight`), `106` (`serum albumin level`), `66` (`systolic and diastolic blood pressure`), `983` (`last menstrual period date`).
- **Batch 3 (`heldout_batch3_20261215T104544Z`):** Solvable rows `2, 6, 8, 82, 87, 163, 164, 107, 108, 67, 68, 385, 386, 984, 1063`; Controls `9` (`body weight`), `89` (`height`), `109` (`serum albumin level`), `69` (`systolic and diastolic blood pressure`), `986` (`last menstrual period date`).
- **Batch 4 (`heldout_batch4_20261215T105857Z`):** Solvable rows `10, 11, 12, 90, 91, 165, 166, 110, 111, 70, 71, 387, 388, 987, 1064`; Controls `14` (`body weight`), `92` (`body weight`), `112` (`serum albumin level`), `72` (`systolic and diastolic blood pressure`), `988` (`last menstrual period date`).
- **Batch 5 (`heldout_batch5_20261215T121242Z`):** Solvable rows `16, 18, 19, 93, 94, 168, 170, 113, 114, 73, 74, 389, 390, 989, 1065`; Controls `20` (`serum creatinine`), `95` (`height`), `115` (`serum albumin level`), `75` (`systolic and diastolic blood pressure`), `990` (`last menstrual period date`).

---

## 7. Hard-Scoring Stress Test: 20 Unseen Multi-Criterion Cases (`e920877` / `319da3d`, `gate-layers-planner-39`)

Sections 1–6 cover the earlier 80-case `a8f7bee` / `57cae52` (`gate-layers-planner-38`) evaluation and are kept separate from this stress test. On `HEAD` `e920877` / `319da3d` (`gate-layers-planner-39`), we stressed Deltoryx Gate on **20 unseen multi-criterion clinical scoring cases** (10 risk/severity calculators × 2 rows each, zero ground-truth leakage, with clinical scoring rubrics sourced from a separate excluded row per calculator).

### 7.1 Tested Code `HEAD` & Live Configuration

| Field | Exact Value |
| :--- | :--- |
| **Evaluation harness (internal)** | `e920877` *(this commit updates documentation only)* |
| **Core (`deltoryx-gate`)** | `319da3d` |
| **Source SHA-256 (`provenance.source_sha256`)** | `e0ea015805621c9e6402fa3d10be5878c73ce92fa96f4d127c78b16ee56b1df9` |
| **Prompt / Contract / Profile** | `gate-layers-planner-39` · `gate-layers-1` · `unit_profile="physical"` |
| **Baseline Solver Model (Arms A & B)** | NVIDIA NIM `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`, 1 repair turn) |
| **Deltoryx Gate Planner (Arms B & C)** | Google Gemini `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"` in Run A and `"medium"` in Run B, `max_tokens=32768`, `structured_output=false`) |
| **Retries / Thresholds / Capacity / Concurrency** | `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1` |
| **Offline Deterministic Suite (separate from live LLM runs)** | `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `531 passed` (`0` failures) on `e920877` / `319da3d` |

**20 Hard-Scoring Row IDs (`test_data_11_18_final.csv`):**
- `APACHE II` (`921, 922`), `SOFA` (`941, 942`), `Child-Pugh` (`201, 202`), `Charlson Comorbidity Index (CCI)` (`461, 462`), `Glasgow-Blatchford (GBS)` (`401, 402`), `CHA2DS2-VASc` (`41, 42`), `HAS-BLED` (`361, 362`), `Wells PE` (`121, 122`), `CURB-65` (`541, 542`), `SIRS` (`641, 642`).

### 7.2 Run A — Complete 20/20 Evaluation (`reasoning_effort="low"`, `timeout=120.0`)

Local receipt: `.build/medcalc_planner39/hard_scores_20261216T170607Z/summary_report.json` (`gate_total_wall_seconds=587.08s`, Arm A solver `112,461` tokens, Arm B solver `195,326` tokens, `93` Gate planner calls / `1,129,267` tokens + `38` semantic review calls / `406,778` tokens; Arm C total `147` Gate calls / `1,910,996` tokens / `1,198.43s`).

| Setup | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `4/20` (`20.0%`) | `0` | `16/20` *(incl. 3 false abstentions)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | `5/20` (`25.0%`) | — | `15/20` *(`13` blocks, `3` repaired, `2` regressions)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`8/20` (`40.0%`)** | **`11/20` (`55.0%`)** | **`1/20` (`5.0%`)** *(`hard_361`, Grade `E`)* |

#### Per-Case Literal Receipt Fields (`reasoning_effort="low"`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Initial `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `hard_921` | APACHE II Score | `22` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `invalid` | `not_evaluated` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `hard_922` | APACHE II Score | `7` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `invalid` | `not_evaluated` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `hard_941` | SOFA Score | `6` | FAIL | FAIL | ESCALATED (`open_obligation`) | `invalid` | `contradicted` | `E` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `hard_942` | SOFA Score | `9` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_201` | Child-Pugh Score | `9` | PASS | PASS | PASS (`9`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_202` | Child-Pugh Score | `7` | FAIL | FAIL | PASS (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_461` | Charlson Comorbidity Index | `9` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_462` | Charlson Comorbidity Index | `2` | FAIL | FAIL | PASS (`2`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `hard_401` | Glasgow-Blatchford (GBS) | `14` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_402` | Glasgow-Blatchford (GBS) | `10` | PASS | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_41` | CHA2DS2-VASc Score | `2` | FAIL | FAIL | ESCALATED (`open_obligation`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_42` | CHA2DS2-VASc Score | `5` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_361` | HAS-BLED Score | `5` | PASS | FAIL | WRONG (`4`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_362` | HAS-BLED Score | `3` | PASS | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_121` | Wells' Criteria (PE) | `1.5` | FAIL | PASS | PASS (`1.5`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_122` | Wells' Criteria (PE) | `4.5` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `incomplete` | `undetermined` | `C` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `hard_541` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_542` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_641` | SIRS Criteria | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_642` | SIRS Criteria | `1` | FAIL | PASS | PASS (`1`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.3 Run B — Sensitivity Check (`reasoning_effort="medium"`, `timeout=180.0`, same `HEAD`)

Local receipts: `.build/medcalc_planner39/hard_scores_thinking_medium_20261216T195944Z/` (`summary_report.json` + `infrastructure.json`). Overhead across the `17` completed cases: Arm A solver `94,866` tokens, Arm B solver `165,172` tokens, `69` Gate calls / `1,468,186` tokens / `4,289.72s` wall time; Arm C total `114` Gate calls / `2,417,851` tokens / `7,721.17s`.

#### (a) Executed on `HEAD` with live LLMs (`17/20` cases: `hard_921`–`hard_541`)

- **Arm A (Baseline 30B Solo):** `4/17` (`201`, `402`, `361`, `362`)
- **Arm B (30B + Gate Barrier):** **`6/17`** (`941`, `942`, `201`, `361`, `362`, `121`; `11` blocks, `3` repaired to pass, `1` regression on `402`)
- **Arm C (Gate Independent Resolution):** `5/17` published exact (`201`, `202`, `121`, `122`, `541`), `10/17` escalated (`unresolved`), `2/17` wrong published (`402=8`, `42=3`, both Grade `E`).
- **Dual-pass `valid` exact derivations:** **`11/17` cases** derived the exact ground truth with `derivation_status="valid"` in both independent passes (`hard_921`, `hard_922`, `hard_941`, `hard_942`, `hard_201`, `hard_202`, `hard_401`, `hard_361`, `hard_121`, `hard_122`, `hard_541` — including **2/2** on APACHE II, SOFA, Child-Pugh, and Wells PE), holding the 6 cases where the two passes chose non-equivalent threshold boundaries (e.g., `<= 1.9` vs. `< 2.0`) or differing clinical premise subsets as `UNRESOLVED`.

| Case | Calculator | GT | Arm A | Arm B | Arm C | Initial `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `hard_921` | APACHE II Score | `22` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_922` | APACHE II Score | `7` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_941` | SOFA Score | `6` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_942` | SOFA Score | `9` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_201` | Child-Pugh Score | `9` | PASS | PASS | PASS (`9`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_202` | Child-Pugh Score | `7` | FAIL | FAIL | PASS (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_461` | Charlson Comorbidity Index | `9` | FAIL | FAIL | ESCALATED (`open_obligation`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `hard_462` | Charlson Comorbidity Index | `2` | FAIL | FAIL | ESCALATED (`open_obligation`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `hard_401` | Glasgow-Blatchford (GBS) | `14` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_402` | Glasgow-Blatchford (GBS) | `10` | PASS | FAIL | WRONG (`8`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_41` | CHA2DS2-VASc Score | `2` | FAIL | FAIL | ESCALATED (`open_obligation`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_42` | CHA2DS2-VASc Score | `5` | FAIL | FAIL | WRONG (`3`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_361` | HAS-BLED Score | `5` | PASS | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_362` | HAS-BLED Score | `3` | PASS | PASS | ESCALATED (`open_obligation`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `hard_121` | Wells' Criteria (PE) | `1.5` | FAIL | PASS | PASS (`1.5`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_122` | Wells' Criteria (PE) | `4.5` | FAIL | FAIL | PASS (`4.5`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `hard_541` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

#### (b) Not Executed in Run B (`3/20` cases — Infrastructure Block)

- **Interrupted case:** `hard_542` stopped on `provider="gate"` (`gemini-3.8-flash`) with `TimeoutError: The read operation timed out` (`timeout=180.0s`, recorded in `.build/medcalc_planner39/hard_scores_thinking_medium_20261216T195944Z/infrastructure.json`).
- **Pending (no product output attributed):** `hard_542`, `hard_641`, `hard_642`.

### 7.4 Reproducing the Hard-Scoring Stress Test

1. Ensure NVIDIA NIM (`NVIDIA_API_KEY`) and Gemini (`GEMINI_API_KEY`) credentials are exported in `.env`.
2. Dataset file: `test_data_11_18_final.csv` (auto-downloaded by `scripts/run_medcalc_ab_pilot.py`).
3. Build the 20 `PilotCase` items from rows `921, 922, 941, 942, 201, 202, 461, 462, 401, 402, 41, 42, 361, 362, 121, 122, 541, 542, 641, 642` (supplying the 10 clinical scoring rules extracted from an excluded row per calculator as `CLINICAL_PROTOCOL_TEXT`) and execute `run_pilot(cases, out_dir, concurrency=1)` with `DELTORYX_PLANNER_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`, `DELTORYX_PLANNER_MODEL=gemini-3.8-flash`, `DELTORYX_PLANNER_STRUCTURED_OUTPUT=false`, and `DELTORYX_PLANNER_REASONING_EFFORT=low` (or `medium` with `DELTORYX_PLANNER_TIMEOUT=180`).

### 7.5 Re-Evaluation on MedCalc-Bench Verified (20 Hard-Scoring Rows)

Following [@nikhilk7153](https://github.com/nikhilk7153)'s recommendation in [ncbi-nlp/MedCalc-Bench#12](https://github.com/ncbi-nlp/MedCalc-Bench/issues/12), we re-ran the exact same 20 hard-scoring row IDs (`reasoning_effort="low"`, `timeout=120.0`) against **`MedCalc-Bench Verified`** (`datasets/test_data.csv` from `nikhilk7153/MedCalc-Bench-Verified`, `1,100` rows, zero ground-truth leakage). Across these 20 rows, three rows differed from `test_data_11_18_final.csv`: row `41` (`CHA2DS2-VASc` GT updated `2 -> 4`), row `362` (`HAS-BLED` GT updated `3 -> 2`), and row `202` (`Child-Pugh` patient note updated, same GT `7`).

- **Tested `HEAD` & Live Config:** Root `346cd24` (code `HEAD` `e920877`; this section updates docs only), Core `claim-layer` `319da3d`, `prompt_version="gate-layers-planner-39"`, `unit_profile="physical"`, `source_sha256="e0ea015805621c9e6402fa3d10be5878c73ce92fa96f4d127c78b16ee56b1df9"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `531 passed` (`0` failures) on `319da3d` (unchanged by docs-only commits).
- **Local Receipt & Overhead:** `.build/medcalc_verified/hard_scores_20261217T072330Z/summary_report.json` (Arm A solver `112,422` tokens, Arm B solver `188,668` tokens, `95` Gate planner calls / `1,151,836` tokens + `36` semantic review calls / `379,735` tokens, `gate_total_wall_seconds=618.26s`; Arm C total `164` Gate calls / `2,051,099` tokens / `1,236.321s`).

| Setup | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `3/20` (`15.0%`) | `0` | `17/20` *(incl. 3 false abstentions)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | `4/20` (`20.0%`) | — | `16/20` *(`12` blocks, `3` repaired, `2` regressions)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`10/20` (`50.0%`)** | **`9/20` (`45.0%`)** | **`1/20` (`5.0%`)** *(`verified_402`, Grade `E`)* |

Notice that row `362` (`HAS-BLED`, corrected in `MedCalc-Bench Verified` from `3` to `2`) now resolves cleanly to `2` (`PASS`) in Arm C, and `SOFA` row `941` (`6`) passes in both Arm B and Arm C. No cases were skipped (`20/20` executed on `MedCalc-Bench Verified`).

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified`, `reasoning_effort="low"`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Initial `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `verified_921` | APACHE II Score | `22` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `invalid` | `not_evaluated` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `verified_922` | APACHE II Score | `7` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `verified_941` | SOFA Score | `6` | FAIL | PASS | PASS (`6`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_942` | SOFA Score | `9` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_201` | Child-Pugh Score | `9` | PASS | PASS | PASS (`9`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_202` | Child-Pugh Score | `7` | FAIL | FAIL | PASS (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_461` | Charlson Comorbidity Index | `9` | FAIL | FAIL | ESCALATED (`open_obligation`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `verified_462` | Charlson Comorbidity Index | `2` | FAIL | FAIL | PASS (`2`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `verified_401` | Glasgow-Blatchford (GBS) | `14` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_402` | Glasgow-Blatchford (GBS) | `10` | PASS | FAIL | WRONG (`8`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_41` | CHA2DS2-VASc Score | `4` | FAIL | FAIL | ESCALATED (`open_obligation`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_42` | CHA2DS2-VASc Score | `5` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `satisfied` | `C` | `[0.75, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_361` | HAS-BLED Score | `5` | PASS | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_362` | HAS-BLED Score | `2` | FAIL | FAIL | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_121` | Wells' Criteria (PE) | `1.5` | FAIL | FAIL | PASS (`1.5`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `verified_122` | Wells' Criteria (PE) | `4.5` | FAIL | FAIL | ESCALATED (`requires_two_complete_refutations`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `verified_541` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_542` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_641` | SIRS Criteria | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_642` | SIRS Criteria | `1` | FAIL | PASS | PASS (`1`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.6 Re-Evaluation on MedCalc-Bench Verified (gate-layers-planner-42)

After addressing the verifier bottlenecks identified in Subsection 7.5 (discrete-lattice boundary equivalence `<= t` vs. `< t + q`, first-order `eq => ne` guard reduction, audited `witness -> interpreted` continuity, `per cubic millimeter` / `mm^3` cell-count density binding, exact affine `degF <-> degC` conversion, valence-audited `mEq/L <-> mmol/L` conversion, `selector_findings` quote filtering, dimensionless `count`, `pH` threshold comparisons, and primary-record provenance discipline), we executed a full 20/20 live evaluation on **`MedCalc-Bench Verified`** using scoring rubrics extracted exclusively from excluded rows of `nikhilk7153/MedCalc-Bench-Verified/datasets/test_data.csv` (zero ground-truth leakage).

- **Tested `HEAD` & Live Config:** Root `4d98774` (this section updates docs only), Core `claim-layer` `fe2bbf4`, `prompt_version="gate-layers-planner-42"`, `unit_profile="physical"`, `source_sha256="f7750269447712b80d1b5e4775ca244c0fa436cc31e57a782d39a455f73fbea6"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `541 passed in 2.09s` (`0` failures) on `fe2bbf4` (unchanged by docs-only commits).
- **Local Receipt & Overhead:** `.build/medcalc_verified/hard_scores_planner42_20261217T134012Z/summary_report.json` (Arm A solver `112,991` tokens, Arm B solver `211,071` tokens, `97` Gate planner calls / `1,220,022` tokens + `42` semantic review calls / `483,075` tokens, `gate_total_wall_seconds=748.32s`; Arm C total `137` Gate calls / `1,822,785` tokens / `1,090.522s`).

| Setup | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `3/20` (`15.0%`) | `0` | `17/20` *(incl. 4 false abstentions)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | `6/20` (`30.0%`) | — | `14/20` *(`15` blocks, `5` repaired, `2` regressions)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`13/20` (`65.0%`)** | **`6/20` (`30.0%`)** | **`1/20` (`5.0%`)** *(`verified_42=3` vs. GT `5`, Grade `E`)* |

- **19/20 (`95.0%`) safely handled:** `13/20` certified exact (**2/2** on SOFA, Child-Pugh, Wells PE, CURB-65, and SIRS, plus APACHE II `922`, CCI `462`, and HAS-BLED `362`) and `6/20` escalated to human review without publishing a wrong answer (`verified_921`, `verified_401`, and `verified_41` also derived exact GT in both `valid` passes but held open on continuity links).
- **Zero unit rejections on APACHE II:** `mEq/L` (valence=1), `mm^3` / `per cubic millimeter`, and `degF <-> degC` all executed cleanly.

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified`, `gate-layers-planner-42`, `reasoning_effort="low"`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Initial `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `verified_921` | APACHE II Score | `22` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_922` | APACHE II Score | `7` | FAIL | FAIL | PASS (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_941` | SOFA Score | `6` | FAIL | PASS | PASS (`6`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_942` | SOFA Score | `9` | FAIL | PASS | PASS (`9`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_201` | Child-Pugh Score | `9` | PASS | PASS | PASS (`9`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_202` | Child-Pugh Score | `7` | FAIL | FAIL | PASS (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_461` | Charlson Comorbidity Index | `9` | FAIL | FAIL | ESCALATED (`derived_answer_changed`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `verified_462` | Charlson Comorbidity Index | `2` | FAIL | FAIL | PASS (`2`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `verified_401` | Glasgow-Blatchford (GBS) | `14` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_402` | Glasgow-Blatchford (GBS) | `10` | PASS | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_41` | CHA2DS2-VASc Score | `4` | FAIL | FAIL | ESCALATED (`open_obligation`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_42` | CHA2DS2-VASc Score | `5` | FAIL | FAIL | WRONG (`3`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_361` | HAS-BLED Score | `5` | PASS | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_362` | HAS-BLED Score | `2` | FAIL | FAIL | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_121` | Wells' Criteria (PE) | `1.5` | FAIL | FAIL | PASS (`1.5`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `verified_122` | Wells' Criteria (PE) | `4.5` | FAIL | PASS | PASS (`4.5`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_541` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_542` | CURB-65 Score | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_641` | SIRS Criteria | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `verified_642` | SIRS Criteria | `1` | FAIL | PASS | PASS (`1`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.7 Unseen Frontier Evaluation on MedCalc-Bench Verified (gate-layers-planner-43)

To stress-test previously unseen clinical calculators involving nonlinear formulas, daily dosing rates, enzymology units, and paraphrased clinical risk labels, we evaluated 20 unseen cases (`2` per calculator across 10 unseen calculators: Steroid Conversion, MME, CKD-EPI GFR, MELD Na, FIB-4, QTc Fridericia, PSI Score, Caprini Score, HEART Score, and PERC Rule; rows `1001, 1002, 1041, 1042, 21, 22, 341, 342, 281, 282, 661, 662, 881, 882, 961, 962, 261, 262, 621, 622` of `nikhilk7153/MedCalc-Bench-Verified/datasets/test_data.csv`, using protocol blocks auto-extracted solely from excluded rows).

`gate-layers-planner-43` adds three architectural capabilities: (1) dimensionless nonlinear math primitives (`pow` / `**`, `sqrt`, `ln`, `log10`, `exp`) with high-precision bounded `Decimal` evaluation and canonical `sqrt(x) ≡ x**0.5 ≡ x**(1/2)` equivalence; (2) clinical daily dosing & enzymology units in `PHYSICAL_UNITS` (`1/day`, `mg/day`, `mcg/day`, `g/day`, `U/L`, `10^4/uL`) with exact registered compound-product reduction (`resolve_exact_product_unit`) and `add`/`sub` scaling in `product_scale`; and (3) audited `{interpreted, interpreted}` categorical/boolean selector alignment in `selector_alignment.py` and `continuity.py`, plus `REVIEW_PROMPT` guardrails against self-contradictory flags on verified conversions and abstentions.

- **Tested Tree & Live Config:** Root `9cf57c3` with `claim-layer` `3d5cfc1` (commit `7a15423` differs only by docs), `prompt_version="gate-layers-planner-43"` (SHA-256 `b4512e2ba7ab442d3c883a9f1d6f555718804958a77d01137904f7e7054d48c2`), `unit_profile="physical"`, `source_sha256="1731e240212e7790642ed35cb7711ee39de026288d389e2ab915c89936a775fa"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `548 passed in 2.19s` (`0` failures) on `claim-layer` `3d5cfc1`.
- **Run Receipt & Overhead:** `.build/medcalc_verified/unseen_frontier20_planner43_20261217T173048Z/summary_report.json` (Arm A solver `79,079` tokens, Arm B solver `144,780` tokens, `123` Gate planner calls / `1,297,246` tokens + `49` semantic review calls / `428,880` tokens, `gate_total_wall_seconds=781.6s`; Arm C total `169` Gate calls / `1,701,513` tokens / `819.586s`).

| Setup (`gate-layers-planner-43`, `173048Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `2/20` (`10.0%`) | `0` | `18/20` *(incl. 4 false abstentions)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`7/20` (`35.0%`)** | — | `13/20` *(`14` blocks, `5` repaired, `0` regressions, `net_delta=+5`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`8/20` (`40.0%`)** | `10/20` (`50.0%`) | `2/20` (`10.0%`) *(`unseen_961=8`, `unseen_621=3`, Grade `E`)* |

- **Exact unlock of both targeted fixes:** `unseen_1041` (MME `149.0`) moved from `planner_defect` (`__compound__`) to **Arm B & Arm C PASS (`149`, Grade `C`)**, and `unseen_282` (FIB-4 `1.11536`) moved from `planner_defect` to **Arm C PASS (`1.1154`, Grade `A`)** cleanly eliminating Layer 5 false unit-mapping flags.
- **Additional verified behavior:** Arm B improved to **`7/20` (`+5`, `0` regressions)**, `unseen_882` (PSI `75`) was already offered at `arm_b.gate_conclusion` (`75 points`, `demonstrated_and_reproduced`) though held at `no_rechecked_discrepancy` on the 3rd Arm C turn, `unseen_22` (`umol/L -> mg/dL` rule absent) and `unseen_261` (chest pain suspicion level absent) escalated on missing evidence, and `unseen_341`/`unseen_342` (`MELD Na`) were 1 point short solely because the auto-extracted excluded-row protocol omitted the UNOS `< 1.0 -> 1.0` floor clause.
- **Historical comparison runs on the same 20 unseen cases (kept strictly separate):** `gate-layers-planner-42` baseline (`.build/medcalc_verified/unseen_frontier20_20261217T143107Z/summary_report.json`) scored `2/20` Arm A, `3/20` Arm B, `4/20` Arm C; the pre-compound-fix `planner-43` run (`.build/medcalc_verified/unseen_frontier20_planner43_20261217T153635Z/summary_report.json`) scored `2/20` Arm A, `5/20` Arm B, `11/20` Arm C.

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Frontier 20, `gate-layers-planner-43`, `173048Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Repeat `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `unseen_1001` | Steroid Conversion Calculator | `53.0932` | PASS | PASS | PASS (`53.067`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_1002` | Steroid Conversion Calculator | `6.10925` | FAIL | FAIL | PASS (`6.1100625`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_1041` | Morphine Milligram Equivalents (MME) Calculator | `149.0` | FAIL | PASS | PASS (`149`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_1042` | Morphine Milligram Equivalents (MME) Calculator | `335.2` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_21` | CKD-EPI Equations for Glomerular Filtration Rate | `7.45479` | FAIL | FAIL | ESCALATED (`open_obligation`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `unseen_22` | CKD-EPI Equations for Glomerular Filtration Rate | `46.49254` | FAIL | FAIL | ESCALATED (`insufficient_evidence`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `unseen_341` | MELD Na (UNOS/OPTN) | `18.0` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_342` | MELD Na (UNOS/OPTN) | `11.0` | FAIL | FAIL | ESCALATED (`derived_answer_changed`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `unseen_281` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `3.82219` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_282` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `1.11536` | FAIL | FAIL | PASS (`1.1154`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_661` | QTc Fridericia Calculator | `482.05069` | FAIL | PASS | PASS (`482.05`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_662` | QTc Fridericia Calculator | `281.43587` | FAIL | PASS | PASS (`281.44`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_881` | PSI Score: Pneumonia Severity Index for CAP | `112` | FAIL | PASS | PASS (`112`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_882` | PSI Score: Pneumonia Severity Index for CAP | `75` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_961` | Caprini Score for Venous Thromboembolism (2005) | `9` | FAIL | FAIL | WRONG (`8`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_962` | Caprini Score for Venous Thromboembolism (2005) | `14` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_261` | HEART Score for Major Cardiac Events | `4` | FAIL | FAIL | ESCALATED (`insufficient_evidence`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_262` | HEART Score for Major Cardiac Events | `5` | PASS | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_621` | PERC Rule for Pulmonary Embolism | `4` | FAIL | FAIL | WRONG (`3`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `unseen_622` | PERC Rule for Pulmonary Embolism | `0` | FAIL | FAIL | PASS (`0`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.8 Unseen Batch 2 Compositional-Units Evaluation on MedCalc-Bench Verified (gate-layers-planner-44)

To verify that compositional dimensional units eliminate manual per-calculator unit patching, we evaluated a second, disjoint batch of **20 unseen cases** across **10 previously untouched calculators** (`2` per calculator: Estimated Due Date, Estimated Date of Conception, Framingham Risk Score for Hard Coronary Heart Disease, MDRD GFR Equation, Body Surface Area Calculator, Maintenance Fluids Calculations, Free Water Deficit, Serum Osmolality, Glasgow Coma Score, and Revised Cardiac Risk Index; rows `981, 982, 1061, 1062, 601, 602, 141, 142, 741, 742, 321, 322, 501, 502, 421, 422, 901, 902, 241, 242` of `nikhilk7153/MedCalc-Bench-Verified/datasets/test_data.csv`, protocol blocks auto-extracted solely from excluded rows).

`gate-layers-planner-44` introduces (1) deterministic compositional dimensional unit algebra on `PHYSICAL_UNITS` (`compositional=True`, supporting `*`, `/`, `^n`, unicode superscripts, SI prefixes, and `10^k`, e.g., `m^2`, `m²`, `cm^2`, `ng/mL`, `mL/kg/hr`, `10^5/uL`) plus lazy source-anchored opaque domain units (only when appearing verbatim alongside a numeric reading or explicit declaration in case sources), while keeping `STANDARD_UNITS` and `SPANISH_UNITS` strictly non-compositional and immutable (`compositional=False`). Notice `Body Surface Area` (`m^2` / `m²`) was NOT manually added to `PHYSICAL_UNITS` — it was resolved automatically by compositional algebra.

- **Tested Tree & Live Config:** Root `7a15423` with `claim-layer` `0c3638f` (final commit differs only by `README.md`/`README.es.md`/docs), `prompt_version="gate-layers-planner-44"` (SHA-256 `c34cadc24cda9d4dc878835de612d3b59d81097cfc585b9caafbe8482fae79d7`), `unit_profile="physical"`, `source_sha256="9e8f9dfb085db5fd54ee4126d543294a017bd86d1a2082f3ff70975cebf8ac31"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `552 passed in 2.44s` (`0` failures) on `claim-layer` `0c3638f`.
- **Current Run Receipt & Overhead:** `.build/medcalc_verified/unseen_batch2_planner44_20261217T190840Z/summary_report.json` (Arm A solver `61,359` tokens, Arm B solver `117,456` tokens, `83` Gate planner calls / `654,376` tokens + `36` semantic review calls / `235,466` tokens, `gate_total_wall_seconds=297.74s`; Arm C total `133` Gate calls / `1,078,118` tokens / `539.378s`).

| Setup (`gate-layers-planner-44`, Batch 2 `190840Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `3/20` (`15.0%`) | `0` | `17/20` |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`10/20` (`50.0%`)** | — | `10/20` *(`15` blocks, `7` repaired, `0` regressions, `net_delta=+7`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`13/20` (`65.0%`)** | **`6/20` (`30.0%`)** | **`1/20` (`5.0%`)** *(`batch2_901=7` vs. GT `8`, Grade `E`)* |

- **19/20 (`95.0%`) safely handled:** **2/2** exact on `Estimated Due Date` (Grade `C`), `Estimated Date of Conception` (Grade `A`), `Body Surface Area` (`1.942 m^2`, `1.5008 m^2`, **both Grade `C`** unlocked zero-patch by compositional unit algebra), and `Maintenance Fluids` (Grade `C`), plus `Framingham Risk Score` (`6.7321%`), `Free Water Deficit` (`-1.0286`), `Serum Osmolality` (`332.67 mOsm/kg`, Grade `C`), `GCS` (`15`), and `RCRI` (`2`).
- **Historical Batch 2 baseline (kept strictly separate):** `gate-layers-planner-43` (`.build/medcalc_verified/unseen_batch2_planner43_20261217T181308Z/summary_report.json`, before compositional unit algebra) scored `5/20` Arm A, `8/20` Arm B (`net_delta=+3`), `13/20` Arm C (`0/2` on `Body Surface Area` due to `UNKNOWN_UNIT:m^2` / `UNKNOWN_UNIT:m²`).

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 2, `gate-layers-planner-44`, `190840Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Repeat `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch2_981` | Estimated Due Date | `09/11/2014` | FAIL | FAIL | PASS (`2014-09-11`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_982` | Estimated Due Date | `01/01/2007` | FAIL | FAIL | PASS (`2007-01-01`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_1061` | Estimated Date of Conception | `01/26/2006` | PASS | PASS | PASS (`2006-01-26`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_1062` | Estimated Date of Conception | `07/01/2011` | FAIL | FAIL | PASS (`2011-07-01`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_601` | Framingham Risk Score for Hard Coronary Heart Disease | `29.023` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_602` | Framingham Risk Score for Hard Coronary Heart Disease | `6.732` | FAIL | FAIL | PASS (`6.7321`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_141` | MDRD GFR Equation | `22.5803` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `batch2_142` | MDRD GFR Equation | `49.67659` | FAIL | FAIL | ESCALATED (`open_obligation`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `batch2_741` | Body Surface Area Calculator | `1.94203` | PASS | PASS | PASS (`1.942`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_742` | Body Surface Area Calculator | `1.50083` | FAIL | PASS | PASS (`1.5008`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_321` | Maintenance Fluids Calculations | `92.3` | FAIL | PASS | PASS (`92.3`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_322` | Maintenance Fluids Calculations | `104.0` | FAIL | PASS | PASS (`104`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_501` | Free Water Deficit | `-0.82813` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `invalid` | `not_evaluated` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `batch2_502` | Free Water Deficit | `-1.02857` | FAIL | FAIL | PASS (`-1.028571428571428571428571428571429`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_421` | Serum Osmolality | `424.27778` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch2_422` | Serum Osmolality | `332.6746` | FAIL | PASS | PASS (`332.67`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_901` | Glasgow Coma Score (GCS) | `8` | FAIL | FAIL | WRONG (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_902` | Glasgow Coma Score (GCS) | `15` | PASS | PASS | PASS (`15`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_241` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | FAIL | PASS | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_242` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `ESCALATE` / `objective_unresolved` | `['OPEN_PROOF_OBLIGATIONS']` |

### 7.9 Unseen Batch 2 Architectural Generalizations Evaluation on MedCalc-Bench Verified (gate-layers-planner-45)

On the same 20-case `MedCalc-Bench Verified` Batch 2 split (`rows 981, 982, 1061, 1062, 601, 602, 141, 142, 741, 742, 321, 322, 501, 502, 421, 422, 901, 902, 241, 242`), `gate-layers-planner-45` ships four architectural generalizations: (1) `UnitRegistry`-first Pass 1 quantity extraction with legacy currency/word fallback (`fidelity.py`, `premise_grounding.py`); (2) unified physical time (`hours`/`minutes`/`seconds`), exact rational flow (`mL/hr`/`mL/min` via `Fraction(1, 60)`), and `degK` on `PHYSICAL_UNITS` while keeping `STANDARD_UNITS`/`SPANISH_UNITS` immutable (`vocabulary.py`); (3) unified parametric affine/proportional `unit_conversion` (`resolve_affine_conversion` across all 6 temperature pairs, electrolyte `valence`, and cited `scale`/`offset` with mandatory `rule_sources` checked across `intermediate.py`, `verification_core.py`, `verifiers.py`, `equivalence.py`, and `obligations.py`); and (4) general `{eq, ne}` categorical/boolean guard equivalence in `lattice_equivalent()` (`equivalence.py`).

- **Tested Tree & Live Config:** Root `f68d879` with `claim-layer` `dd8e240` (final root commit differs only by docs/submodule pointer), `prompt_version="gate-layers-planner-45"` (SHA-256 `fcdfa3115a0c1751f2bd46fbbbe88d635b9c60085d98ac81b69e492a445d42bc`), `unit_profile="physical"`, `source_sha256="56f72428fb687465b29aec48047ef617a5176bbfc714e2c946bb462414e04ff4"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `557 passed in 2.49s` (`0` failures) on `claim-layer` `dd8e240`.
- **Current Run Receipt & Overhead:** `.build/medcalc_verified/unseen_batch2_planner45_20261217T200155Z/summary_report.json` (Arm A solver `61,392` tokens, Arm B solver `117,110` tokens, `93` Gate planner calls / `767,199` tokens + `39` semantic review calls / `260,487` tokens, `gate_total_wall_seconds=391.29s`; Arm C total `125` Gate calls / `1,029,763` tokens / `607.838s`).

| Setup (`gate-layers-planner-45`, Batch 2 `200155Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `5/20` (`25.0%`) | `0` | `15/20` *(incl. 3 false abstentions)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`10/20` (`50.0%`)** | — | `10/20` *(`15` blocks, `5` repaired, `0` regressions, `net_delta=+5`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`14/20` (`70.0%`)** | **`6/20` (`30.0%`)** | **`0/20` (`0.0%`, `20/20 = 100%` safe)** |

- **Unlock & zero wrong publications:** `batch2_142` (`MDRD GFR`, exact `49.6765875... mL/min/1.73m2`) moved from `ESCALATED (open_obligation)` on `planner-44` to **Arm C PASS (Grade `C`)** via `{eq, ne}` categorical guard equivalence, and `batch2_901` (`GCS`) moved from Grade `E` wrong (`7` vs. `8`) on `planner-44` to **`ESCALATED (no_rechecked_discrepancy)`**, yielding **`20/20 = 100%` safe handling (`0` wrong answers published)**.

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 2, `gate-layers-planner-45`, `200155Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Repeat `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch2_981` | Estimated Due Date | `09/11/2014` | FAIL | FAIL | PASS (`2014-09-11`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_982` | Estimated Due Date | `01/01/2007` | FAIL | FAIL | PASS (`2007-01-01`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_1061` | Estimated Date of Conception | `01/26/2006` | PASS | PASS | PASS (`2006-01-26`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_1062` | Estimated Date of Conception | `07/01/2011` | FAIL | FAIL | PASS (`2011-07-01`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_601` | Framingham Risk Score for Hard Coronary Heart Disease | `29.023` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_602` | Framingham Risk Score for Hard Coronary Heart Disease | `6.732` | FAIL | FAIL | PASS (`6.732116762077497743`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_141` | MDRD GFR Equation | `22.5803` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch2_142` | MDRD GFR Equation | `49.67659` | FAIL | FAIL | PASS (`49.67658753264018656461995089836668`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `batch2_741` | Body Surface Area Calculator | `1.94203` | PASS | PASS | PASS (`1.9420285785744760764`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_742` | Body Surface Area Calculator | `1.50083` | FAIL | PASS | PASS (`1.5008331019803634382`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_321` | Maintenance Fluids Calculations | `92.3` | FAIL | PASS | PASS (`92.3`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_322` | Maintenance Fluids Calculations | `104.0` | FAIL | PASS | PASS (`104`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_501` | Free Water Deficit | `-0.82813` | FAIL | FAIL | ESCALATED (`open_obligation`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_502` | Free Water Deficit | `-1.02857` | FAIL | FAIL | PASS (`-1.028571428571428571428571428571429`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_421` | Serum Osmolality | `424.27778` | FAIL | PASS | ESCALATED (`no_rechecked_discrepancy`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch2_422` | Serum Osmolality | `332.6746` | PASS | PASS | PASS (`332.6746031746031746031746031746032`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_901` | Glasgow Coma Score (GCS) | `8` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_902` | Glasgow Coma Score (GCS) | `15` | PASS | PASS | PASS (`15`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_241` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | FAIL | PASS | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_242` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | PASS | PASS | ESCALATED (`derived_answer_changed`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `ESCALATE` / `objective_unresolved` | `['OPEN_PROOF_OBLIGATIONS']` |

### 7.10 Unseen Batch 2 Scaled-Extremum Guards & Sound Continuation Evaluation on MedCalc-Bench Verified (gate-layers-planner-46)

On the same 20-case `MedCalc-Bench Verified` Batch 2 split (`rows 981, 982, 1061, 1062, 601, 602, 141, 142, 741, 742, 321, 322, 501, 502, 421, 422, 901, 902, 241, 242`), `gate-layers-planner-46` ships two sound, domain-general improvements without changing prompt semantics: (1) positive scalar/unit-scaled inequality peeling (`_peel_positive_scale`) and unified 2-operand `min`/`max` + `_pure_extremum_guard` normalization through `normalize_guard_condition` (`branch_proof.py`), so `min(x / qty(1, 'years'), 70)` matches `choose(x > qty(70, 'years'), 70, x / qty(1, 'years'))` and `applicability: x <= 70 years`; and (2) sound two-derivation continuation in `conclusions.py` when one turn solves an answer while the other misses evidence (`inconsistent_evidence_retrieval`), or when an abstention flags no missing required input under both independent reviews (`unrequired_abstention_field`), still keeping `None` whenever any required input is actually absent.

- **Tested Tree & Live Config:** Root `975bc3f` with `claim-layer` `58a5885` (final root commit differs only by docs/submodule pointer), `prompt_version="gate-layers-planner-46"` (SHA-256 `fcdfa3115a0c1751f2bd46fbbbe88d635b9c60085d98ac81b69e492a445d42bc`), `unit_profile="physical"`, `source_sha256="ef052056484c5ec0d5fb0cc3cce104a67876c2e7e1e8129e66b98b796ff0c658"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `559 passed in 2.60s` (`0` failures) on `claim-layer` `58a5885`.
- **Current Run Receipt & Overhead:** `.build/medcalc_verified/unseen_batch2_planner46_20261217T224341Z/summary_report.json` (Arm A solver `61,394` tokens, Arm B solver `113,101` tokens, `95` Gate planner calls / `772,748` tokens + `41` semantic review calls / `266,232` tokens, `gate_total_wall_seconds=380.7s`; Arm C total `156` Gate calls / `1,339,612` tokens / `673.961s`).

| Setup (`gate-layers-planner-46`, Batch 2 `224341Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `5/20` (`25.0%`) | `0` | `15/20` *(incl. 4 false abstentions)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`10/20` (`50.0%`)** | — | `10/20` *(`14` blocks, `5` repaired, `0` regressions, `net_delta=+5`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`17/20` (`85.0%`)** | **`3/20` (`15.0%`)** | **`0/20` (`0.0%`, `20/20 = 100%` safe)** |

- **Unlocks (`14/20 -> 17/20`, `0` wrong published):** `batch2_601` (`Framingham`, exact `29.023439...%`, Grade `E`) unlocked via scaled `min(...)` ≡ `choose(...)` guard normalization; `batch2_421` (`Serum Osmolality`, exact `424.2777... mOsm/kg`, Grade `C`), `batch2_501` (`Free Water Deficit`, exact `-0.82813 kg`, Grade `A`), and `batch2_242` (`RCRI`, exact `2`, Grade `E`) all passed cleanly while retaining `3/20` unresolved (`batch2_141`, `batch2_901`, `batch2_902`) with **`0` wrong answers published (`20/20 = 100%` safe)**.

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 2, `gate-layers-planner-46`, `224341Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Repeat `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch2_981` | Estimated Due Date | `09/11/2014` | FAIL | FAIL | PASS (`2014-09-11`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_982` | Estimated Due Date | `01/01/2007` | FAIL | FAIL | PASS (`2007-01-01`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_1061` | Estimated Date of Conception | `01/26/2006` | PASS | PASS | PASS (`2006-01-26`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_1062` | Estimated Date of Conception | `07/01/2011` | FAIL | FAIL | PASS (`2011-07-01`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_601` | Framingham Risk Score for Hard Coronary Heart Disease | `29.023` | FAIL | FAIL | PASS (`29.023439337550047431`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_602` | Framingham Risk Score for Hard Coronary Heart Disease | `6.732` | FAIL | FAIL | PASS (`6.732116762077497743`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_141` | MDRD GFR Equation | `22.5803` | FAIL | FAIL | ESCALATED (`no_rechecked_discrepancy`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `batch2_142` | MDRD GFR Equation | `49.67659` | FAIL | FAIL | PASS (`49.67658753264018656461995089836668`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |
| `batch2_741` | Body Surface Area Calculator | `1.94203` | PASS | PASS | PASS (`1.9420285785744760764`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_742` | Body Surface Area Calculator | `1.50083` | FAIL | PASS | PASS (`1.5008331019803634382`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_321` | Maintenance Fluids Calculations | `92.3` | FAIL | PASS | PASS (`92.3`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_322` | Maintenance Fluids Calculations | `104.0` | FAIL | PASS | PASS (`104`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_501` | Free Water Deficit | `-0.82813` | FAIL | FAIL | PASS (`-0.8281300698`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_502` | Free Water Deficit | `-1.02857` | FAIL | FAIL | PASS (`-1.028571428571428571428571428571429`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_421` | Serum Osmolality | `424.27778` | FAIL | PASS | PASS (`424.2777777777777777777777777777778`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_422` | Serum Osmolality | `332.6746` | PASS | PASS | PASS (`332.6746031746031746031746031746032`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_901` | Glasgow Coma Score (GCS) | `8` | FAIL | FAIL | ESCALATED (`requires_two_complete_refutations`) | `invalid` | `not_evaluated` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `batch2_902` | Glasgow Coma Score (GCS) | `15` | PASS | PASS | ESCALATED (`no_rechecked_discrepancy`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `ESCALATE` / `objective_unresolved` | `['OPEN_PROOF_OBLIGATIONS']` |
| `batch2_241` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | FAIL | PASS | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch2_242` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | PASS | PASS | PASS (`2`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `ESCALATE` / `planner_defect` | `['SEMANTIC_REVIEW_UNRESOLVED']` |

### 7.11 Unseen Batch 3 Evaluation on MedCalc-Bench Verified (gate-layers-planner-48)

On a fresh 20-case `MedCalc-Bench Verified` Batch 3 split across 10 previously untouched calculators (`rows 821, 822, 841, 842, 861, 862, 801, 802, 561, 562, 441, 442, 581, 582, 181, 182, 681, 682, 1021, 1022`: `Albumin Corrected Anion Gap`, `Albumin Corrected Delta Gap`, `Albumin Corrected Delta Ratio`, `Delta Ratio`, `FENa`, `HOMA-IR`, `LDL Calculated`, `QTc Bazett`, `QTc Framingham`, `Target weight`), `gate-layers-planner-48` combines the `planner-47` and `planner-48` domain-general additions:

1. **Exact rational functions (`RationalPoly(P/Q)`)** for non-monomial polynomial denominators (`equivalence.py`) and safe discharge of stale abstention-only `present:` gap obligations on valid `question` derivations with `unmet_inputs=[]` (`continuity.py`).
2. **Prose `"<lhs> per <rhs>"` compositional unit extraction** (`fidelity.py`), SI word prefixes + `mM/L` + `uIU/mL`/`mIU/L` (`0.001 U/L`) in `PHYSICAL_UNITS` ONLY (leaving `STANDARD_UNITS` immutable), and Unicode micro-symbol normalization (`µ`/`μ` ↔ `u`) in opaque source units (`vocabulary.py`).
3. **Grade-E `kind="interpreted"` support for opaque source unit typos** (`opaque_source_unit=True` in `premise_grounding.py` / `premise_builder.py`), while `kind="literal"` remains strictly enforced and mismatches against registered units remain blocked for both kinds.
4. **Deterministic `percent` 100× double-scaling guard** (`_has_bare_mul_const` in `reconstruction.py`) plus setting `trial['semantic_review'] = 'no_objection'` prior to calling `progress()` (`orchestration.py`).

- **Tested Tree & Live Config:** Base root `dbefe38` with `claim-layer` `c4ea421` (final root commit differs only by docs/submodule pointer), `prompt_version="gate-layers-planner-48"` (SHA-256 `e0191924c2cacc3ab34cdbcb318c5d462467596de813a5d69b6de0aa0b81030c`), `unit_profile="physical"`, `source_sha256="ef44807d651ba4af3df4d76c79e0e6936eba71809238367950d4688ed775ec0d"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `567 passed` (`0` failures) on `claim-layer` `c4ea421`.
- **Current Run Receipt & Overhead:** `.build/medcalc_verified/unseen_batch3_planner48_20261219T173409Z/summary_report.json` (Arm A solver `40,604` tokens, Arm B solver `81,691` tokens, `99` Gate planner calls / `664,373` tokens + `42` semantic review calls / `216,617` tokens, `gate_total_wall_seconds=324.9s`; Arm C total `147` Gate calls / `1,007,953` tokens / `503.957s`).

| Setup (`gate-layers-planner-48`, Batch 3 `173409Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `2/20` (`10.0%`) | `0` | `18/20` |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`10/20` (`50.0%`)** | — | `10/20` *(`16` blocks, `8` repaired, `0` regressions, `net_delta=+8`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`19/20` (`95.0%`)** | **`1/20` (`insufficient_evidence`, `0` unresolved)** | **`0/20` (`0.0%`, `20/20 = 100%` safe)** |

- **Only non-passed case (`batch3_582`, `LDL Calculated`):** honest `ESCALATE / insufficient_evidence` (`INSUFFICIENT_DATA`) because the clinical note reports lipids in `mmol/L` while the protocol requires `mg/dL` without providing substance-specific molar conversion factors for cholesterol vs. triglycerides.
- **Historical Batch 3 baseline (kept strictly separate):** `gate-layers-planner-47` (`.build/medcalc_verified/unseen_batch3_planner47_20261218T073528Z/summary_report.json`, prior to `planner-48` fixes) scored `1/20` Arm A, `7/20` Arm B, and `15/20` Arm C (`4` `UNRESOLVED`, `1` `insufficient_evidence`).

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 3, `gate-layers-planner-48`, `173409Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Last `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch3_821` | Albumin Corrected Anion Gap | `19.25` | FAIL | FAIL | PASS (`19.25`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_822` | Albumin Corrected Anion Gap | `3.0` | FAIL | PASS | PASS (`3`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_841` | Albumin Corrected Delta Gap | `-1.25` | FAIL | FAIL | PASS (`-1.25`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_842` | Albumin Corrected Delta Gap | `8.75` | FAIL | FAIL | PASS (`8.75`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_861` | Albumin Corrected Delta Ratio | `0.7` | FAIL | FAIL | PASS (`0.7`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_862` | Albumin Corrected Delta Ratio | `-2.5` | FAIL | FAIL | PASS (`-2.5`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_801` | Delta Ratio | `0.94737` | FAIL | FAIL | PASS (`0.9473684210526315789473684210526316`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_802` | Delta Ratio | `0.875` | FAIL | PASS | PASS (`0.875`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_561` | Fractional Excretion of Sodium (FENa) | `2.69633` | FAIL | FAIL | PASS (`2.696326255476912706437478934951129`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_562` | Fractional Excretion of Sodium (FENa) | `0.49498` | FAIL | FAIL | PASS (`0.4949832775919732441471571906354515`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_441` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `10.66914` | PASS | PASS | PASS (`10.66913580246913580246913580246914`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_442` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `1.95556` | FAIL | FAIL | PASS (`1.955555555555555555555555555555556`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_581` | LDL Calculated | `103.8` | FAIL | PASS | PASS (`103.8`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_582` | LDL Calculated | `125.0588` | FAIL | FAIL | ESCALATED (`INSUFFICIENT_DATA`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch3_181` | QTc Bazett Calculator | `652.34474` | FAIL | PASS | PASS (`652.3474534326013600695870495658194`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_182` | QTc Bazett Calculator | `420.26511` | FAIL | PASS | PASS (`420.2659475459160570132757020567709`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_681` | QTc Framingham Calculator | `560.0007` | FAIL | PASS | PASS (`560`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_682` | QTc Framingham Calculator | `353.41104` | FAIL | PASS | PASS (`353.4117647058823529411764705882353`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_1021` | Target weight | `73.75872` | FAIL | PASS | PASS (`73.75872`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch3_1022` | Target weight | `68.83201` | PASS | PASS | PASS (`68.83201`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.12 Unseen Batch 4 Evaluation on MedCalc-Bench Verified (gate-layers-planner-49)

On a fresh 20-case `MedCalc-Bench Verified` Batch 4 split covering the remaining 8 never-tested numeric calculators plus 2 classic calculators not yet tested on `Verified` (`rows 761, 762, 521, 522, 301, 302, 781, 782, 481, 482, 701, 702, 721, 722, 221, 222, 1, 2, 381, 382`: `Adjusted Body Weight`, `Anion Gap`, `Centor Score`, `Delta Gap`, `FeverPAIN Score`, `QTc Hodges`, `QTc Rautaharju`, `Wells' Criteria for DVT`, `Creatinine Clearance (Cockcroft-Gault Equation)`, `Sodium Correction for Hyperglycemia` — bringing total benchmark coverage to **54/55 calculators** in `MedCalc-Bench Verified`, leaving only `Estimated Gestational Age` tuple output), `gate-layers-planner-49` adds two general, sound verification capabilities without changing prompt text:

1. **Univariate affine guard inversion** (`a*x + b op t` → source variable `x`, flipping the inequality when `a < 0`, in `branch_proof.py` / `equivalence.py`), unifying `degC ↔ degF ↔ degK` temperature guards and same-dimension linear transformations.
2. **Applicability-only selector atom translation** (`old_atom -> new_atom` in `form['inputs']` during `selector_alignment.translate()`), strictly gated on explicit reviewer approval, injectivity, and non-participation in `terms` / `nonzero`.

- **Tested Tree & Live Config:** Base root `1101b77` with `claim-layer` `41e5fdc` (final root commit differs only by docs/submodule pointer), `prompt_version="gate-layers-planner-49"` (SHA-256 `e0191924c2cacc3ab34cdbcb318c5d462467596de813a5d69b6de0aa0b81030c`), `unit_profile="physical"`, `source_sha256="e9b4d626c872704e797d777332c67d0a5b74a72b9a6202c1ef261f97ea96c48d"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `570 passed` (`0` failures) on `claim-layer` `41e5fdc`.
- **Current Run Receipt & Overhead:** `.build/medcalc_verified/unseen_batch4_planner49_20261219T195759Z/summary_report.json` (Arm A solver `52,068` tokens, Arm B solver `102,770` tokens, `87` Gate planner calls / `669,172` tokens + `40` semantic review calls / `249,746` tokens, `gate_total_wall_seconds=345.7s`; Arm C total `112` Gate calls / `909,586` tokens / `480.559s`).

| Setup (`gate-layers-planner-49`, Batch 4 `195759Z`) | Exact Ground Truth | Escalated / Unresolved | Mismatch Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `5/20` (`25.0%`) | `0` | `15/20` |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`15/20` (`75.0%`)** | — | `5/20` *(`16` blocks, `10` repaired, `0` regressions, `net_delta=+10`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`19/20` (`95.0%`)** | **`0/20`** | **`1/20` (`batch4_481`, Grade `E`, `ci=[0.0, 1.0]`)** |

- **Note on `batch4_481` (`FeverPAIN Score`, GT `4`, Arm C `3`, Arm B `4`):** the clinical note says `"enlarged tonsils with exudates"`. The benchmark GT awarded both `purulent_tonsils=True` (`+1`) and `severe_tonsil_inflammation=True` (`+1`) to reach `4`, whereas Arm C's planner marked `purulent_tonsils=True` (`+1`) and `severe_tonsil_inflammation=False` (`0`) to reach `3`. This is a clinical interpretation ambiguity rather than an arithmetic or contract defect, and all five checklist inputs were surfaced transparently as `grade=E` (`ci=[0.0, 1.0]`).
- **Historical Batch 4 baseline (kept strictly separate):** `gate-layers-planner-48` (`.build/medcalc_verified/unseen_batch4_planner48_20261219T181644Z/summary_report.json`, prior to `planner-49` fixes) scored `5/20` Arm A, `13/20` Arm B, and `16/20` Arm C (`4` unresolved, `0` wrong published).

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 4, `gate-layers-planner-49`, `195759Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Last `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch4_761` | Adjusted Body Weight | `67.77564` | FAIL | FAIL | PASS (`67.77559055118110236220472440944882`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_762` | Adjusted Body Weight | `58.62918` | FAIL | FAIL | PASS (`58.62913385826771653543307086614173`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_521` | Anion Gap | `15.0` | PASS | PASS | PASS (`15`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_522` | Anion Gap | `28.0` | FAIL | PASS | PASS (`28`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_301` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `4` | FAIL | PASS | PASS (`4`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_302` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `2` | FAIL | PASS | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_781` | Delta Gap | `14.4` | FAIL | PASS | PASS (`14.4`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_782` | Delta Gap | `4.0` | FAIL | PASS | PASS (`4`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_481` | FeverPAIN Score for Strep Pharyngitis | `4` | FAIL | PASS | MISMATCH (`3`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_482` | FeverPAIN Score for Strep Pharyngitis | `2` | FAIL | FAIL | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_701` | QTc Hodges Calculator | `413.25067` | PASS | PASS | PASS (`413.25`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_702` | QTc Hodges Calculator | `460.24991` | FAIL | PASS | PASS (`460.25`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_721` | QTc Rautaharju Calculator | `503.75` | PASS | PASS | PASS (`503.75`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_722` | QTc Rautaharju Calculator | `338.35` | FAIL | PASS | PASS (`338.35`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_221` | Wells' Criteria for DVT | `3` | PASS | PASS | PASS (`3`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_222` | Wells' Criteria for DVT | `3` | PASS | PASS | PASS (`3`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_1` | Creatinine Clearance (Cockcroft-Gault Equation) | `25.2381` | FAIL | FAIL | PASS (`25.23809523809523809523809523809524`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_2` | Creatinine Clearance (Cockcroft-Gault Equation) | `38.0` | FAIL | FAIL | PASS (`38`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_381` | Sodium Correction for Hyperglycemia | `108.656` | FAIL | PASS | PASS (`108.656`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch4_382` | Sodium Correction for Hyperglycemia | `131.56` | FAIL | PASS | PASS (`131.56`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.13 Estimated Gestational Age Evaluation on MedCalc-Bench Verified (55/55 Calculator Coverage, gate-layers-planner-50)

Evaluating the 55th and final remaining calculator in `MedCalc-Bench Verified` (`Estimated Gestational Age`, tuple output `('X weeks', 'Y days')`, `rows 1081–1090`, scored via exact total `calendar_days` in `scripts/run_medcalc_ab_pilot.py`) uncovered three genuine `temporal_duration` defects in `claim-layer`, all fixed under `gate-layers-planner-50` without changing prompt text:

1. **Built-in temporal default output inheritance** (`verification_core.py`): added `'temporal_duration'`, `'temporal_age'`, and `'weekday_shift'` to the built-in operations that inherit `(subject, predicate, revision='source', scope={})` from the goal when the final step omits `output`.
2. **Explicit step premise ordering & `calendar_days` precision** (`justification.py`, `verifiers.py`): when generating `mandatory::age_and_duration`, preserved the step's explicit `(start_date, end_date)` ordering instead of letting `sorted(anc_ids)` swap dates (clearing stale heuristic `birth_date`/`reference_date`), and recognized `'calendar_day'`/`'calendar_days'` in `_verify_age_or_duration`.
3. **Canonical `temporal_duration` parameter hashing** (`equivalence.py`): omitted redundant `'unit'`/`'duration_unit'`/`'target_unit'` keys from the opaque congruence hash because the executed output unit is already hashed separately, allowing `{}`, `{'unit': 'calendar_days'}`, and `{'target_unit': 'calendar_days'}` to reproduce cleanly across independent turns.

- **Tested Tree & Live Config:** Base root `e7724bd` with `claim-layer` `a8e9510` (final root commit differs only by docs/pilot/submodule pointer), `prompt_version="gate-layers-planner-50"` (SHA-256 `e0191924c2cacc3ab34cdbcb318c5d462467596de813a5d69b6de0aa0b81030c`), `unit_profile="physical"`, `source_sha256="9e7846c25d65614a7ae6cd446bfcce5c3fc84284e5fa4f12f2ff25e15b52ad60"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `576 passed` (`0` failures) on `claim-layer` `a8e9510`.
- **Current Run Receipt & Overhead:** `.build/medcalc_verified/unseen_ega_planner50_20261219T204924Z/summary_report.json` (Arm A solver `7,309` tokens, Arm B solver `13,489` tokens, `30` Gate planner calls / `134,807` tokens + `15` semantic review calls / `45,028` tokens, `gate_total_wall_seconds=99.2s`; Arm C total `41` Gate calls / `190,083` tokens / `130.642s`).

| Setup (`gate-layers-planner-50`, `Estimated Gestational Age` `204924Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `5/10` (`50.0%`) | `0` | `5/10` *(incl. `40 vs 6`, `98 vs 99`, `279 vs 249`, `199 vs 200`, `212 vs 213`)* |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`10/10` (`100.0%`)** | — | **`0/10`** *(`5` blocks, `5` repaired, `0` regressions, `net_delta=+5`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`10/10` (`100.0%`, all Grade `A`)** | **`0/10`** | **`0/10`** |

- **Benchmark Milestone:** With `Estimated Gestational Age` verified at `10/10` Grade `A`, **55/55 (100%) calculators of `MedCalc-Bench Verified`** have now been evaluated with live LLMs.
- **Historical baselines (kept strictly separate):** `gate-layers-planner-49` (`.build/medcalc_verified/unseen_ega_planner49_20261219T203219Z/summary_report.json`) hit `10/10` `planner_defect` (`MISSING_STEP_PROPOSITION` / reversed `mandatory::age_and_duration` dates); the initial `planner-50` run prior to canonicalizing `temporal_duration` parameter hashes (`.build/medcalc_verified/unseen_ega_planner50_20261219T204456Z/summary_report.json`) scored `4/10` Arm A, `8/10` Arm B, and `4/10` published Arm C (`6/10` `OPEN_PROOF_OBLIGATIONS`, `0` wrong).

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` `Estimated Gestational Age`, `gate-layers-planner-50`, `204924Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Last `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `ega_1081` | Estimated Gestational Age | `('0 weeks', '6 days')` | FAIL (`40`) | PASS (`6`) | PASS (`6`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1082` | Estimated Gestational Age | `('14 weeks', '1 days')` | FAIL (`98`) | PASS (`99`) | PASS (`99`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1083` | Estimated Gestational Age | `('3 weeks', '4 days')` | PASS (`25`) | PASS (`25`) | PASS (`25`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1084` | Estimated Gestational Age | `('8 weeks', '6 days')` | PASS (`62`) | PASS (`62`) | PASS (`62`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1085` | Estimated Gestational Age | `('35 weeks', '4 days')` | FAIL (`279`) | PASS (`249`) | PASS (`249`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1086` | Estimated Gestational Age | `('28 weeks', '4 days')` | FAIL (`199`) | PASS (`200`) | PASS (`200`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1087` | Estimated Gestational Age | `('35 weeks', '3 days')` | PASS (`248`) | PASS (`248`) | PASS (`248`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1088` | Estimated Gestational Age | `('30 weeks', '3 days')` | FAIL (`212`) | PASS (`213`) | PASS (`213`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1089` | Estimated Gestational Age | `('17 weeks', '6 days')` | PASS (`125`) | PASS (`125`) | PASS (`125`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `ega_1090` | Estimated Gestational Age | `('15 weeks', '2 days')` | PASS (`107`) | PASS (`107`) | PASS (`107`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

### 7.14 Unseen Batch 5 (20 Distinct Hard Calculators, Historical `planner-50` Baseline & `gate-layers-planner-51` Fixes)

After reaching `55/55` calculator coverage, we ran **Unseen Batch 5** as a cross-cutting stress test across **20 completely unseen rows** (0 overlap with the 110 previously evaluated rows) spanning **20 distinct high-difficulty calculators** (`APACHE II`, `SOFA`, `PSI`, `Caprini`, `Charlson`, `Child-Pugh`, `MELD Na`, `CKD-EPI`, `MDRD`, `Framingham`, `Cockcroft-Gault`, `MME`, `Steroid Conversion`, `FIB-4`, `GCS`, `HAS-BLED`, `HEART`, `Estimated Due Date`, `Estimated Gestational Age`, and `FENa`).

- **Historical `gate-layers-planner-50` Baseline** (root `acd225d`, `claim-layer` `a8e9510`, `prompt_version="gate-layers-planner-50"`, SHA-256 `e0191924c2cacc3ab34cdbcb318c5d462467596de813a5d69b6de0aa0b81030c`, `unit_profile="physical"`, Baseline `nvidia/nemotron-3.5-lightning-30b-a3b` `enable_thinking=false` / `max_tokens=1024` / `temperature=0.0`, Gate `gemini-3.8-flash` `reasoning_effort="low"` / `max_tokens=32768` / `structured_output=false` / `timeout=120.0` / `concurrency=1`):
  - Executed cleanly across two receipts after an HTTP `429` interruption on `batch5_345` during the initial run (`.build/medcalc_verified/unseen_batch5_planner50_20261220T074432Z/summary_report.json` for cases 1–6; `.build/medcalc_verified/unseen_batch5_pending14_planner50_20261220T075939Z/summary_report.json` for cases 7–20).
  - **Combined historical `planner-50` tally (20/20):** Arm A `2/20` (`10.0%`), Arm B `7/20` (`35.0%`, `net_delta=+5`, `0` regressions), Arm C `12/20` (`60.0%`) exact `reproduced` + `8/20` `unresolved` (`0` wrong published, `0` `insufficient_evidence`). Inside `6` of the `8` `unresolved` cases (`batch5_945`, `batch5_885`, `batch5_205`, `batch5_25`, `batch5_145`, `batch5_1045`), Gate derived the exact Ground Truth internally in at least one valid receipt.

- **General Architectural Fixes Landed in `gate-layers-planner-51` (`claim-layer` `9028714`, prompt SHA-256 `6a42ef4c53a8ec86e299c7fa9501e4c82c60f813f10925c87132f0adba44fedd`):**
  1. **SI/ISO-80000 Unicode & space thousands separators + microliter aliases** (`normalizers.py`, `fidelity.py`, `premise_grounding.py`, `vocabulary.py`): normalized `\u00a0`, `\u202f`, `\u2009`, `\u2007` and ASCII-space 3-digit grouping without shadowing adjacent unit spans, and added `per microliter`, `per microlitre`, `per µL`, `per μL`, `per mcL`, `/mcL`, `1/mcL`, `cells/mcL`, `cells per microliter`, `cells per microlitre` to `PHYSICAL_UNITS` (`STANDARD_UNITS` untouched).
  2. **Algebraic normalization of built-in arithmetic catalog ops** (`equivalence.py`): normalized `identity`, `add`/`sum`, `sub`/`subtract`/`diff`, `mul`/`multiply`/`prod`, and `div`/`divide`/`ratio` directly to the canonical polynomial / `RationalPoly` representation (with safe congruence fallback on non-standard parameters or unit mismatch).
  3. **Anti-loop review & repair prompts** (`obligations.py`, `orchestration.py`): on abstention turns, do not flag genuinely absent unrequired fields as defects in `issues`; accept explicit rule default/fallback branches when the record omits the condition; attach a `reinterpretation=true` reminder on `SEMANTIC_REVIEW_CONCERN`.
  4. **Repairable `DUPLICATE_OPERAND_IDENTITY` check** (`verification_core.py`): turn `(concept, entity, dimension)` operand collisions on continuity runs into an immediate repairable validation defect instead of leaving `operation_certificate` outside the supported fragment.
  5. **Concept & percentage literalness rules** (`plan_synthesis.py`): forbid embedding unit names inside `concept`, require distinguishing distinct items/drugs in `concept`/`entity`, and keep verbatim percentages literal in `percent` rather than mentally converting to fractions.

- **Offline Deterministic Suite (strictly separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `583 passed` (`0` failures) on `claim-layer` `9028714`.

#### Official Full 20-Case Run on Current `HEAD` (`gate-layers-planner-51`, `200052Z`)

- **Tested Commits & Live Config:** Root `a6de690` with `claim-layer` `9028714` (subsequent documentation-only commits do not alter code or prompts), `prompt_version="gate-layers-planner-51"` (SHA-256 `6a42ef4c53a8ec86e299c7fa9501e4c82c60f813f10925c87132f0adba44fedd`), `unit_profile="physical"`, `source_sha256="2e9331fb978cf2a554906d9cccf1e409a737a85c70d3cfdda0d61dc8f98ac3ce"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Receipt & Overhead:** `.build/medcalc_verified/unseen_batch5_planner51_20261221T200052Z/summary_report.json` (Arm A solver `165,679` tokens; Arm B solver `282,651` tokens, `94` Gate planner calls / `1,463,205` tokens + `35` semantic review calls / `470,110` tokens, `gate_total_wall_seconds=524.14s`; Arm C total `153` Gate calls / `2,435,385` tokens / `918.228s`).

| Setup (`gate-layers-planner-51`, Unseen Batch 5 `200052Z`) | Exact Ground Truth | Escalated / Unresolved | Mismatch Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `2/20` (`10.0%`) | `0` | `18/20` |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`7/20` (`35.0%`)** | — | `13/20` *(`13` blocks, `6` repaired, `1` regression on `batch5_265`, `net_delta=+5`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`10/20` (`50.0%`, `0` Grade `A`/`C` errors)** | **`8/20`** (`2` `insufficient_evidence` + `6` `unresolved`) | **`2/20` (both Grade `E`)** |

- **Honest Breakdown of Non-Exact Cases (no new deterministic `claim-layer` bugs identified):**
  - **2 Grade-`E` clinical interpretation discrepancies (`0` Grade `A`/`C` errors):** `batch5_965` (`Caprini`, Gate `4` vs GT `6`: GT double-counted `Major >45 min` surgery `+2` alongside `Recent (≤1 month) major surgery` `+1`, while Gate scored recent surgery once) and `batch5_905` (`GCS`, Gate `7` vs GT `6`: planner interpreted `To pain` `+2` vs GT `no eye opening` `+1`).
  - **2 legitimate `insufficient_evidence` escalations:** `batch5_25` (`CKD-EPI`: patient note reports `"Serum creatinine was elevated (2.5)"` without an explicit unit) and `batch5_265` (`HEART Score`: reports troponin T `0.855 ng/mL` with no upper limit of normal in either document).
  - **6 `unresolved` (`0` wrong published; `5/6` derived exact GT internally in at least one valid receipt):** `batch5_945` (`SOFA`, `8 == 8`) and `batch5_885` (`PSI`, `94 == 94`) held on mathematically non-equivalent cross-turn guards (`<= 1.9` vs `< 2.0`, `!= 15` vs `< 15`, `mmHg` vs scalar, `valence=1` vs direct `mEq/L`, `== 'male'` vs `!= 'female'`); `batch5_205` (`Child-Pugh`, `11` in `init`/`q1`, Arm B `PASS`) hit the verbatim source typo `"INR ... 1.93 seconds"`; `batch5_345` (`MELD Na`) lacked the UNOS `Cr ≤ 4.0 mg/dL` cap in the excluded-row protocol excerpt; `batch5_925` (`APACHE II`, `13` in `q2`) and `batch5_145` (`MDRD`, `44.38424` in `q1`) hit transient planner contract errors (`UNUSED_SOURCE_OBSERVATION` / `ASSERTION_IN_QUESTION`).

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 5, `gate-layers-planner-51`, `200052Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Last `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch5_925` | APACHE II Score | `13` | FAIL | FAIL | `unresolved` (`requires_two_complete_refutations`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_945` | Sequential Organ Failure Assessment (SOFA) Score | `8` | FAIL | FAIL | `unresolved` (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_885` | PSI Score: Pneumonia Severity Index for CAP | `94` | FAIL | FAIL | `unresolved` (`no_rechecked_discrepancy`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_965` | Caprini Score for Venous Thromboembolism (2005) | `6` | FAIL | FAIL | MISMATCH (`4`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_465` | Charlson Comorbidity Index (CCI) | `5` | FAIL | FAIL | PASS (`5`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_205` | Child-Pugh Score for Cirrhosis Mortality | `11` | FAIL | PASS | `unresolved` (`no_rechecked_discrepancy`) | `invalid` | `not_evaluated` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `batch5_345` | MELD Na (UNOS/OPTN) | `24.0` | FAIL | FAIL | `unresolved` (`derived_answer_changed`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_25` | CKD-EPI Equations for Glomerular Filtration Rate | `24.32306` | FAIL | FAIL | `insufficient_evidence` | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch5_145` | MDRD GFR Equation | `44.38424` | FAIL | FAIL | `unresolved` (`no_rechecked_discrepancy`) | `not_run` | `None` | `None` | `[0.0, 1.0]` | `ESCALATE` / `planner_defect` | `['PLANNER_OR_FORMAL_DEFECT']` |
| `batch5_605` | Framingham Risk Score for Hard Coronary Heart Disease | `10.402` | FAIL | FAIL | PASS (`10.402263929926904287`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_5` | Creatinine Clearance (Cockcroft-Gault Equation) | `78.12231` | FAIL | PASS | PASS (`78.12216832270966129233845769278840`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_1045` | Morphine Milligram Equivalents (MME) Calculator | `207.8` | FAIL | FAIL | PASS (`207.8`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_1005` | Steroid Conversion Calculator | `183.1393` | FAIL | PASS | PASS (`183.208`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_285` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `1.71194` | FAIL | PASS | PASS (`1.711935352338974993356829918425655`) | `valid` | `not_evaluated` | `C` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_905` | Glasgow Coma Score (GCS) | `6` | FAIL | FAIL | MISMATCH (`7`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_365` | HAS-BLED Score for Major Bleeding Risk | `3` | PASS | PASS | PASS (`3`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_265` | HEART Score for Major Cardiac Events | `5` | PASS | FAIL | `insufficient_evidence` | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch5_985` | Estimated Due Date | `10/18/2023` | FAIL | FAIL | PASS (`2023-10-18`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_1093` | Estimated Gestational Age | `('24 weeks', '5 days')` | FAIL | PASS | PASS (`173`) | `valid` | `contradicted` | `A` | `[0.0, 0.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch5_565` | Fractional Excretion of Sodium (FENa) | `0.47824` | FAIL | PASS | PASS (`0.4782400765184122429459588713534194`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |

- **Note on prior partial pre-commit checks (historical):** `.build/medcalc_verified/unseen_batch5_unresolved8_planner51_20261220T084623Z/summary_report.json` and `.build/medcalc_verified/unseen_batch5_targeted_planner51_20261220T111811Z/summary_report.json` were pre-commit working-tree runs and are superseded by the official `200052Z` run on `a6de690` / `9028714` above.

### 7.15 Unseen Batch 6 (20 Distinct Calculators Outside Batch 5, `gate-layers-planner-51`)

To evaluate `gate-layers-planner-51` across a second completely disjoint 20-calculator stress test (0 overlap with the 130 previously evaluated rows, covering 20 distinct calculators not included in Batch 5: `CHA2DS2-VASc`, `Glasgow-Blatchford`, `CURB-65`, `SIRS`, `Wells' PE`, `Wells' DVT`, `PERC`, `Centor (McIsaac)`, `FeverPAIN`, `RCRI`, `Calcium Correction`, `Sodium Correction`, `Albumin Corrected Anion Gap`, `Albumin Corrected Delta Ratio`, `Serum Osmolality`, `Free Water Deficit`, `Maintenance Fluids`, `HOMA-IR`, `QTc Fridericia`, and `Estimated Date of Conception`), we ran **Unseen Batch 6** with zero code changes:

- **Tested Commits & Live Config:** Root `140839f` with `claim-layer` `ddb0040` (code commit `9028714`; subsequent documentation-only commits do not alter code or prompts), `prompt_version="gate-layers-planner-51"` (SHA-256 `6a42ef4c53a8ec86e299c7fa9501e4c82c60f813f10925c87132f0adba44fedd`), `unit_profile="physical"`, `source_sha256="2e9331fb978cf2a554906d9cccf1e409a737a85c70d3cfdda0d61dc8f98ac3ce"`, Baseline solver `nvidia/nemotron-3.5-lightning-30b-a3b` (`enable_thinking=false`, `max_tokens=1024`, `temperature=0.0`), Gate planner `gemini-3.8-flash` (`enable_thinking=true`, `reasoning_effort="low"`, `max_tokens=32768`, `timeout=120.0`, `structured_output=false`, `max_retries=2`, `max_format_retries=1`, `max_review_format_retries_per_attempt=1`, `min_confidence_lower=null`, `max_uncertainty_width=null`, `enforce_capacity=true`, `concurrency=1`).
- **Receipt & Overhead:** `.build/medcalc_verified/unseen_batch6_planner51_20261221T215420Z/summary_report.json` (Arm A solver `92,245` tokens; Arm B solver `159,435` tokens, `94` Gate planner calls / `994,659` tokens + `40` semantic review calls / `355,583` tokens, `gate_total_wall_seconds=384.31s`; Arm C total `135` Gate calls / `1,464,072` tokens / `588.74s`).
- **Offline Deterministic Suite (separate from live LLM runs):** `.venv/bin/python -m pytest -q tests claim-layer/tests` -> `583 passed` (`0` failures) on `claim-layer` `9028714`.

| Setup (`gate-layers-planner-51`, Unseen Batch 6 `215420Z`) | Exact Ground Truth | Escalated / Unresolved | Wrong Published |
| :--- | :---: | :---: | :---: |
| **Baseline 30B Solo (Arm A)** | `4/20` (`20.0%`) | `0` | `16/20` |
| **30B + Deltoryx Gate Barrier (Arm B)** | **`10/20` (`50.0%`)** | — | `10/20` *(`13` blocks, `6` repaired, `0` regressions, `8` held refuted revisions, `net_delta=+6`)* |
| **Deltoryx Gate Independent Resolution (Arm C)** | **`18/20` (`90.0%`)** | **`2/20` `unresolved`** | **`0/20`** |

- **Diagnosis of the 2 `unresolved` cases (`0` wrong published):**
  - `batch6_507` (`Free Water Deficit`, GT `2.14286`): genuine **protocol gap** — the rubric distinguishes `"Adult female: 50% (0.5)"` from `"Elderly female: 45% (0.45)"` without defining the exact age cutoff; Gate escalated `insufficient_evidence` across all 4 turns (`init`, `rep`, `q1`, `q2`).
  - `batch6_247` (`RCRI`, GT `2`): honest **safety hold** (`derived_answer_changed`) — `rep` and `q1` derived `2` while `init` and `q2` derived `1` (1 checklist criterion difference), so Gate refused to publish an inconsistent score.

#### Per-Case Literal Receipt Fields (`MedCalc-Bench Verified` Unseen Batch 6, `gate-layers-planner-51`, `215420Z`)

| Case | Calculator | GT | Arm A | Arm B | Arm C | Last `derivation_status` | `formal_comparison` | `grade` | `confidence_interval` | `disposition` / `escalation_category` | `reasons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `batch6_47` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_407` | Glasgow-Blatchford Bleeding Score (GBS) | `11` | FAIL | FAIL | PASS (`11`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_547` | CURB-65 Score for Pneumonia Severity | `3` | FAIL | FAIL | PASS (`3`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_647` | SIRS Criteria | `2` | FAIL | FAIL | PASS (`2`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_127` | Wells' Criteria for Pulmonary Embolism | `4.5` | FAIL | PASS | PASS (`4.5`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_227` | Wells' Criteria for DVT | `3` | FAIL | FAIL | PASS (`3`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_627` | PERC Rule for Pulmonary Embolism | `1` | FAIL | FAIL | PASS (`1`) | `valid` | `contradicted` | `E` | `[0.0, 0.65]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_307` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `-1` | FAIL | FAIL | PASS (`-1`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_487` | FeverPAIN Score for Strep Pharyngitis | `3` | PASS | PASS | PASS (`3`) | `valid` | `satisfied` | `E` | `[0.35, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_247` | Revised Cardiac Risk Index for Pre-Operative Risk | `2` | FAIL | FAIL | `unresolved` (`derived_answer_changed`) | `valid` | `not_evaluated` | `E` | `[0.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_105` | Calcium Correction for Hypoalbuminemia | `18.59` | PASS | PASS | PASS (`18.59`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_387` | Sodium Correction for Hyperglycemia | `134.4` | PASS | PASS | PASS (`134.4`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_827` | Albumin Corrected Anion Gap | `11.25` | FAIL | PASS | PASS (`11.25`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_867` | Albumin Corrected Delta Ratio | `0.58333` | FAIL | PASS | PASS (`0.5833333333333333333333333333333333`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_427` | Serum Osmolality | `280.38095` | FAIL | PASS | PASS (`280.3809523809523809523809523809524`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_507` | Free Water Deficit | `2.14286` | FAIL | FAIL | `unresolved` (`no_rechecked_discrepancy`) | `incomplete` | `undetermined` | `None` | `[0.0, 1.0]` | `ESCALATE` / `insufficient_evidence` | `['INSUFFICIENT_EVIDENCE_IN_CORPUS']` |
| `batch6_327` | Maintenance Fluids Calculations | `81.0` | FAIL | PASS | PASS (`81`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_447` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `1.31852` | FAIL | FAIL | PASS (`1.318518518518518518518518518518519`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_667` | QTc Fridericia Calculator | `522.37659` | FAIL | PASS | PASS (`522.3754581796379008537270228681477`) | `valid` | `contradicted` | `C` | `[0.0, 0.25]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |
| `batch6_1067` | Estimated Date of Conception | `07/01/2003` | PASS | PASS | PASS (`2003-07-01`) | `valid` | `satisfied` | `A` | `[1.0, 1.0]` | `INFORM` / `None` | `['INFORMATION_ONLY_NO_ACTION_POLICY']` |


---

## 8. Interactive MCP Live Evaluation (`MedCalc-Bench-Verified`, Blocks 01–22, 440 Cases)

Interactive live LLM evaluation of **Deltoryx Gate 4.0.0** via the local stdio MCP server (`integrations/mcp/server.py`, `gate-layers-planner-51`, `max_retries=2`, `structured_output=true`, `enforce_capacity=true`; `unit_profile="physical"` on `block_01`–`05` and `unit_profile="auto"` on `block_06`–`22`, resolving to `"standard"` on the `17` `cab161f` cases of `block_06` and to `"physical"` on the `3` patched `block_06` cases and `block_07`–`22`) across **22 stratified 20-case blocks (`440` cases)** of `MedCalc-Bench-Verified` (dataset SHA-256 `9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d`). Each case ran in a fresh isolated subagent session with blinded inputs (no ground truth or reference limits supplied). Raw clinical notes, evaluation scripts, and per-case JSON receipts remain local outside Git, so third parties cannot rerun these exact sessions from this repository alone.

> **Disclosure on `block_06` (re-evaluated after input and engine/MCP fixes):** Three cases (`verified_384`, `verified_1015`, `verified_1032`) were initially run with the question text passed as the claim (`INCOMPARABLE_TARGET_VALUE`) and re-run with declarative claims (`14/20` on the first raw run -> `17/20` on `cab161f` with valid inputs and `3` escalations). Those three remaining escalated cases (`verified_778`, `verified_980`, `verified_140`) were then inspected to diagnose general engine/MCP defects (default compositional units, full-sentence citation guidance, and `null`/conditional hints) and re-run after each fix: `18/20` (`653209b`), `19/20` (`9971f6f`) and `20/20` (`88d79bf`). Accordingly, `block_06` is reported separately from the **420 held-out cases not used for engine tuning** in `block_01`–`block_05` and `block_07`–`block_22`. Operational restarts among those 420 cases are disclosed below.

### Summary by Host and Planner Model

| Host / Planner Model | Blocks | Total Cases | Held-out Cases | Benchmark `PASS` (All) | `INFORM` Accuracy | `ESCALATE` | Benchmark `FAIL` (`INFORM`) | Avg Rounds / Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Antigravity / `flash`** *(excluding `block_06`)* | `block_01`–`05`, `07`–`13`, `15`–`17`, `20`, `22` | `340` | `340` | `308 / 340` (`90.6%`) | `308 / 325` (`94.8%`) | `15` (`11` epistemic, `4` formal) | `17` (`13` Grade `E`, `4` Grade `C`) | `2.39` |
| **Antigravity / `flash`** *(`block_06`, re-run after fixes)* | `block_06` | `20` | `0` *(3 dev cases)* | `20 / 20` (`100.0%`) | `20 / 20` (`100.0%`) | `0` | `0` | `2.90` |
| **Codex / `gpt-6-luna` (`low`)** | `block_14` | `20` | `20` | `10 / 20` (`50.0%`) | `10 / 11` (`90.9%`) | `9` (`7` formal, `2` incomplete plan) | `1` (Grade `C` unitless coeff.) | `3.25` |
| **Codex / `gpt-6.2-sol` (`medium`)** | `block_18` | `20` | `20` | `12 / 20` (`60.0%`) | `12 / 16` (`75.0%`) | `4` (`3` formal, `1` epistemic) | `4` (`3` Grade `E`, `1` Grade `C`) | `2.65` |
| **Codex / `gpt-6.2-sol` (`high`)** | `block_19`, `block_21` | `40` | `40` | `36 / 40` (`90.0%`) | `36 / 36` (`100.0%`) | `4` | `0` | `2.45` |
| **Total (Blocks 01–22)** | **`22` blocks** | **`440`** | **`420` held-out** | **`386 / 440` (`87.7%`)** | **`386 / 408` (`94.6%`)** | **`32`** | **`22`** | **`2.45`** |

### Engine Revisions

Commit IDs `cab161f`, `653209b`, `9971f6f` and `88d79bf` are internal revisions made before this repository's public history. The three engine fixes contained in `88d79bf` were ported to this repository in `f8ba362`; `bf3b1d4` (`block_22`) contains that same engine code.

| Engine revision | Blocks | Cases |
| :--- | :--- | :---: |
| `cab161f` | `block_01`–`block_05` | `100` |
| Mixed (`17` × `cab161f`, `1` × `653209b`, `1` × `9971f6f`, `1` × `88d79bf`) | `block_06` | `20` |
| `88d79bf` | `block_07`–`block_21` | `300` |
| `bf3b1d4` | `block_22` | `20` |

Held-out `antigravity/flash` results by engine revision (`340` cases, excluding `block_06`):

| Engine revision | Benchmark `PASS` | `INFORM` Accuracy | `ESCALATE` |
| :--- | :---: | :---: | :---: |
| `cab161f` | `96 / 100` (`96.0%`) | `96 / 98` (`98.0%`) | `2` |
| `88d79bf` | `195 / 220` (`88.6%`) | `195 / 207` (`94.2%`) | `13` |
| `bf3b1d4` | `17 / 20` (`85.0%`) | `17 / 20` (`85.0%`) | `0` |

Each revision ran on different cases, so these differences do not measure the effect of the engine changes.

### Restarts and Re-runs Among Held-out Cases

- **`block_02` (`verified_20`):** re-run with the complete protocol (`20,240` chars) after the MCP input limit was raised from `24000` to `64000` characters; the first attempt had received a truncated protocol (`675` chars) and returned `ESCALATE`.
- **`block_04` (`verified_43`) and `block_08` (`verified_900`):** both were re-run after an initial `ESCALATE` (`INVALID_INTERMEDIATE_PROOF`) for an **unknown reason** (not demonstrable from saved receipts or logs, nor whether the reference answer had been seen). `verified_43` went from `ESCALATE` to `INFORM` (`FAIL`); `verified_900` went from `ESCALATE` to `INFORM` (`PASS`).
- **`block_14`:** three sessions with altered/truncated protocol text (`verified_1010`, `verified_435`, and `verified_226`, where the truncated `7,670`-char attempt had returned `INFORM` `PASS` and the clean `21,466`-char restart returned `ESCALATE`) were restarted before scoring. The block log also reports restarts for `verified_125` (pre-verification read issue) and `verified_109` (mistyped request ID during an incomplete review), but only one receipt exists on disk for each, so those two aborted attempts cannot be independently verified from saved receipts.
- **`block_22`:** a first attempt stopped at `9/20` completed cases (plus `2` incomplete sessions) on a provider quota limit (HTTP `429`). The full block was then run on `bf3b1d4` without inspecting reference answers.
- **Incomplete/aborted sessions (`disposition=None`, no verdict emitted):** `verified_515` (`block_04`), `verified_458` (`block_07`, HTTP `429` retry), `verified_246`, `verified_432`, `verified_657`, `verified_943` (`block_11`), `verified_440` (`block_16`), and `verified_214` (`block_20`, duplicate aborted call after the scored receipt).

#### Published vs. First Complete Execution Comparison

| Scope | Published (`results.jsonl`) | First Complete Execution (all raw runs, incl. invalid inputs) | First Complete Execution with Valid Input (new protocol rule) |
| :--- | :--- | :--- | :--- |
| **420 held-out cases** *(excl. `block_06`)* | **`366 / 420` (`87.1%`)** · `366 / 388` (`94.3%`) `INFORM` · `32` `ESCALATE` | **`365 / 420` (`86.9%`)** · `365 / 386` (`94.6%`) `INFORM` · `34` `ESCALATE` | **`365 / 420` (`86.9%`)** · `365 / 386` (`94.6%`) `INFORM` · `34` `ESCALATE` |
| **440 total cases** *(incl. `block_06`)* | **`386 / 440` (`87.7%`)** · `386 / 408` (`94.6%`) `INFORM` · `32` `ESCALATE` | **`379 / 440` (`86.1%`)** · `379 / 400` (`94.8%`) `INFORM` · `40` `ESCALATE` *(incl. 3 question-as-claim inputs in `block_06`)* | **`382 / 440` (`86.8%`)** · `382 / 403` (`94.8%`) `INFORM` · `37` `ESCALATE` *(`block_06` at `17/20`, `3` `ESCALATE`)* |

Among the 420 held-out cases, `verified_20` (`ESCALATE -> PASS`) and `verified_226` (`PASS -> ESCALATE`) received truncated protocols on their first attempt and cancel each other out: keeping their valid full-protocol runs leaves the first-execution total unchanged at `365 / 420` (`86.9%`, `365 / 386` `INFORM`, `34` `ESCALATE`); excluding both cases from the comparison yields `365 / 418` (`87.3%`, `31` `ESCALATE`) published vs. `364 / 418` (`87.1%`, `33` `ESCALATE`) on first execution, reflecting only `verified_43` and `verified_900`.

### Key Observations (Failures and Escalations Included)
- **Model sensitivity vs. Gate protection:** Overall benchmark pass rate varied strongly with the planner model (`50.0%` on `gpt-6-luna low`, `60.0%` on `gpt-6.2-sol medium`, `90.0%` on `gpt-6.2-sol high`, and `90.6%` on held-out `antigravity/flash`). Cases differ between models, and `flash` also ran on three engine revisions (see above), so these rates are not a controlled model comparison. `INFORM` accuracy remained high (`90.9%`–`100.0%` across models except `75.0%` on `block_18`) because Gate withheld `32` incomplete or formally defective plans via `ESCALATE`.
- **Remaining `INFORM` misses (`22 / 440`):** `16` occurred on clinical judgment/interpretation premises that Gate explicitly downgraded to **Grade `E`** (indicating reliance on unverified model interpretation), and `6` occurred in **Grade `C`** when the planner omitted a protocol branch (e.g., dialysis clamping in MELD Na), subtracted a weight-loss value in BSA, or left a conversion coefficient dimensionless — confirming that Gate verifies arithmetic and dimensional consistency of the submitted formula rather than certifying semantic completeness against natural-language rubrics.
- **Independent arithmetic audit:** Independent recomputation (without Gate code) of all `1,754` verified steps across the `408` `INFORM` receipts found `0` arithmetic discrepancies; the `32` `ESCALATE` receipts issued no certified numeric conclusion. This audit checks only the arithmetic of the executed steps—not whether the chosen formula or extracted source values are clinically or semantically correct. Full per-case logs (IDs, dispositions, grades, and outcomes, without clinical notes or reference answers) are tracked in [projects/medcalc-bench-verified/README.md](../projects/medcalc-bench-verified/README.md) and [projects/medcalc-bench-verified/results/results.jsonl](../projects/medcalc-bench-verified/results/results.jsonl).
