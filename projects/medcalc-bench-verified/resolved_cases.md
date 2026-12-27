# MedCalc-Bench-Verified — Casos resueltos con Deltoryx Gate

- **Benchmark:** MedCalc-Bench-Verified (`1,100` filas, `55` calculadoras clínicas, SHA-256 `9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d`)
- **Casos únicos resueltos:** `616 / 1,100` (`56.0%`)
- **Casos pendientes:** `484` en `25` bloques (`block_23`–`block_47`)
- **Resumen histórico (176 filas iniciales):** Arm A `37/176`, Arm B `83/176`, Arm C `127/176`

> Por política del benchmark, este archivo solo registra identificadores de fila, calculadora y veredictos de Gate. No incluye notas clínicas, peticiones crudas, recibos ni respuestas de referencia.

## 1. Ejecuciones interactivas con Deltoryx Gate MCP (Batch 7 — 4 casos)

| Caso | Fila | Calculadora | Host | Modelo | Run ID | Disposición | Resolución | Comparación | Grado | Resultado Gate | Rondas |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| `batch7_1050` | `1050` | Morphine Milligram Equivalents (MME) Calculator | `antigravity` | `Gemini Neon High` | `batch7_1050-273e20df0bd81ecfc648868101cadaac` | `INFORM` | `unconfirmed_discrepancy` | `contradicted` | `C` | `366.6 mg/day` | 3 |
| `batch7_219` | `219` | Child-Pugh Score for Cirrhosis Mortality | `antigravity` | `Gemini Neon High` | `batch7_219-c38ea2c8e61ed891d198c044dc767cb9` | `INFORM` | `unconfirmed_discrepancy` | `contradicted` | `E` | `8 points` | 2 |
| `batch7_294` | `294` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `antigravity` | `Gemini Neon High` | `batch7_294-31dd6d0e9e75b5a5f64937fbab301ff4` | `ESCALATE` | `review_required` | `not_evaluated` | `—` | `—` | 3 |
| `batch7_315` | `315` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `antigravity` | `Gemini Neon High` | `batch7_315-b74955a84c578e03e6082d2f16fa90ad` | `INFORM` | `refuted` | `contradicted` | `A` | `True` | 2 |
| `batch7_1050` | `1050` | Morphine Milligram Equivalents (MME) Calculator | `codex` | `gpt-6.3-astra` | `batch7_1050-caf617a6c7ebaf472184601985f1c0fb` | `ESCALATE` | `review_required` | `undetermined` | `—` | `—` | 2 |
| `batch7_219` | `219` | Child-Pugh Score for Cirrhosis Mortality | `codex` | `gpt-6.3-astra` | `batch7_219-5abd4ab9734d322b09911547f9c5f482` | `INFORM` | `unconfirmed_discrepancy` | `contradicted` | `E` | `8 points` | 2 |
| `batch7_294` | `294` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `codex` | `gpt-6.3-astra` | `batch7_294-be4962ac57db5b2c5d3aff0f6485f7a1` | `ESCALATE` | `review_required` | `undetermined` | `—` | `—` | 4 |
| `batch7_315` | `315` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `codex` | `gpt-6.3-astra` | `batch7_315-b8c97b14602d30ae279ac8e9abf489aa` | `INFORM` | `refuted` | `contradicted` | `A` | `True` | 2 |

## 2. Registro histórico de los 176 casos resueltos antes de Deltoryx Gate MCP

| Fila | Caso | Calculadora | Último run | Prompt | Arm A | Arm B | Arm C | Estado Arm C | Grado |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `1` | `batch4_1` | Creatinine Clearance (Cockcroft-Gault Equation) | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `2` | `batch4_2` | Creatinine Clearance (Cockcroft-Gault Equation) | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `5` | `batch5_5` | Creatinine Clearance (Cockcroft-Gault Equation) | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `E` |
| `21` | `unseen_21` | CKD-EPI Equations for Glomerular Filtration Rate | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `22` | `unseen_22` | CKD-EPI Equations for Glomerular Filtration Rate | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `insufficient_evidence` | `—` |
| `25` | `batch5_25` | CKD-EPI Equations for Glomerular Filtration Rate | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `insufficient_evidence` | `—` |
| `41` | `verified_41` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `42` | `verified_42` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | FAIL | `reproduced` | `E` |
| `47` | `batch6_47` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `105` | `batch6_105` | Calcium Correction for Hypoalbuminemia | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `C` |
| `121` | `verified_121` | Wells' Criteria for Pulmonary Embolism | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `122` | `verified_122` | Wells' Criteria for Pulmonary Embolism | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | PASS | PASS | `reproduced` | `E` |
| `127` | `batch6_127` | Wells' Criteria for Pulmonary Embolism | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `E` |
| `136` | `batch7_136` | Wells' Criteria for Pulmonary Embolism | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `141` | `batch2_141` | MDRD GFR Equation | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `142` | `batch2_142` | MDRD GFR Equation | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `145` | `batch5_145` | MDRD GFR Equation | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `181` | `batch3_181` | QTc Bazett Calculator | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `182` | `batch3_182` | QTc Bazett Calculator | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `201` | `verified_201` | Child-Pugh Score for Cirrhosis Mortality | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | PASS | PASS | PASS | `reproduced` | `E` |
| `202` | `verified_202` | Child-Pugh Score for Cirrhosis Mortality | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `205` | `batch5_205` | Child-Pugh Score for Cirrhosis Mortality | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | PASS | FAIL | `unresolved` | `—` |
| `217` | `batch8_217` | Child-Pugh Score for Cirrhosis Mortality | `unseen_batch8_codex_20261222T181939Z` | `gate-layers-planner-51` | PASS | FAIL | FAIL | `insufficient_evidence` | `—` |
| `219` | `batch7_219` | Child-Pugh Score for Cirrhosis Mortality | `unseen_batch7_pending4_nim_ultra550b_planner51_20261222T083736Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `221` | `batch4_221` | Wells' Criteria for DVT | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | PASS | PASS | PASS | `reproduced` | `E` |
| `222` | `batch4_222` | Wells' Criteria for DVT | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | PASS | PASS | PASS | `reproduced` | `E` |
| `227` | `batch6_227` | Wells' Criteria for DVT | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `237` | `batch7_237` | Wells' Criteria for DVT | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `241` | `batch2_241` | Revised Cardiac Risk Index for Pre-Operative Risk | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | PASS | PASS | `reproduced` | `E` |
| `242` | `batch2_242` | Revised Cardiac Risk Index for Pre-Operative Risk | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | PASS | PASS | PASS | `reproduced` | `E` |
| `247` | `batch6_247` | Revised Cardiac Risk Index for Pre-Operative Risk | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `258` | `batch7_258` | Revised Cardiac Risk Index for Pre-Operative Risk | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `261` | `unseen_261` | HEART Score for Major Cardiac Events | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `insufficient_evidence` | `—` |
| `262` | `unseen_262` | HEART Score for Major Cardiac Events | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | PASS | PASS | FAIL | `unresolved` | `—` |
| `265` | `batch5_265` | HEART Score for Major Cardiac Events | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | PASS | FAIL | FAIL | `insufficient_evidence` | `—` |
| `272` | `batch7_272` | HEART Score for Major Cardiac Events | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `281` | `unseen_281` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `282` | `unseen_282` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `285` | `batch5_285` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `290` | `batch8_290` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `unseen_batch8_codex_20261222T181939Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `C` |
| `294` | `batch7_294` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `unseen_batch7_pending4_nim_ultra550b_planner51_20261222T083736Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `301` | `batch4_301` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `E` |
| `302` | `batch4_302` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `E` |
| `307` | `batch6_307` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `315` | `batch7_315` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `unseen_batch7_pending4_nim_ultra550b_planner51_20261222T083736Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `321` | `batch2_321` | Maintenance Fluids Calculations | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | PASS | PASS | `reproduced` | `C` |
| `322` | `batch2_322` | Maintenance Fluids Calculations | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | PASS | PASS | `reproduced` | `C` |
| `327` | `batch6_327` | Maintenance Fluids Calculations | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `341` | `unseen_341` | MELD Na (UNOS/OPTN) | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `342` | `unseen_342` | MELD Na (UNOS/OPTN) | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `344` | `batch7_344` | MELD Na (UNOS/OPTN) | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | PASS | FAIL | `unresolved` | `—` |
| `345` | `batch5_345` | MELD Na (UNOS/OPTN) | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `361` | `verified_361` | HAS-BLED Score for Major Bleeding Risk | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | PASS | FAIL | FAIL | `unresolved` | `—` |
| `362` | `verified_362` | HAS-BLED Score for Major Bleeding Risk | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `365` | `batch5_365` | HAS-BLED Score for Major Bleeding Risk | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `369` | `batch7_369` | HAS-BLED Score for Major Bleeding Risk | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `381` | `batch4_381` | Sodium Correction for Hyperglycemia | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `382` | `batch4_382` | Sodium Correction for Hyperglycemia | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `387` | `batch6_387` | Sodium Correction for Hyperglycemia | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `C` |
| `401` | `verified_401` | Glasgow-Blatchford Bleeding Score (GBS) | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | PASS | FAIL | `unresolved` | `—` |
| `402` | `verified_402` | Glasgow-Blatchford Bleeding Score (GBS) | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | PASS | FAIL | FAIL | `unresolved` | `—` |
| `407` | `batch6_407` | Glasgow-Blatchford Bleeding Score (GBS) | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `410` | `batch7_410` | Glasgow-Blatchford Bleeding Score (GBS) | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `421` | `batch2_421` | Serum Osmolality | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | PASS | PASS | `reproduced` | `C` |
| `422` | `batch2_422` | Serum Osmolality | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | PASS | PASS | PASS | `reproduced` | `C` |
| `427` | `batch6_427` | Serum Osmolality | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `441` | `batch3_441` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | PASS | PASS | PASS | `reproduced` | `C` |
| `442` | `batch3_442` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `447` | `batch6_447` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `461` | `verified_461` | Charlson Comorbidity Index (CCI) | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `462` | `verified_462` | Charlson Comorbidity Index (CCI) | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `465` | `batch5_465` | Charlson Comorbidity Index (CCI) | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `471` | `batch7_471` | Charlson Comorbidity Index (CCI) | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `473` | `batch8_473` | Charlson Comorbidity Index (CCI) | `unseen_batch8_codex_20261222T181939Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `481` | `batch4_481` | FeverPAIN Score for Strep Pharyngitis | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | FAIL | `reproduced` | `E` |
| `482` | `batch4_482` | FeverPAIN Score for Strep Pharyngitis | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `487` | `batch6_487` | FeverPAIN Score for Strep Pharyngitis | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `501` | `batch2_501` | Free Water Deficit | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `502` | `batch2_502` | Free Water Deficit | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `507` | `batch6_507` | Free Water Deficit | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `521` | `batch4_521` | Anion Gap | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | PASS | PASS | PASS | `reproduced` | `E` |
| `522` | `batch4_522` | Anion Gap | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `541` | `verified_541` | CURB-65 Score for Pneumonia Severity | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `542` | `verified_542` | CURB-65 Score for Pneumonia Severity | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `546` | `batch8_546` | CURB-65 Score for Pneumonia Severity | `unseen_batch8_codex_20261222T181939Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `E` |
| `547` | `batch6_547` | CURB-65 Score for Pneumonia Severity | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `549` | `batch7_549` | CURB-65 Score for Pneumonia Severity | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `561` | `batch3_561` | Fractional Excretion of Sodium (FENa) | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `562` | `batch3_562` | Fractional Excretion of Sodium (FENa) | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `565` | `batch5_565` | Fractional Excretion of Sodium (FENa) | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `581` | `batch3_581` | LDL Calculated | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `582` | `batch3_582` | LDL Calculated | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | FAIL | `insufficient_evidence` | `—` |
| `601` | `batch2_601` | Framingham Risk Score for Hard Coronary Heart Disease | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `602` | `batch2_602` | Framingham Risk Score for Hard Coronary Heart Disease | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `605` | `batch5_605` | Framingham Risk Score for Hard Coronary Heart Disease | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `611` | `batch7_611` | Framingham Risk Score for Hard Coronary Heart Disease | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `621` | `unseen_621` | PERC Rule for Pulmonary Embolism | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `reproduced` | `E` |
| `622` | `unseen_622` | PERC Rule for Pulmonary Embolism | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `627` | `batch6_627` | PERC Rule for Pulmonary Embolism | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `637` | `batch7_637` | PERC Rule for Pulmonary Embolism | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `641` | `verified_641` | SIRS Criteria | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `642` | `verified_642` | SIRS Criteria | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | PASS | PASS | `reproduced` | `C` |
| `647` | `batch6_647` | SIRS Criteria | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `648` | `batch7_648` | SIRS Criteria | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `E` |
| `661` | `unseen_661` | QTc Fridericia Calculator | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | PASS | PASS | `reproduced` | `C` |
| `662` | `unseen_662` | QTc Fridericia Calculator | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | PASS | PASS | `reproduced` | `C` |
| `667` | `batch6_667` | QTc Fridericia Calculator | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `681` | `batch3_681` | QTc Framingham Calculator | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `682` | `batch3_682` | QTc Framingham Calculator | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `701` | `batch4_701` | QTc Hodges Calculator | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | PASS | PASS | PASS | `reproduced` | `C` |
| `702` | `batch4_702` | QTc Hodges Calculator | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `721` | `batch4_721` | QTc Rautaharju Calculator | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | PASS | PASS | PASS | `reproduced` | `C` |
| `722` | `batch4_722` | QTc Rautaharju Calculator | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `741` | `batch2_741` | Body Surface Area Calculator | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | PASS | PASS | PASS | `reproduced` | `C` |
| `742` | `batch2_742` | Body Surface Area Calculator | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | PASS | PASS | `reproduced` | `C` |
| `761` | `batch4_761` | Adjusted Body Weight | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `762` | `batch4_762` | Adjusted Body Weight | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `781` | `batch4_781` | Delta Gap | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `782` | `batch4_782` | Delta Gap | `unseen_batch4_planner49_20261219T195759Z` | `gate-layers-planner-49` | FAIL | PASS | PASS | `reproduced` | `C` |
| `801` | `batch3_801` | Delta Ratio | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `802` | `batch3_802` | Delta Ratio | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `821` | `batch3_821` | Albumin Corrected Anion Gap | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `822` | `batch3_822` | Albumin Corrected Anion Gap | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `827` | `batch6_827` | Albumin Corrected Anion Gap | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `841` | `batch3_841` | Albumin Corrected Delta Gap | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `842` | `batch3_842` | Albumin Corrected Delta Gap | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `861` | `batch3_861` | Albumin Corrected Delta Ratio | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `862` | `batch3_862` | Albumin Corrected Delta Ratio | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `867` | `batch6_867` | Albumin Corrected Delta Ratio | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `881` | `unseen_881` | PSI Score: Pneumonia Severity Index for CAP | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | PASS | PASS | `reproduced` | `E` |
| `882` | `unseen_882` | PSI Score: Pneumonia Severity Index for CAP | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `885` | `batch5_885` | PSI Score: Pneumonia Severity Index for CAP | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `889` | `batch7_889` | PSI Score: Pneumonia Severity Index for CAP | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `901` | `batch2_901` | Glasgow Coma Score (GCS) | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `902` | `batch2_902` | Glasgow Coma Score (GCS) | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | PASS | PASS | FAIL | `unresolved` | `—` |
| `905` | `batch5_905` | Glasgow Coma Score (GCS) | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `reproduced` | `E` |
| `921` | `verified_921` | APACHE II Score | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `922` | `verified_922` | APACHE II Score | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `925` | `batch5_925` | APACHE II Score | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `928` | `batch7_928` | APACHE II Score | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `931` | `batch8_931` | APACHE II Score | `unseen_batch8_codex_20261222T181939Z` | `gate-layers-planner-51` | PASS | FAIL | FAIL | `insufficient_evidence` | `—` |
| `941` | `verified_941` | Sequential Organ Failure Assessment (SOFA) Score | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | PASS | PASS | `reproduced` | `E` |
| `942` | `verified_942` | Sequential Organ Failure Assessment (SOFA) Score | `hard_scores_planner42_20261217T134012Z` | `gate-layers-planner-42` | FAIL | PASS | PASS | `reproduced` | `E` |
| `945` | `batch5_945` | Sequential Organ Failure Assessment (SOFA) Score | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `959` | `batch7_959` | Sequential Organ Failure Assessment (SOFA) Score | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `961` | `unseen_961` | Caprini Score for Venous Thromboembolism (2005) | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `reproduced` | `E` |
| `962` | `unseen_962` | Caprini Score for Venous Thromboembolism (2005) | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `965` | `batch5_965` | Caprini Score for Venous Thromboembolism (2005) | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `reproduced` | `E` |
| `973` | `batch7_973` | Caprini Score for Venous Thromboembolism (2005) | `unseen_batch7_planner51_20261222T080850Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `insufficient_evidence` | `—` |
| `977` | `batch8_977` | Caprini Score for Venous Thromboembolism (2005) | `unseen_batch8_codex_20261222T181939Z` | `gate-layers-planner-51` | PASS | FAIL | FAIL | `insufficient_evidence` | `—` |
| `981` | `batch2_981` | Estimated Due Date | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `E` |
| `982` | `batch2_982` | Estimated Due Date | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `985` | `batch5_985` | Estimated Due Date | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `1001` | `unseen_1001` | Steroid Conversion Calculator | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | PASS | PASS | PASS | `reproduced` | `C` |
| `1002` | `unseen_1002` | Steroid Conversion Calculator | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `1005` | `batch5_1005` | Steroid Conversion Calculator | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `C` |
| `1021` | `batch3_1021` | Target weight | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | FAIL | PASS | PASS | `reproduced` | `C` |
| `1022` | `batch3_1022` | Target weight | `unseen_batch3_planner48_20261219T173409Z` | `gate-layers-planner-48` | PASS | PASS | PASS | `reproduced` | `C` |
| `1041` | `unseen_1041` | Morphine Milligram Equivalents (MME) Calculator | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | PASS | PASS | `reproduced` | `C` |
| `1042` | `unseen_1042` | Morphine Milligram Equivalents (MME) Calculator | `unseen_frontier20_planner43_20261217T173048Z` | `gate-layers-planner-43` | FAIL | PASS | FAIL | `unresolved` | `—` |
| `1045` | `batch5_1045` | Morphine Milligram Equivalents (MME) Calculator | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | FAIL | PASS | `reproduced` | `C` |
| `1050` | `batch7_1050` | Morphine Milligram Equivalents (MME) Calculator | `unseen_batch7_pending4_nim_ultra550b_planner51_20261222T083736Z` | `gate-layers-planner-51` | FAIL | FAIL | FAIL | `unresolved` | `—` |
| `1061` | `batch2_1061` | Estimated Date of Conception | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | PASS | PASS | PASS | `reproduced` | `A` |
| `1062` | `batch2_1062` | Estimated Date of Conception | `unseen_batch2_planner46_20261217T224341Z` | `gate-layers-planner-46` | FAIL | FAIL | PASS | `reproduced` | `A` |
| `1067` | `batch6_1067` | Estimated Date of Conception | `unseen_batch6_planner51_20261221T215420Z` | `gate-layers-planner-51` | PASS | PASS | PASS | `reproduced` | `A` |
| `1081` | `ega_1081` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | FAIL | PASS | PASS | `reproduced` | `A` |
| `1082` | `ega_1082` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | FAIL | PASS | PASS | `reproduced` | `A` |
| `1083` | `ega_1083` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | PASS | PASS | PASS | `reproduced` | `A` |
| `1084` | `ega_1084` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | PASS | PASS | PASS | `reproduced` | `A` |
| `1085` | `ega_1085` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | FAIL | PASS | PASS | `reproduced` | `A` |
| `1086` | `ega_1086` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | FAIL | PASS | PASS | `reproduced` | `A` |
| `1087` | `ega_1087` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | PASS | PASS | PASS | `reproduced` | `A` |
| `1088` | `ega_1088` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | FAIL | PASS | PASS | `reproduced` | `A` |
| `1089` | `ega_1089` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | PASS | PASS | PASS | `reproduced` | `A` |
| `1090` | `ega_1090` | Estimated Gestational Age | `unseen_ega_planner50_20261219T204924Z` | `gate-layers-planner-50` | PASS | PASS | PASS | `reproduced` | `A` |
| `1093` | `batch5_1093` | Estimated Gestational Age | `unseen_batch5_planner51_20261221T200052Z` | `gate-layers-planner-51` | FAIL | PASS | PASS | `reproduced` | `A` |

## 1b. Bloque 01 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`19/20` (`95.0%`)**, `0` escalaciones, `48` rondas totales (`8` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_93` | `93` | Body Mass Index (BMI) | `chat-3c3f7cafafd01a61c021f161de744cdb` | `INFORM` | `rounding_review` | `C` | `31.3536 kg/m2` | 3 | 1 | PASS |
| `verified_163` | `163` | Ideal Body Weight | `chat-cb9637eea2b5ddf8f5fb155714b23484` | `INFORM` | `rounding_review` | `C` | `66.8425 kg` | 3 | 1 | PASS |
| `verified_70` | `70` | Mean Arterial Pressure (MAP) | `chat-d39c93afcb5f61f902b68e347e3ece3a` | `INFORM` | `rounding_review` | `E` | `68.3333 mmHg` | 3 | 1 | PASS |
| `verified_116` | `116` | Calcium Correction for Hypoalbuminemia | `chat-336fe06afccaff0e967012c60db911c5` | `INFORM` | `supported` | `C` | `8.36 mg/dL` | 3 | 1 | PASS |
| `verified_780` | `780` | Adjusted Body Weight | `chat-1509b980e7b61c9371ed5610aee040d3` | `INFORM` | `rounding_review` | `E` | `61.1858 kg` | 3 | 1 | PASS |
| `verified_847` | `847` | Albumin Corrected Delta Gap | `chat-8cb224eeaa8c2a5d94da6ca3e579ab80` | `INFORM` | `supported` | `C` | `1 mEq/L` | 3 | 1 | PASS |
| `verified_540` | `540` | Anion Gap | `chat-64c5a45a0faad6f0f5971c7e1414094a` | `INFORM` | `supported` | `C` | `-9 mEq/L` | 2 | 0 | PASS |
| `verified_758` | `758` | Body Surface Area Calculator | `chat-c77e5634bd6ddb332815a0bc9311cf86` | `INFORM` | `rounding_review` | `C` | `1.8443 m^2` | 2 | 0 | PASS |
| `verified_787` | `787` | Delta Gap | `chat-d0c33191b808c5b6155792ea3695f1af` | `INFORM` | `supported` | `C` | `12 mEq/L` | 3 | 1 | PASS |
| `verified_817` | `817` | Delta Ratio | `chat-4c323caf777ff135ebc14834a2292586` | `INFORM` | `supported` | `C` | `1.5` | 2 | 0 | PASS |
| `verified_592` | `592` | LDL Calculated | `chat-f38632414395fa4b02265e484061a837` | `INFORM` | `supported` | `C` | `128 mg/dL` | 2 | 0 | PASS |
| `verified_183` | `183` | QTc Bazett Calculator | `chat-c3c244e16999411f91a46df527fd693e` | `INFORM` | `rounding_review` | `E` | `641.9424 ms` | 2 | 0 | PASS |
| `verified_685` | `685` | QTc Framingham Calculator | `chat-28bf02aafceb4d53b716c98707fe6cc2` | `INFORM` | `rounding_review` | `E` | `262.6667 ms` | 2 | 0 | PASS |
| `verified_715` | `715` | QTc Hodges Calculator | `chat-d5db8cd27d78d4c76d03e7d745229116` | `INFORM` | `supported` | `E` | `493.75 ms` | 2 | 0 | PASS |
| `verified_731` | `731` | QTc Rautaharju Calculator | `chat-13b71b1dc72484c1bea0f34101b4fb9b` | `INFORM` | `rounding_review` | `E` | `314.7389 ms` | 2 | 0 | PASS |
| `verified_1027` | `1027` | Target weight | `chat-9ff0d3a69c2a4bfa28190a96d09ca9c6` | `INFORM` | `supported` | `E` | `57.4076 kg` | 2 | 0 | PASS |
| `verified_836` | `836` | Albumin Corrected Anion Gap | `chat-b0b2605b50f956a27f44f6fa4915cadf` | `INFORM` | `supported` | `C` | `14 mEq/L` | 2 | 0 | PASS |
| `verified_878` | `878` | Albumin Corrected Delta Ratio | `chat-f0c7a7849f2d3f23a0b6ec448e5325af` | `INFORM` | `supported` | `C` | `0.25` | 3 | 1 | PASS |
| `verified_53` | `53` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-7abdda08d94a19dc5732b057d6497f67` | `INFORM` | `supported` | `E` | `4 points` | 2 | 0 | FAIL |
| `verified_40` | `40` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-23a9f7aa7490c4d2eb1969761855322b` | `INFORM` | `rounding_review` | `E` | `40.4328 mL/min/1.73m2` | 2 | 0 | PASS |

## 1c. Bloque 02 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`20/20` (`100.0%`)**, `0` escalaciones, `47` rondas totales (`7` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_100` | `100` | Body Mass Index (BMI) | `chat-d092b09a3fa0e40b01af126c46d46afc` | `INFORM` | `rounding_review` | `C` | `15.6185 kg/m2` | 2 | 0 | PASS |
| `verified_165` | `165` | Ideal Body Weight | `chat-64db7afa4553c109ca6675c150d7dfed` | `INFORM` | `rounding_review` | `C` | `60.5039 kg` | 2 | 0 | PASS |
| `verified_69` | `69` | Mean Arterial Pressure (MAP) | `chat-f7fd7cb74f79dd679d4f3547a7349e26` | `INFORM` | `supported` | `E` | `96 mmHg` | 3 | 1 | PASS |
| `verified_106` | `106` | Calcium Correction for Hypoalbuminemia | `chat-755a10e63ba07e946aa1593608c7ce3f` | `INFORM` | `supported` | `C` | `13.47 mg/dL` | 2 | 0 | PASS |
| `verified_769` | `769` | Adjusted Body Weight | `chat-98561a250f3f7a8b464a79c9054cfe40` | `INFORM` | `rounding_review` | `C` | `63.8546 kg` | 3 | 1 | PASS |
| `verified_843` | `843` | Albumin Corrected Delta Gap | `chat-3a819d10ec5dfc40e6492a935ae56e05` | `INFORM` | `supported` | `C` | `19.5 mEq/L` | 3 | 1 | PASS |
| `verified_538` | `538` | Anion Gap | `chat-7d5eca81f1054e23f23cd15a9a8c4f9a` | `INFORM` | `supported` | `C` | `14 mEq/L` | 2 | 0 | PASS |
| `verified_745` | `745` | Body Surface Area Calculator | `chat-cde8ba787366e07c0031afd1c787b9c0` | `INFORM` | `rounding_review` | `C` | `1.6496 m^2` | 2 | 0 | PASS |
| `verified_20` | `20` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-7af98b0e611a30b13472114b7cebea30` | `INFORM` | `rounding_review` | `E` | `63.2738 mL/min` | 3 | 1 | PASS |
| `verified_783` | `783` | Delta Gap | `chat-709cf6b12565aafa338d7bf96545e658` | `INFORM` | `supported` | `C` | `25 mEq/L` | 2 | 0 | PASS |
| `verified_813` | `813` | Delta Ratio | `chat-f5eec8725f1f0417cbf2779500a11f6e` | `INFORM` | `rounding_review` | `C` | `-0.5714` | 2 | 0 | PASS |
| `verified_1073` | `1073` | Estimated Date of Conception | `chat-8e6feadf45b1fb347c83f779214763ec` | `INFORM` | `supported` | `A` | `2003-06-27` | 2 | 0 | PASS |
| `verified_994` | `994` | Estimated Due Date | `chat-775a2d429b56c6067ba9124e360b8c66` | `INFORM` | `supported` | `C` | `2003-08-29` | 2 | 0 | PASS |
| `verified_495` | `495` | FeverPAIN Score for Strep Pharyngitis | `chat-cbdfe6b69b5af83afad967b3c4d4b7f4` | `INFORM` | `supported` | `E` | `4 points` | 3 | 1 | PASS |
| `verified_569` | `569` | Fractional Excretion of Sodium (FENa) | `chat-93082ec5e660c086a669d676a5a7680f` | `INFORM` | `rounding_review` | `C` | `0.6055 percent` | 3 | 1 | PASS |
| `verified_520` | `520` | Free Water Deficit | `chat-db5ad26e9bd31d26414f85a6200b97cc` | `INFORM` | `supported` | `E` | `0.225 kg` | 2 | 0 | PASS |
| `verified_904` | `904` | Glasgow Coma Score (GCS) | `chat-d1a47574c40fffa5ecea856c0db09da7` | `INFORM` | `supported` | `E` | `9 points` | 2 | 0 | PASS |
| `verified_460` | `460` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `chat-8775c3b6978940323e940f9f6c13c1da` | `INFORM` | `rounding_review` | `E` | `0.8889` | 3 | 1 | PASS |
| `verified_598` | `598` | LDL Calculated | `chat-13246f80682194cecd99892a71398e48` | `INFORM` | `supported` | `C` | `92.6 mg/dL` | 2 | 0 | PASS |
| `verified_160` | `160` | MDRD GFR Equation | `chat-a940225e4ee73894bf48eccaf248dc55` | `INFORM` | `rounding_review` | `E` | `7.5102 mL/min/1.73m2` | 2 | 0 | PASS |

## 1d. Bloque 03 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`19/20` (`95.0%`)**, `1` escalación (`verified_429`), `44` rondas totales (`4` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_99` | `99` | Body Mass Index (BMI) | `chat-a745e3aa2ca42d950f073dcc371cb5cb` | `INFORM` | `rounding_review` | `C` | `18.5185 kg/m2` | 2 | 0 | PASS |
| `verified_169` | `169` | Ideal Body Weight | `chat-8fdce41bf7fb3dcf050744bbbb4af946` | `INFORM` | `unconfirmed_discrepancy` | `E` | `79.5197 kg` | 3 | 1 | PASS |
| `verified_64` | `64` | Mean Arterial Pressure (MAP) | `chat-9b58731122c8d69dd8cace6ef5a54b52` | `INFORM` | `supported` | `E` | `70 mmHg` | 3 | 1 | PASS |
| `verified_103` | `103` | Calcium Correction for Hypoalbuminemia | `chat-c3ff7402b56529ca7790ad34e7ee6489` | `INFORM` | `supported` | `C` | `8.66 mg/dL` | 3 | 1 | PASS |
| `verified_333` | `333` | Maintenance Fluids Calculations | `chat-14f1d25515b58bb12991cacef1511fa3` | `INFORM` | `supported` | `C` | `111 mL/hr` | 2 | 0 | PASS |
| `verified_194` | `194` | QTc Bazett Calculator | `chat-da602fddda4461b5dac894e4b5825e69` | `INFORM` | `rounding_review` | `E` | `424.9096 ms` | 2 | 0 | PASS |
| `verified_699` | `699` | QTc Framingham Calculator | `chat-9166010bb50c4723afef43f73cce3545` | `INFORM` | `supported` | `E` | `449.5 ms` | 2 | 0 | PASS |
| `verified_673` | `673` | QTc Fridericia Calculator | `chat-2f4c60dbe941318cb2c35114cb7b1c70` | `INFORM` | `rounding_review` | `E` | `606.0606 ms` | 2 | 0 | PASS |
| `verified_718` | `718` | QTc Hodges Calculator | `chat-a09861ad910ad1ea8f72337f82546bef` | `INFORM` | `supported` | `E` | `601.25 ms` | 2 | 0 | PASS |
| `verified_729` | `729` | QTc Rautaharju Calculator | `chat-0abff7fc6021c821d526ee645f9b101a` | `INFORM` | `rounding_review` | `E` | `228.3778 ms` | 2 | 0 | PASS |
| `verified_429` | `429` | Serum Osmolality | `chat-093de4d972774586ac376287ef9221fc` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_393` | `393` | Sodium Correction for Hyperglycemia | `chat-cadff2fb6f1f019b5055adcd5fefad6b` | `INFORM` | `supported` | `C` | `105.56 mEq/L` | 2 | 0 | PASS |
| `verified_1020` | `1020` | Steroid Conversion Calculator | `chat-91a20b4e66cff11005e3599b1d9b8730` | `INFORM` | `rounding_review` | `C` | `186.9333 mg` | 2 | 0 | PASS |
| `verified_1039` | `1039` | Target weight | `chat-977bf4e1fa631d8bd15cbae86a870ef5` | `INFORM` | `supported` | `E` | `68.688 kg` | 2 | 0 | PASS |
| `verified_779` | `779` | Adjusted Body Weight | `chat-5222c3a10eb9c0066571580653703412` | `INFORM` | `rounding_review` | `C` | `67.9024 kg` | 2 | 0 | PASS |
| `verified_834` | `834` | Albumin Corrected Anion Gap | `chat-f4837e3e931933e9f28c6361b7470f8c` | `INFORM` | `supported` | `C` | `8.5 mEq/L` | 2 | 0 | PASS |
| `verified_855` | `855` | Albumin Corrected Delta Gap | `chat-6fba1f68629fd3cdd9c68094af9c7711` | `INFORM` | `supported` | `E` | `-4.75 mEq/L` | 3 | 1 | PASS |
| `verified_880` | `880` | Albumin Corrected Delta Ratio | `chat-ee2fc736cd8ff69b5808b35f8820c411` | `INFORM` | `rounding_review` | `C` | `0.3214` | 2 | 0 | PASS |
| `verified_523` | `523` | Anion Gap | `chat-f3edbbb2ceaf13825f319c87bc3f2a0c` | `INFORM` | `supported` | `C` | `14 mEq/L` | 2 | 0 | PASS |
| `verified_756` | `756` | Body Surface Area Calculator | `chat-b22853147e89604cd00adce39042e8fe` | `INFORM` | `rounding_review` | `C` | `1.7365 m^2` | 2 | 0 | PASS |

## 1e. Bloque 04 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`19/20` (`95.0%`)**, `0` escalaciones, `46` rondas totales (`6` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_86` | `86` | Body Mass Index (BMI) | `chat-8fd8991561cec83fcf171bbc3cc1a1e9` | `INFORM` | `rounding_review` | `C` | `22.9926 kg/m2` | 2 | 0 | PASS |
| `verified_180` | `180` | Ideal Body Weight | `chat-3639a6c3d61839286cbd11492105131e` | `INFORM` | `rounding_review` | `E` | `56.8819 kg` | 2 | 0 | PASS |
| `verified_62` | `62` | Mean Arterial Pressure (MAP) | `chat-d89c40275774443e25c3d8d443f52272` | `INFORM` | `rounding_review` | `E` | `56.6667 mmHg` | 3 | 1 | PASS |
| `verified_43` | `43` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-6415d684ba2b649e4c61877494fbeaef` | `INFORM` | `supported` | `E` | `4 points` | 2 | 0 | FAIL |
| `verified_24` | `24` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-87e2afbb22233129ac66096367307b71` | `INFORM` | `rounding_review` | `C` | `23.4218 mL/min/1.73m2` | 2 | 0 | PASS |
| `verified_102` | `102` | Calcium Correction for Hypoalbuminemia | `chat-9a3ffca04f4d3dbf2c222a28d0e7c0d9` | `INFORM` | `supported` | `C` | `8.56 mg/dL` | 2 | 0 | PASS |
| `verified_309` | `309` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-1828e77e577ab8cb15cdcd0ce2b000b4` | `INFORM` | `supported` | `E` | `4 points` | 2 | 0 | PASS |
| `verified_6` | `6` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-f9856b8920e27a88356765a9e89dc15f` | `INFORM` | `rounding_review` | `C` | `83.939 mL/min` | 3 | 1 | PASS |
| `verified_799` | `799` | Delta Gap | `chat-c2036a6db6e94239ae57dd605960c2d0` | `INFORM` | `supported` | `C` | `7 mEq/L` | 2 | 0 | PASS |
| `verified_808` | `808` | Delta Ratio | `chat-79916da52ae78b6273f7e9703e29e98e` | `INFORM` | `rounding_review` | `C` | `1.5976` | 2 | 0 | PASS |
| `verified_1074` | `1074` | Estimated Date of Conception | `chat-d76393a781c8079afa00a822c1d4827a` | `INFORM` | `supported` | `E` | `2010-06-09` | 2 | 0 | PASS |
| `verified_991` | `991` | Estimated Due Date | `chat-c82eed2fe41eb6230effa25ade224d02` | `INFORM` | `supported` | `E` | `2009-04-14` | 2 | 0 | PASS |
| `verified_486` | `486` | FeverPAIN Score for Strep Pharyngitis | `chat-0db9b2eb8480a880d2fa66dceb694b11` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_575` | `575` | Fractional Excretion of Sodium (FENa) | `chat-49292e16117b091513c942f64c2b18f6` | `INFORM` | `supported` | `C` | `0.345 percent` | 2 | 0 | PASS |
| `verified_603` | `603` | Framingham Risk Score for Hard Coronary Heart Disease | `chat-e6a0b57446779e22840914a6e68c4134` | `INFORM` | `rounding_review` | `E` | `0.896 percent` | 3 | 1 | PASS |
| `verified_515` | `515` | Free Water Deficit | `chat-ecfcdbeb5f151a4e5b974986ac94b28a` | `INFORM` | `supported` | `E` | `16.425 kg` | 3 | 1 | PASS |
| `verified_915` | `915` | Glasgow Coma Score (GCS) | `chat-846dadd25628da417207855534056b95` | `INFORM` | `supported` | `E` | `9 points` | 2 | 0 | PASS |
| `verified_419` | `419` | Glasgow-Blatchford Bleeding Score (GBS) | `chat-01c9a3748dfb445b60117aedad2095d6` | `INFORM` | `supported` | `E` | `16 points` | 2 | 0 | PASS |
| `verified_370` | `370` | HAS-BLED Score for Major Bleeding Risk | `chat-3497f19f36313226876dca69f3d3f95b` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_279` | `279` | HEART Score for Major Cardiac Events | `chat-1f2da8973a37e3b6dc058969a31c6fee` | `INFORM` | `supported` | `E` | `9 points` | 4 | 2 | PASS |

## 1f. Bloque 05 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`19/20` (`95.0%`)**, `1` escalación (`verified_590`), `51` rondas totales (`11` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_90` | `90` | Body Mass Index (BMI) | `chat-6857b77533574d3b44b3931752859743` | `INFORM` | `rounding_review` | `C` | `24.2424 kg/m2` | 2 | 0 | PASS |
| `verified_456` | `456` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `chat-0fe9bbc9fda0b668de55bfac9a5905f9` | `INFORM` | `rounding_review` | `E` | `5.4568` | 2 | 0 | PASS |
| `verified_178` | `178` | Ideal Body Weight | `chat-2b37f976e65f99772cdb316ef88f628f` | `INFORM` | `rounding_review` | `C` | `48.7598 kg` | 2 | 0 | PASS |
| `verified_590` | `590` | LDL Calculated | `chat-fc6585d51842bd682606acc8772e8a98` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_147` | `147` | MDRD GFR Equation | `chat-3be19758f5edadbf042559e699dde8ed` | `INFORM` | `rounding_review` | `E` | `38.1372 mL/min/1.73m2` | 3 | 1 | PASS |
| `verified_349` | `349` | MELD Na (UNOS/OPTN) | `chat-b1671833345c1be3b47138c92f46d6e4` | `INFORM` | `supported` | `C` | `25.805 points` | 4 | 2 | PASS |
| `verified_339` | `339` | Maintenance Fluids Calculations | `chat-ce2b52e53260a8fcf0ad10f272d99367` | `INFORM` | `supported` | `C` | `79.5 mL/hr` | 2 | 0 | PASS |
| `verified_61` | `61` | Mean Arterial Pressure (MAP) | `chat-890c461ecf6a2d4a4e1ace80b175fae4` | `INFORM` | `supported` | `E` | `100 mmHg` | 3 | 1 | PASS |
| `verified_1051` | `1051` | Morphine Milligram Equivalents (MME) Calculator | `chat-7d286f9f1f53ba2e71647aaab0622fff` | `INFORM` | `supported` | `E` | `94 mg/day` | 2 | 0 | PASS |
| `verified_634` | `634` | PERC Rule for Pulmonary Embolism | `chat-933718ac1e05999fe7b56d5ddb9f0f9e` | `INFORM` | `supported` | `E` | `3 points` | 4 | 2 | PASS |
| `verified_890` | `890` | PSI Score: Pneumonia Severity Index for CAP | `chat-e8e052dff70b0b32cc7f70b726364478` | `INFORM` | `supported` | `E` | `106 points` | 2 | 0 | PASS |
| `verified_195` | `195` | QTc Bazett Calculator | `chat-593ead2249042c68dce47dbe0180d7a0` | `INFORM` | `rounding_review` | `E` | `581.6804 ms` | 2 | 0 | PASS |
| `verified_686` | `686` | QTc Framingham Calculator | `chat-41b7976bbcb38896b3fb81b064274fbf` | `INFORM` | `supported` | `E` | `271 ms` | 2 | 0 | PASS |
| `verified_672` | `672` | QTc Fridericia Calculator | `chat-34f09a9195fd695d50327b545b72b4fa` | `INFORM` | `rounding_review` | `E` | `312.1761 ms` | 2 | 0 | PASS |
| `verified_707` | `707` | QTc Hodges Calculator | `chat-5e9d5c9c154e4c8d82ac2e5289619cec` | `INFORM` | `supported` | `E` | `326.5 ms` | 2 | 0 | PASS |
| `verified_723` | `723` | QTc Rautaharju Calculator | `chat-43cafb6ab658f3df063261145808d453` | `INFORM` | `rounding_review` | `E` | `638.0833 ms` | 2 | 0 | PASS |
| `verified_253` | `253` | Revised Cardiac Risk Index for Pre-Operative Risk | `chat-bd0d574b3bb0c44232b017b342b78a38` | `INFORM` | `supported` | `E` | `2 points` | 4 | 2 | PASS |
| `verified_658` | `658` | SIRS Criteria | `chat-5111ec0d0fa9c76fc54f0017b10ea7dd` | `INFORM` | `supported` | `E` | `2 points` | 3 | 1 | PASS |
| `verified_958` | `958` | Sequential Organ Failure Assessment (SOFA) Score | `chat-2d0b516eb49d0972dfb1073dce808149` | `INFORM` | `supported` | `E` | `9 points` | 4 | 2 | PASS |
| `verified_423` | `423` | Serum Osmolality | `chat-dbb6555eb211df390cf50a7d7aea86fb` | `INFORM` | `rounding_review` | `C` | `300.9603 mOsm/kg` | 2 | 0 | PASS |

## 1g. Bloque 06 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`20/20` (`100.0%`)**, `0` escalaciones, `58` rondas totales (`18` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_384` | `384` | Sodium Correction for Hyperglycemia | `chat-ff58bffb2c77fe2e430699062c2633ae` | `INFORM` | `supported` | `E` | `137.248` | 4 | 2 | PASS |
| `verified_1015` | `1015` | Steroid Conversion Calculator | `chat-7eb717084c58e182d92196cd7b676c5f` | `INFORM` | `supported` | `E` | `102.335` | 4 | 2 | PASS |
| `verified_1032` | `1032` | Target weight | `chat-d6959c7edd09abeefadb2154286c922b` | `INFORM` | `supported` | `E` | `38.8963` | 4 | 2 | PASS |
| `verified_238` | `238` | Wells' Criteria for DVT | `chat-252b92bc0feb27116e8d06c148b30ce7` | `INFORM` | `supported` | `E` | `3` | 3 | 1 | PASS |
| `verified_140` | `140` | Wells' Criteria for Pulmonary Embolism | `chat-f739734e702bf5f3f3771c506b73f857` | `INFORM` | `supported` | `E` | `0` | 2 | 0 | PASS |
| `verified_932` | `932` | APACHE II Score | `chat-b46cf891de92e23d9ec525cd0b4dbc97` | `INFORM` | `supported` | `E` | `28` | 2 | 0 | PASS |
| `verified_778` | `778` | Adjusted Body Weight | `chat-bb33ab0bae286c8b8b8bd9575375c102` | `INFORM` | `rounding_review` | `E` | `59.3457 kg` | 2 | 0 | PASS |
| `verified_838` | `838` | Albumin Corrected Anion Gap | `chat-f8efb363fc71a68626873525414aa3ed` | `INFORM` | `supported` | `C` | `25.35` | 3 | 1 | PASS |
| `verified_853` | `853` | Albumin Corrected Delta Gap | `chat-bade0c9a9ae2ce2a6138cc85f796c5a2` | `INFORM` | `supported` | `C` | `-4` | 3 | 1 | PASS |
| `verified_871` | `871` | Albumin Corrected Delta Ratio | `chat-a58417481885799b7e35730b17ff0705` | `INFORM` | `rounding_review` | `C` | `0.4792` | 2 | 0 | PASS |
| `verified_529` | `529` | Anion Gap | `chat-c6bbdfb21703ef1d38a073fb394b72df` | `INFORM` | `supported` | `C` | `14` | 2 | 0 | PASS |
| `verified_85` | `85` | Body Mass Index (BMI) | `chat-48bf3f66635ca3c12f91da567f4e3527` | `INFORM` | `rounding_review` | `C` | `23.9512` | 2 | 0 | PASS |
| `verified_748` | `748` | Body Surface Area Calculator | `chat-0b4400dfd118163badbb494a2ddf3013` | `INFORM` | `rounding_review` | `C` | `1.2333` | 2 | 0 | PASS |
| `verified_44` | `44` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-c7449ba8e8b58f58872fc14ac8224294` | `INFORM` | `supported` | `E` | `4` | 4 | 2 | PASS |
| `verified_39` | `39` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-a27ff013c55318699c151816ccdfd1b3` | `INFORM` | `rounding_review` | `C` | `29.9375` | 2 | 0 | PASS |
| `verified_557` | `557` | CURB-65 Score for Pneumonia Severity | `chat-8d0f1c771efa0e8f357b60a18c2bf4b6` | `INFORM` | `supported` | `E` | `4` | 4 | 2 | PASS |
| `verified_113` | `113` | Calcium Correction for Hypoalbuminemia | `chat-7db09c9af51e4c5286d0fd97d25e3fc9` | `INFORM` | `supported` | `C` | `24.26` | 3 | 1 | PASS |
| `verified_980` | `980` | Caprini Score for Venous Thromboembolism (2005) | `chat-e7fe79a29fea9b22940f8cd60ce7cfa2` | `INFORM` | `supported` | `E` | `14` | 4 | 2 | PASS |
| `verified_304` | `304` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-d9b119ee0910a2ab92a0b147bdb2e5bc` | `INFORM` | `supported` | `E` | `0` | 3 | 1 | PASS |
| `verified_464` | `464` | Charlson Comorbidity Index (CCI) | `chat-b4858284efd86b098c75111c9c2dad8d` | `INFORM` | `supported` | `E` | `0` | 3 | 1 | PASS |

## 1h. Bloque 07 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`16/20` (`80.0%`)**, **`16/18` (`88.9%`)** en veredictos `INFORM`, `2` escalaciones (`verified_914`, `verified_458`), `2` fallos (`verified_371`, `verified_347`), `49` rondas totales (`11` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_215` | `215` | Child-Pugh Score for Cirrhosis Mortality | `chat-5d51ead245d8aa4c1eb4668922e25718` | `INFORM` | `supported` | `E` | `8` | 3 | 1 | PASS |
| `verified_12` | `12` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-4c6bef6417fdedbf8bb41a4e18a2de38` | `INFORM` | `rounding_review` | `E` | `64.8106 mL/min` | 2 | 0 | PASS |
| `verified_789` | `789` | Delta Gap | `chat-7061390f9aa86fc655c17626bea77069` | `INFORM` | `supported` | `E` | `6 mEq/L` | 2 | 0 | PASS |
| `verified_816` | `816` | Delta Ratio | `chat-3ed2262df6e89f31ec345b380b477d5d` | `INFORM` | `supported` | `C` | `-0.4` | 2 | 0 | PASS |
| `verified_1063` | `1063` | Estimated Date of Conception | `chat-b1cd3ce089e8ce917b2acb8f6785ed7a` | `INFORM` | `supported` | `E` | `2003-04-25` | 3 | 1 | PASS |
| `verified_989` | `989` | Estimated Due Date | `chat-f9093f8a983c6ffb187d08e965c27355` | `INFORM` | `supported` | `E` | `2021-10-08` | 2 | 0 | PASS |
| `verified_489` | `489` | FeverPAIN Score for Strep Pharyngitis | `chat-ec7fdd6f71dc4c7fcf631b1e894931dc` | `INFORM` | `supported` | `E` | `4` | 2 | 0 | PASS |
| `verified_289` | `289` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `chat-0a0c389d32d725a67d706d40353454c2` | `INFORM` | `rounding_review` | `E` | `4.4444` | 2 | 0 | PASS |
| `verified_563` | `563` | Fractional Excretion of Sodium (FENa) | `chat-273b706c4bb8af4a2e3d5dc57252d001` | `INFORM` | `rounding_review` | `C` | `0.2709 percent` | 2 | 0 | PASS |
| `verified_620` | `620` | Framingham Risk Score for Hard Coronary Heart Disease | `chat-a1a88020f99d647264df7f75d08df127` | `INFORM` | `rounding_review` | `E` | `16.7775 percent` | 3 | 1 | PASS |
| `verified_514` | `514` | Free Water Deficit | `chat-3965090a84d975e38707c4ca80e67de7` | `INFORM` | `rounding_review` | `E` | `-1.5643 kg` | 3 | 1 | PASS |
| `verified_914` | `914` | Glasgow Coma Score (GCS) | `chat-feb2f16d446efad367dd135748be38d6` | `ESCALATE` | `review_required` | `—` | `—` | 3 | 2 | ESCALATE |
| `verified_405` | `405` | Glasgow-Blatchford Bleeding Score (GBS) | `chat-0a7d236e9cc1e696117655dc3a6960f0` | `INFORM` | `supported` | `E` | `14` | 2 | 0 | PASS |
| `verified_371` | `371` | HAS-BLED Score for Major Bleeding Risk | `chat-6d83dd916020d939bcbb85a2aa4920cf` | `INFORM` | `supported` | `E` | `0` | 3 | 1 | FAIL |
| `verified_277` | `277` | HEART Score for Major Cardiac Events | `chat-c9832cf5f6f9973e82c8358991db2a38` | `INFORM` | `supported` | `E` | `4` | 3 | 1 | PASS |
| `verified_458` | `458` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `chat-a8485ef9f5518835aff84bd12e16010e` | `ESCALATE` | `review_required` | `—` | `—` | 4 | 3 | ESCALATE |
| `verified_161` | `161` | Ideal Body Weight | `chat-91a339272bf1b180d12a1dbeca57f939` | `INFORM` | `rounding_review` | `E` | `55.0709 kg` | 2 | 0 | PASS |
| `verified_593` | `593` | LDL Calculated | `chat-cbfc5c4c714173203b258654698c4775` | `INFORM` | `supported` | `C` | `59 mg/dL` | 2 | 0 | PASS |
| `verified_153` | `153` | MDRD GFR Equation | `chat-453a98304406f474a02f336b7d1fd187` | `INFORM` | `rounding_review` | `E` | `11.9979 mL/min/1.73m2` | 2 | 0 | PASS |
| `verified_347` | `347` | MELD Na (UNOS/OPTN) | `chat-caf0a6eb2f2ab02bc7822b5f1e0bd7cb` | `INFORM` | `unconfirmed_discrepancy` | `C` | `27.488` | 2 | 0 | FAIL |

## 1i. Bloque 08 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`17/20` (`85.0%`)**, **`17/17` (`100.0%`)** en veredictos `INFORM`, `3` escalaciones (`verified_433`, `verified_395` epistémicas; `verified_734` formal), `47` rondas totales (`8` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_325` | `325` | Maintenance Fluids Calculations | `chat-a2701437bd4c79decca10325c4a4c3ce` | `INFORM` | `supported` | `C` | `85 mL/hr` | 2 | 0 | PASS |
| `verified_75` | `75` | Mean Arterial Pressure (MAP) | `chat-c45b3d995d161f4921c4aa9e36ac7364` | `INFORM` | `rounding_review` | `E` | `53.3333 mmHg` | 3 | 1 | PASS |
| `verified_1055` | `1055` | Morphine Milligram Equivalents (MME) Calculator | `chat-3255e2defc414719e2982d8e77594dee` | `INFORM` | `supported` | `E` | `12 mg/day` | 2 | 0 | PASS |
| `verified_623` | `623` | PERC Rule for Pulmonary Embolism | `chat-7c3024598b0f1f74a1046e85d8945998` | `INFORM` | `supported` | `E` | `3` | 3 | 1 | PASS |
| `verified_900` | `900` | PSI Score: Pneumonia Severity Index for CAP | `chat-e64339456aeb5be7439a076593ac7454` | `INFORM` | `supported` | `E` | `175` | 2 | 0 | PASS |
| `verified_192` | `192` | QTc Bazett Calculator | `chat-d98c44a2ba05dad2cab402050bfa8789` | `INFORM` | `rounding_review` | `E` | `540.4828 ms` | 2 | 0 | PASS |
| `verified_696` | `696` | QTc Framingham Calculator | `chat-115ca73d3f94e30aa486da07aed44da7` | `INFORM` | `supported` | `E` | `382 ms` | 2 | 0 | PASS |
| `verified_669` | `669` | QTc Fridericia Calculator | `chat-4d2e5f29debb7b6c8af900241c8e14c1` | `INFORM` | `rounding_review` | `E` | `395.6761 ms` | 2 | 0 | PASS |
| `verified_716` | `716` | QTc Hodges Calculator | `chat-314f2994baee6a874a061ae532dee109` | `INFORM` | `supported` | `E` | `329.25 ms` | 2 | 0 | PASS |
| `verified_734` | `734` | QTc Rautaharju Calculator | `chat-399cd2da5688a1555bd946f718127d85` | `ESCALATE` | `review_required` | `—` | `—` | 3 | 2 | ESCALATE |
| `verified_260` | `260` | Revised Cardiac Risk Index for Pre-Operative Risk | `chat-602b7fd8036bb5d4a0d7851eaa356269` | `INFORM` | `supported` | `E` | `2` | 2 | 0 | PASS |
| `verified_649` | `649` | SIRS Criteria | `chat-522bdba419cb2d0376c153b8afc98a0e` | `INFORM` | `supported` | `E` | `1` | 2 | 0 | PASS |
| `verified_949` | `949` | Sequential Organ Failure Assessment (SOFA) Score | `chat-7d36e38cf483868405e1cc75b5c972d3` | `INFORM` | `supported` | `E` | `9` | 4 | 2 | PASS |
| `verified_433` | `433` | Serum Osmolality | `chat-cc5e654a7daebfc68dc94eac9f8cff0c` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_395` | `395` | Sodium Correction for Hyperglycemia | `chat-ba6ccb34d7be0b0661888495286faa0a` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_1014` | `1014` | Steroid Conversion Calculator | `chat-2f91241fdab12e813ded65da5ff11dc0` | `INFORM` | `supported` | `C` | `188.276 mg` | 2 | 0 | PASS |
| `verified_1026` | `1026` | Target weight | `chat-b893e0488023b061ae5dfdcca22ac48d` | `INFORM` | `rounding_review` | `C` | `88.7085 kg` | 2 | 0 | PASS |
| `verified_225` | `225` | Wells' Criteria for DVT | `chat-4eb29d556b00b7bbf553541823b2ce24` | `INFORM` | `supported` | `E` | `2` | 2 | 0 | PASS |
| `verified_139` | `139` | Wells' Criteria for Pulmonary Embolism | `chat-41123107e7114daa9370c453d38b7ee2` | `INFORM` | `supported` | `E` | `0` | 3 | 1 | PASS |
| `verified_924` | `924` | APACHE II Score | `chat-9e67ee635b5a227f870f1970a90c65e5` | `INFORM` | `supported` | `E` | `12` | 3 | 1 | PASS |

## 1j. Bloque 09 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos)

- **Resultado contra límites oficiales:** **`18/20` (`90.0%`)**, **`18/18` (`100.0%`)** en veredictos `INFORM`, `2` escalaciones, `0` fallos, `49` rondas totales (`10` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_774` | `774` | Adjusted Body Weight | `chat-75f31dffb6a8501ed80739be275a33b5` | `INFORM` | `rounding_review` | `E` | `56.7126 kg` | 3 | 1 | PASS |
| `verified_825` | `825` | Albumin Corrected Anion Gap | `chat-e3646f22fa1b536db8faf3fcd12477d2` | `INFORM` | `supported` | `C` | `26.5 mEq/L` | 3 | 1 | PASS |
| `verified_848` | `848` | Albumin Corrected Delta Gap | `chat-73566ed1d904ef7f3545d4ed08a52a8d` | `INFORM` | `supported` | `C` | `0.5 mEq/L` | 3 | 1 | PASS |
| `verified_877` | `877` | Albumin Corrected Delta Ratio | `chat-320156c3c8e8858732f4adeb807260f5` | `INFORM` | `supported` | `C` | `5.4956` | 2 | 0 | PASS |
| `verified_525` | `525` | Anion Gap | `chat-1053ed25a51d79b45001f770f1aa9b0c` | `INFORM` | `supported` | `C` | `39.2 mEq/L` | 2 | 0 | PASS |
| `verified_96` | `96` | Body Mass Index (BMI) | `chat-14d72b1b738a86c554da460eb153746c` | `INFORM` | `rounding_review` | `C` | `19.6677 kg/m2` | 2 | 0 | PASS |
| `verified_746` | `746` | Body Surface Area Calculator | `chat-29949bc942d3dbca5ffb4425150bd581` | `INFORM` | `rounding_review` | `C` | `1.5438 m^2` | 2 | 0 | PASS |
| `verified_54` | `54` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-7353677d3d02d54b305afddf1cbdc0fa` | `INFORM` | `supported` | `E` | `0` | 3 | 1 | PASS |
| `verified_37` | `37` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-26aa0a98db9ae712cf199a8593918b09` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_545` | `545` | CURB-65 Score for Pneumonia Severity | `chat-5aaedf5d1980e051fc1521d21bb50584` | `INFORM` | `supported` | `E` | `2` | 2 | 0 | PASS |
| `verified_111` | `111` | Calcium Correction for Hypoalbuminemia | `chat-5e599081a717f2e9cfb9fede39984a18` | `INFORM` | `supported` | `C` | `9.8 mg/dL` | 2 | 0 | PASS |
| `verified_979` | `979` | Caprini Score for Venous Thromboembolism (2005) | `chat-3868711dd4e180ef6196213ff070e8d6` | `INFORM` | `supported` | `E` | `10` | 3 | 1 | PASS |
| `verified_303` | `303` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-cd584a5ba81b3424adf83fc04238b4a4` | `INFORM` | `supported` | `E` | `4` | 2 | 0 | PASS |
| `verified_477` | `477` | Charlson Comorbidity Index (CCI) | `chat-d6b5610d421b2e12995837798ebe1d7d` | `ESCALATE` | `review_required` | `—` | `—` | 3 | 2 | ESCALATE |
| `verified_211` | `211` | Child-Pugh Score for Cirrhosis Mortality | `chat-a552d17071989db592cc4a8a38d34f4f` | `INFORM` | `supported` | `E` | `5` | 3 | 1 | PASS |
| `verified_15` | `15` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-78a669b87e959c40b35a178ebd058e8a` | `INFORM` | `rounding_review` | `E` | `31.8445 mL/min` | 3 | 1 | PASS |
| `verified_800` | `800` | Delta Gap | `chat-9598d81ff8231dc822a21a301855f87e` | `INFORM` | `supported` | `C` | `4 mEq/L` | 2 | 0 | PASS |
| `verified_815` | `815` | Delta Ratio | `chat-7e09a38f16a29efd4acb259a49a92693` | `INFORM` | `rounding_review` | `C` | `-0.1579` | 2 | 0 | PASS |
| `verified_1077` | `1077` | Estimated Date of Conception | `chat-48834f053963b3c9ba8991a625ed9a43` | `INFORM` | `supported` | `E` | `2013-09-19` | 3 | 1 | PASS |
| `verified_990` | `990` | Estimated Due Date | `chat-8394e86fdf0c4eee4eb2a60133bdb396` | `INFORM` | `supported` | `C` | `2007-12-01` | 2 | 0 | PASS |

## 1k. Bloque 10 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`17/20` (`85.0%`)**, **`17/20` (`85.0%`)** en veredictos `INFORM`, `0` escalaciones, `3` fallos atribuibles al planificador (`verified_484` Grado `E`, `verified_263` Grado `E`, `verified_343` Grado `C` sin tope de creatinina `4.0 mg/dL`), `50` rondas totales (`10` reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_484` | `484` | FeverPAIN Score for Strep Pharyngitis | `chat-d87d8137e0af3d56bbc0de224a6f8ab7` | `INFORM` | `supported` | `E` | `3 points` | 3 | 1 | FAIL |
| `verified_288` | `288` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `chat-008c0a86de89280a19a90a4b3d9acfba` | `INFORM` | `rounding_review` | `E` | `3.8859` | 3 | 1 | PASS |
| `verified_566` | `566` | Fractional Excretion of Sodium (FENa) | `chat-e6ab928c677c22a6dee602bd658d46d7` | `INFORM` | `rounding_review` | `C` | `0.2705 percent` | 3 | 1 | PASS |
| `verified_615` | `615` | Framingham Risk Score for Hard Coronary Heart Disease | `chat-6d6a3394007a4d033166ae792e8c2f20` | `INFORM` | `rounding_review` | `E` | `10.9748 percent` | 3 | 1 | PASS |
| `verified_519` | `519` | Free Water Deficit | `chat-f7cceb4db965f60349f07386e3316463` | `INFORM` | `rounding_review` | `E` | `-1.3018 kg` | 3 | 1 | PASS |
| `verified_908` | `908` | Glasgow Coma Score (GCS) | `chat-466748b01fe8422c24512e7fae907f1b` | `INFORM` | `supported` | `E` | `6 points` | 2 | 0 | PASS |
| `verified_417` | `417` | Glasgow-Blatchford Bleeding Score (GBS) | `chat-fd950b79bd445c382c87ca961841f2bc` | `INFORM` | `supported` | `E` | `4 points` | 2 | 0 | PASS |
| `verified_368` | `368` | HAS-BLED Score for Major Bleeding Risk | `chat-d2469b279c8013b7e5992370e54ba6c8` | `INFORM` | `supported` | `E` | `2 points` | 3 | 1 | PASS |
| `verified_263` | `263` | HEART Score for Major Cardiac Events | `chat-b92da06a2df69b3972898138d299f733` | `INFORM` | `supported` | `E` | `4 points` | 2 | 0 | FAIL |
| `verified_459` | `459` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `chat-260fcb84de1e800636057919da33d183` | `INFORM` | `rounding_review` | `E` | `5.0815` | 2 | 0 | PASS |
| `verified_179` | `179` | Ideal Body Weight | `chat-2c59f43b97ab9e4bbfcff15d4f7f78b0` | `INFORM` | `rounding_review` | `E` | `56.9094 kg` | 2 | 0 | PASS |
| `verified_585` | `585` | LDL Calculated | `chat-a2e04abc6469b73e9d0f67017b3b2921` | `INFORM` | `supported` | `C` | `214.38 mg/dL` | 3 | 1 | PASS |
| `verified_154` | `154` | MDRD GFR Equation | `chat-3b74fa19b9fd1f339033db9b0c81548b` | `INFORM` | `rounding_review` | `E` | `11.4645 mL/min/1.73m2` | 2 | 0 | PASS |
| `verified_343` | `343` | MELD Na (UNOS/OPTN) | `chat-f2355b60ab866c12ec56ce080fc6c3f0` | `INFORM` | `supported` | `C` | `28 points` | 3 | 1 | FAIL |
| `verified_338` | `338` | Maintenance Fluids Calculations | `chat-390f6b36d79a2e72cf3fd498c20f94c6` | `INFORM` | `supported` | `C` | `96 mL/hr` | 2 | 0 | PASS |
| `verified_80` | `80` | Mean Arterial Pressure (MAP) | `chat-f60cd07e9b2a1809312a9765eb109064` | `INFORM` | `supported` | `E` | `83 mmHg` | 3 | 1 | PASS |
| `verified_1049` | `1049` | Morphine Milligram Equivalents (MME) Calculator | `chat-e0d39a85a5e79f8167708e9a1e493a50` | `INFORM` | `supported` | `E` | `213 MME/day` | 2 | 0 | PASS |
| `verified_629` | `629` | PERC Rule for Pulmonary Embolism | `chat-130771cadf413f6f34a5611e67947401` | `INFORM` | `supported` | `E` | `1 points` | 3 | 1 | PASS |
| `verified_883` | `883` | PSI Score: Pneumonia Severity Index for CAP | `chat-a3b43a449604fb748c8460ee034c8c76` | `INFORM` | `supported` | `E` | `128 points` | 2 | 0 | PASS |
| `verified_191` | `191` | QTc Bazett Calculator | `chat-865ca869230b43cd80ea5361bf88665c` | `INFORM` | `rounding_review` | `E` | `578.2472 ms` | 2 | 0 | PASS |

## 1l. Bloque 11 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`20/20` (`100.0%`)**, **`20/20` (`100.0%`)** en veredictos `INFORM`, `0` escalaciones, `0` fallos, `46` rondas totales (`6` reparaciones, `15/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_692` | `692` | QTc Framingham Calculator | `chat-f41d0df9402f1d1847a496edbcbb6544` | `INFORM` | `rounding_review` | `E` | `338.5556 ms` | 2 | 0 | PASS |
| `verified_666` | `666` | QTc Fridericia Calculator | `chat-2ebcf9f09d8e9338dcd6864a2d6755f5` | `INFORM` | `rounding_review` | `E` | `577.8346 ms` | 2 | 0 | PASS |
| `verified_709` | `709` | QTc Hodges Calculator | `chat-769105b29f29d3804e96b26e1362fa76` | `INFORM` | `supported` | `E` | `619.75 ms` | 2 | 0 | PASS |
| `verified_730` | `730` | QTc Rautaharju Calculator | `chat-253759616ac1da8b728e0cd2fb2db2a6` | `INFORM` | `rounding_review` | `E` | `403.4333 ms` | 2 | 0 | PASS |
| `verified_246` | `246` | Revised Cardiac Risk Index for Pre-Operative Risk | `chat-e9ab7e9887e4224032f192be9b2aaea2` | `INFORM` | `supported` | `E` | `3 points` | 4 | 2 | PASS |
| `verified_657` | `657` | SIRS Criteria | `chat-ee8c3c8e0b42ab3310cba12312053718` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | PASS |
| `verified_943` | `943` | Sequential Organ Failure Assessment (SOFA) Score | `chat-463067915a898f6fbe4e3d0d978fed87` | `INFORM` | `supported` | `E` | `7 points` | 3 | 1 | PASS |
| `verified_432` | `432` | Serum Osmolality | `chat-12ce11534be0983100d0e1fbbefc0440` | `INFORM` | `rounding_review` | `E` | `367.3571 mOsm/kg` | 2 | 0 | PASS |
| `verified_392` | `392` | Sodium Correction for Hyperglycemia | `chat-1b005990b292f385a92da87afb0cfcdb` | `INFORM` | `supported` | `C` | `132.2 mEq/L` | 2 | 0 | PASS |
| `verified_1011` | `1011` | Steroid Conversion Calculator | `chat-2e49332d33ec1d4c7540b82db6c9f807` | `INFORM` | `supported` | `C` | `59.7962 mg` | 2 | 0 | PASS |
| `verified_1033` | `1033` | Target weight | `chat-a4485e2bd2dd100095febbc38ee8a737` | `INFORM` | `supported` | `E` | `43.1309 kg` | 2 | 0 | PASS |
| `verified_231` | `231` | Wells' Criteria for DVT | `chat-f5709721c4b26731bc9ee13cd81152c3` | `INFORM` | `supported` | `E` | `-2 points` | 2 | 0 | PASS |
| `verified_132` | `132` | Wells' Criteria for Pulmonary Embolism | `chat-331adc18a2e639eac4b2d19430105237` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_933` | `933` | APACHE II Score | `chat-e2e7a4b19786ef0f5c2c21a3838d8ca2` | `INFORM` | `supported` | `E` | `25 points` | 3 | 1 | PASS |
| `verified_763` | `763` | Adjusted Body Weight | `chat-5aad3f2d2b995d44662ab0c13691986a` | `INFORM` | `rounding_review` | `E` | `61.3192 kg` | 2 | 0 | PASS |
| `verified_832` | `832` | Albumin Corrected Anion Gap | `chat-6a5517ac3e348369469c5ed57b8f688f` | `INFORM` | `supported` | `C` | `31 mEq/L` | 3 | 1 | PASS |
| `verified_860` | `860` | Albumin Corrected Delta Gap | `chat-844d1952fc9320e19923080984abd685` | `INFORM` | `supported` | `C` | `7.5 mEq/L` | 3 | 1 | PASS |
| `verified_866` | `866` | Albumin Corrected Delta Ratio | `chat-f938566ece5fc912d8cfb731abb893dc` | `INFORM` | `supported` | `C` | `3.25` | 2 | 0 | PASS |
| `verified_531` | `531` | Anion Gap | `chat-696ee5a6e465f9025a17f602677e02d5` | `INFORM` | `supported` | `C` | `13 mEq/L` | 2 | 0 | PASS |
| `verified_98` | `98` | Body Mass Index (BMI) | `chat-643e890d2bba9861f5e03bc5b50f20b1` | `INFORM` | `rounding_review` | `C` | `13.1828 kg/m2` | 2 | 0 | PASS |

## 1m. Bloque 12 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`18/20` (`90.0%`)**, **`18/18` (`100.0%`)** en veredictos `INFORM`, `2` escalaciones (`verified_118` epistémica en 0 reparaciones, `verified_564` formal por defecto de unidad en fórmula), `0` fallos, `50` rondas totales (`11` reparaciones, `13/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_757` | `757` | Body Surface Area Calculator | `chat-7f2b066187e507f24ff3774725f4f58f` | `INFORM` | `rounding_review` | `C` | `0.4155 m^2` | 2 | 0 | PASS |
| `verified_55` | `55` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-738e29e0d09a932d597395c077f30186` | `INFORM` | `supported` | `E` | `0 points` | 3 | 1 | PASS |
| `verified_31` | `31` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-429e091b43a2922eab11f4f757e05be1` | `INFORM` | `rounding_review` | `C` | `28.1323 mL/min/1.73m2` | 2 | 0 | PASS |
| `verified_554` | `554` | CURB-65 Score for Pneumonia Severity | `chat-a6aab3a821d376f29fab0416f53c8b8f` | `INFORM` | `supported` | `E` | `3 points` | 4 | 2 | PASS |
| `verified_118` | `118` | Calcium Correction for Hypoalbuminemia | `chat-d571b67e4e9fbd1ee41318ce810a033e` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_970` | `970` | Caprini Score for Venous Thromboembolism (2005) | `chat-89ef969dfd0ac526c25664917ae5ce55` | `INFORM` | `supported` | `E` | `14 points` | 2 | 0 | PASS |
| `verified_312` | `312` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-5a5afc848d38c4eb8145518339ab8138` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_463` | `463` | Charlson Comorbidity Index (CCI) | `chat-eb01f6bf777ab924b17ecd161f22f477` | `INFORM` | `supported` | `E` | `9 points` | 2 | 0 | PASS |
| `verified_216` | `216` | Child-Pugh Score for Cirrhosis Mortality | `chat-6603e1f1adf01e11b30ae7ad8c920f51` | `INFORM` | `supported` | `E` | `6 points` | 4 | 2 | PASS |
| `verified_16` | `16` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-9699b166bf6f3cf08d716f13a99ed408` | `INFORM` | `rounding_review` | `E` | `52.6684 mL/min` | 4 | 2 | PASS |
| `verified_784` | `784` | Delta Gap | `chat-5fc525cc79b0f8f5f568d0375e4888bd` | `INFORM` | `supported` | `C` | `0 mEq/L` | 2 | 0 | PASS |
| `verified_818` | `818` | Delta Ratio | `chat-9fbe9ed50ddbc75c29675f5dee2bed75` | `INFORM` | `rounding_review` | `C` | `1.5263` | 3 | 1 | PASS |
| `verified_1076` | `1076` | Estimated Date of Conception | `chat-3478a420bfe6603a283a13f511fb02c7` | `INFORM` | `supported` | `A` | `2007-05-27` | 2 | 0 | PASS |
| `verified_983` | `983` | Estimated Due Date | `chat-bdc04760cb51ee83eda51a0d950537fe` | `INFORM` | `supported` | `C` | `2002-11-17` | 2 | 0 | PASS |
| `verified_490` | `490` | FeverPAIN Score for Strep Pharyngitis | `chat-17b924b47121548cb4a45345d474f026` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | PASS |
| `verified_300` | `300` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `chat-f9637a7046e847d084643f0170f02831` | `INFORM` | `rounding_review` | `C` | `3.9957` | 2 | 0 | PASS |
| `verified_564` | `564` | Fractional Excretion of Sodium (FENa) | `chat-525f358156c906e93b9bda4a9345da1d` | `ESCALATE` | `review_required` | `—` | `—` | 3 | 2 | ESCALATE |
| `verified_606` | `606` | Framingham Risk Score for Hard Coronary Heart Disease | `chat-2e3d82f185d7c85db3efbb709486f0c3` | `INFORM` | `rounding_review` | `E` | `24.9037 percent` | 2 | 0 | PASS |
| `verified_513` | `513` | Free Water Deficit | `chat-0ca5e6ef6ef2019cada12aa59b404ea2` | `INFORM` | `rounding_review` | `E` | `0.7971 kg` | 3 | 1 | PASS |
| `verified_920` | `920` | Glasgow Coma Score (GCS) | `chat-d12ec58f014c2e3b8d263fb5eab0b184` | `INFORM` | `supported` | `E` | `11 points` | 2 | 0 | PASS |

## 1n. Bloque 13 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`18/20` (`90.0%`)**, **`18/20` (`90.0%`)** en veredictos `INFORM`, `0` escalaciones, `2` fallos atribuibles al planificador (`verified_364` HAS-BLED Grado `E`, `verified_348` MELD Na Grado `C`), `49` rondas totales (`8` reparaciones, `13/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_411` | `411` | Glasgow-Blatchford Bleeding Score (GBS) | `chat-a68e33951cb8f5b176d438aed5402c99` | `INFORM` | `supported` | `E` | `14 points` | 3 | 1 | PASS |
| `verified_364` | `364` | HAS-BLED Score for Major Bleeding Risk | `chat-2f77cd63e12f44281d28e83198fb1189` | `INFORM` | `supported` | `E` | `1 points` | 2 | 0 | FAIL |
| `verified_278` | `278` | HEART Score for Major Cardiac Events | `chat-08df77cea8bf3c374e4aefa25d13d295` | `INFORM` | `unconfirmed_discrepancy` | `E` | `8 points` | 5 | 2 | PASS |
| `verified_457` | `457` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `chat-44d29328da48f356fdb728b02ef7ac3c` | `INFORM` | `rounding_review` | `C` | `5.442` | 2 | 0 | PASS |
| `verified_175` | `175` | Ideal Body Weight | `chat-470fe359051cf670cfdf5cb3a4e76a50` | `INFORM` | `rounding_review` | `E` | `55.9764 kg` | 3 | 1 | PASS |
| `verified_600` | `600` | LDL Calculated | `chat-cea5f61e086af2514e7bc5bc70505d03` | `INFORM` | `supported` | `C` | `83 mg/dL` | 2 | 0 | PASS |
| `verified_157` | `157` | MDRD GFR Equation | `chat-dd03fd83eb1b5ac0c8b5b120b54a2d76` | `INFORM` | `rounding_review` | `E` | `5.3109 mL/min/1.73m2` | 3 | 1 | PASS |
| `verified_348` | `348` | MELD Na (UNOS/OPTN) | `chat-544b57a9efc5e1beca308c1b56c511f5` | `INFORM` | `supported` | `C` | `30 points` | 2 | 0 | FAIL |
| `verified_331` | `331` | Maintenance Fluids Calculations | `chat-a1e90a7d41d062ecf7979a7ff3bd2347` | `INFORM` | `supported` | `C` | `86 mL/hr` | 3 | 1 | PASS |
| `verified_72` | `72` | Mean Arterial Pressure (MAP) | `chat-e36790cfdd45dadd79159b19bcae6cbe` | `INFORM` | `rounding_review` | `E` | `88.3333 mmHg` | 3 | 1 | PASS |
| `verified_1047` | `1047` | Morphine Milligram Equivalents (MME) Calculator | `chat-a3e4d9311f2dcdf89c0aecfba802ba60` | `INFORM` | `supported` | `C` | `473 MME/day` | 2 | 0 | PASS |
| `verified_632` | `632` | PERC Rule for Pulmonary Embolism | `chat-af586bbb483f51985a53c39b779f787e` | `INFORM` | `supported` | `E` | `1 points` | 2 | 0 | PASS |
| `verified_886` | `886` | PSI Score: Pneumonia Severity Index for CAP | `chat-330a93e5152a3a0cd69d480b38bff9d0` | `INFORM` | `supported` | `E` | `117 points` | 3 | 1 | PASS |
| `verified_184` | `184` | QTc Bazett Calculator | `chat-11a80e97389135e1cfcdcf5b986eec88` | `INFORM` | `rounding_review` | `E` | `331.473 ms` | 2 | 0 | PASS |
| `verified_693` | `693` | QTc Framingham Calculator | `chat-8292fb0003151254b7c7b8dbbc734918` | `INFORM` | `supported` | `E` | `332 ms` | 2 | 0 | PASS |
| `verified_668` | `668` | QTc Fridericia Calculator | `chat-8023eccb665b5dc704f16c34832f2faa` | `INFORM` | `rounding_review` | `E` | `285.9766 ms` | 2 | 0 | PASS |
| `verified_706` | `706` | QTc Hodges Calculator | `chat-4129aeca5e3e38d380622d7ed410811d` | `INFORM` | `supported` | `E` | `433.25 ms` | 2 | 0 | PASS |
| `verified_726` | `726` | QTc Rautaharju Calculator | `chat-8f15ad9211db8960c502a5d0130c0a76` | `INFORM` | `rounding_review` | `E` | `354.4444 ms` | 2 | 0 | PASS |
| `verified_259` | `259` | Revised Cardiac Risk Index for Pre-Operative Risk | `chat-0e094afec384be788db32e923ec1a46e` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | PASS |
| `verified_644` | `644` | SIRS Criteria | `chat-fa0f28338957a511acad68d8c9785b6b` | `INFORM` | `supported` | `E` | `1 points` | 2 | 0 | PASS |

## Block 14 · Deltoryx Gate MCP

Platform `8fba18f`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6-luna` via Codex MCP (low reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/Deltoryx Gate MCP/8fba18f-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**10/20** within the official limits, **10/11** among `INFORM` decisions. Gate issued **9** escalations. The sessions used 65 planning rounds including 29 repairs, with 3 cases requiring no repair.

The comparison uses the first goal's certified conclusion. A missing conclusion counts as a non-match. Rounds include reviews. The table uses the verification payload for derivation status and confidence interval, the first goal for comparison and grade, and the decision payload for disposition, escalation category and reasons.

| Case | Calculator | Run ID | derivation_status | formal_comparison | grade | confidence_interval | disposition | escalation_category | reasons | Resolution | Gate value | Rounds | Repairs | Match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `verified_956` | `Sequential Organ Failure Assessment (SOFA) Score` | `chat-370ba99eee804de50e19f3008536191a` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_435` | `Serum Osmolality` | `chat-465a98b8e2abcd0555d66d6dba60687c` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_383` | `Sodium Correction for Hyperglycemia` | `chat-67d30d662016268d6be5cf78ac98c66d` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `137.84 mEq/L` | `3` | `1` | `true` |
| `verified_1010` | `Steroid Conversion Calculator` | `chat-058351288ae783df6583dfba8f1c2c84` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `7.5325 mg` | `3` | `1` | `true` |
| `verified_1025` | `Target weight` | `chat-b87e1b562fb5e4d9d4cf9f38b99efa1b` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `73.4349 kg` | `2` | `0` | `true` |
| `verified_226` | `Wells' Criteria for DVT` | `chat-f26f35c8a05438fadbd4001f5f498590` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_125` | `Wells' Criteria for Pulmonary Embolism` | `chat-1b311dfdb63b423a66af18dabc874c05` | `incomplete` | `undetermined` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"incomplete:undetermined","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `insufficient_evidence` | `["INSUFFICIENT_EVIDENCE_IN_CORPUS"]` | `review_required` | `null` | `6` | `2` | `false` |
| `verified_940` | `APACHE II Score` | `chat-bc891ea55e183a9bebb12b005b53a995` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_773` | `Adjusted Body Weight` | `chat-63ab3377cd271391b59ca8d34695a51b` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `58.14566929133858267716535433070866 kg` | `3` | `1` | `true` |
| `verified_837` | `Albumin Corrected Anion Gap` | `chat-9209f6e1a4e14d8847c904c08757fc60` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `13.25 mEq/L` | `4` | `2` | `true` |
| `verified_844` | `Albumin Corrected Delta Gap` | `chat-3fe1579782a45b81752bfcaa0a208085` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `-5.5 mEq/L` | `4` | `2` | `true` |
| `verified_875` | `Albumin Corrected Delta Ratio` | `chat-d781aebfe75a4466257987557ff998ee` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_537` | `Anion Gap` | `chat-9579fb1b1eac4e68c3831a92a74bd47e` | `not_run` | `null` | `null` | `{"basis":"not_run","claim_coverage_ratio":null,"conditional_on":"model_task_interpretation","goal_intervals":[],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_88` | `Body Mass Index (BMI)` | `chat-afa494cf3c800cddbb41e267390e409c` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `20.09368836291913214990138067061144 kg/m2` | `2` | `0` | `true` |
| `verified_743` | `Body Surface Area Calculator` | `chat-8f8ac6ad7446ef326a92ff8f34803de5` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `1.3051181300301261746 m^2` | `4` | `2` | `true` |
| `verified_51` | `CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk` | `chat-9ae86122acb8e58e02bc5f913de96c33` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `1 points` | `3` | `1` | `true` |
| `verified_32` | `CKD-EPI Equations for Glomerular Filtration Rate` | `chat-667ce69a64ba99e5566c0dcea8612aab` | `not_run` | `null` | `null` | `{"basis":"not_run","claim_coverage_ratio":null,"conditional_on":"model_task_interpretation","goal_intervals":[],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `false` |
| `verified_550` | `CURB-65 Score for Pneumonia Severity` | `chat-b1ed06bc4dd8a1fb53226eab97891691` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `2 points` | `4` | `1` | `true` |
| `verified_109` | `Calcium Correction for Hypoalbuminemia` | `chat-f6847a9fa5ef931f8fb026469c8ea2b4` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `647.7 mg/dL` | `2` | `0` | `false` |
| `verified_969` | `Caprini Score for Venous Thromboembolism (2005)` | `chat-2b319a00e9ee350ad3c716bc2e12d1e8` | `incomplete` | `undetermined` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"incomplete:undetermined","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `insufficient_evidence` | `["INSUFFICIENT_EVIDENCE_IN_CORPUS"]` | `review_required` | `null` | `4` | `2` | `false` |

## 1o. Bloque 15 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`18/20` (`90.0%`)**, **`18/20` (`90.0%`)** en veredictos `INFORM`, `0` escalaciones, `2` fallos de interpretación del planificador degradados a Grado `E` (`verified_483` FeverPAIN, `verified_274` HEART Score), `47` rondas totales (`7` reparaciones, `13/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_308` | `308` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-bc72b9262961cdd1c2fd12ad7e58022a` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | PASS |
| `verified_468` | `468` | Charlson Comorbidity Index (CCI) | `chat-9e2e99051a18f5bc908a6d61a80ba903` | `INFORM` | `supported` | `E` | `8 points` | 3 | 1 | PASS |
| `verified_210` | `210` | Child-Pugh Score for Cirrhosis Mortality | `chat-9e265e816037685ebede3e561e7d7951` | `INFORM` | `supported` | `E` | `9 points` | 2 | 0 | PASS |
| `verified_4` | `4` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-249400fa3b34eac5944a3b23f1cdbe8d` | `INFORM` | `rounding_review` | `E` | `106.1918 mL/min` | 3 | 1 | PASS |
| `verified_796` | `796` | Delta Gap | `chat-57b530fe3f3b0162f029c870f8b91765` | `INFORM` | `supported` | `C` | `22 mEq/L` | 2 | 0 | PASS |
| `verified_820` | `820` | Delta Ratio | `chat-9b1595cb2d9313d4ef436a8d7d352228` | `INFORM` | `supported` | `C` | `-0.5` | 3 | 1 | PASS |
| `verified_1078` | `1078` | Estimated Date of Conception | `chat-4c034499a41d883b740d69b7dc18e7df` | `INFORM` | `supported` | `A` | `2020-05-12` | 2 | 0 | PASS |
| `verified_999` | `999` | Estimated Due Date | `chat-855c6cf1e508601e6947818b76b18532` | `INFORM` | `supported` | `C` | `2002-01-23` | 2 | 0 | PASS |
| `verified_483` | `483` | FeverPAIN Score for Strep Pharyngitis | `chat-9e35015cd71917786f7f89c92d5681bb` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | FAIL |
| `verified_297` | `297` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `chat-2085a0081973c2162a8a38923cb76d28` | `INFORM` | `rounding_review` | `C` | `1.7095` | 2 | 0 | PASS |
| `verified_574` | `574` | Fractional Excretion of Sodium (FENa) | `chat-9aa51c1b711584544776e065bf756563` | `INFORM` | `rounding_review` | `E` | `0.2098 percent` | 2 | 0 | PASS |
| `verified_616` | `616` | Framingham Risk Score for Hard Coronary Heart Disease | `chat-0f2e62fb62c90aca0cd839a8431c964b` | `INFORM` | `rounding_review` | `E` | `16.5264 percent` | 2 | 0 | PASS |
| `verified_510` | `510` | Free Water Deficit | `chat-147dbc96c68fb02ea30b453eb22f6281` | `INFORM` | `supported` | `C` | `-1.5 kg` | 3 | 1 | PASS |
| `verified_909` | `909` | Glasgow Coma Score (GCS) | `chat-e1ef9884e3ddde603e81f7ab17b4924c` | `INFORM` | `supported` | `E` | `15 points` | 2 | 0 | PASS |
| `verified_406` | `406` | Glasgow-Blatchford Bleeding Score (GBS) | `chat-af66f3faf993b6a6ac29056e7a73944b` | `INFORM` | `supported` | `E` | `8 points` | 3 | 1 | PASS |
| `verified_380` | `380` | HAS-BLED Score for Major Bleeding Risk | `chat-32c864d39a06a66172db478c27f33122` | `INFORM` | `supported` | `E` | `4 points` | 3 | 1 | PASS |
| `verified_274` | `274` | HEART Score for Major Cardiac Events | `chat-e0d0a34aad06fae843baf99a69b6a14e` | `INFORM` | `supported` | `E` | `6 points` | 2 | 0 | FAIL |
| `verified_446` | `446` | HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | `chat-988b68cf7c4452049a0d8bf1cc3129f1` | `INFORM` | `rounding_review` | `C` | `3.5556` | 3 | 1 | PASS |
| `verified_171` | `171` | Ideal Body Weight | `chat-08429bf151b0874dcc9cc19d369a0f77` | `INFORM` | `rounding_review` | `C` | `61.4094 kg` | 2 | 0 | PASS |
| `verified_588` | `588` | LDL Calculated | `chat-6dd0eea622cb70c796ba742474ef9d27` | `INFORM` | `supported` | `C` | `119 mg/dL` | 2 | 0 | PASS |

## 1p. Bloque 16 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`20/20` (`100.0%`)**, **`20/20` (`100.0%`)** en veredictos `INFORM`, `0` escalaciones, `0` fallos, `43` rondas totales (`3` reparaciones, `17/20` en 0 reparaciones — récord de eficiencia).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_148` | `148` | MDRD GFR Equation | `chat-6948114f5bfc79700aecbd2e1c1425e6` | `INFORM` | `rounding_review` | `E` | `4.3075 mL/min/1.73m2` | 2 | 0 | PASS |
| `verified_354` | `354` | MELD Na (UNOS/OPTN) | `chat-14d19ed416977d5aaa89224d5cc8535d` | `INFORM` | `supported` | `C` | `21.544 points` | 2 | 0 | PASS |
| `verified_326` | `326` | Maintenance Fluids Calculations | `chat-0a3b26664d732f8d3cc8534231da86fb` | `INFORM` | `supported` | `C` | `44 mL/hr` | 2 | 0 | PASS |
| `verified_65` | `65` | Mean Arterial Pressure (MAP) | `chat-181dc95e8a8ac9d1623e569a5b5d1bba` | `INFORM` | `rounding_review` | `E` | `75.3333 mmHg` | 3 | 1 | PASS |
| `verified_1052` | `1052` | Morphine Milligram Equivalents (MME) Calculator | `chat-f297d82483070fe7af08d4fae246838e` | `INFORM` | `supported` | `C` | `230 MME/day` | 3 | 1 | PASS |
| `verified_636` | `636` | PERC Rule for Pulmonary Embolism | `chat-9e2d7c9e6452b441a214e6dacb3bbbda` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_898` | `898` | PSI Score: Pneumonia Severity Index for CAP | `chat-fd7a2e79795c08c62679dfb82be2ef60` | `INFORM` | `supported` | `E` | `135 points` | 2 | 0 | PASS |
| `verified_197` | `197` | QTc Bazett Calculator | `chat-b8666290d6237058e43795dead1f8089` | `INFORM` | `rounding_review` | `E` | `636.383 ms` | 2 | 0 | PASS |
| `verified_697` | `697` | QTc Framingham Calculator | `chat-89ee5b21791c9a6e042da2df61e425d0` | `INFORM` | `rounding_review` | `E` | `261.5652 ms` | 2 | 0 | PASS |
| `verified_678` | `678` | QTc Fridericia Calculator | `chat-b24e29f5175ace915a967fa02c4f9f67` | `INFORM` | `rounding_review` | `E` | `361.5677 ms` | 2 | 0 | PASS |
| `verified_720` | `720` | QTc Hodges Calculator | `chat-7fc7d3a4357c2b995f4453427abb7e1d` | `INFORM` | `supported` | `E` | `413 ms` | 2 | 0 | PASS |
| `verified_732` | `732` | QTc Rautaharju Calculator | `chat-ade5190972287cc5c4c241c17afec4e2` | `INFORM` | `rounding_review` | `E` | `248.0833 ms` | 2 | 0 | PASS |
| `verified_255` | `255` | Revised Cardiac Risk Index for Pre-Operative Risk | `chat-3c2f2759f897f4217a5c489605fab242` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | PASS |
| `verified_655` | `655` | SIRS Criteria | `chat-678fdeb5bb6418a4f1128b192b90a0ab` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | PASS |
| `verified_944` | `944` | Sequential Organ Failure Assessment (SOFA) Score | `chat-ab57bca4547ee47922add343da43e4cc` | `INFORM` | `supported` | `E` | `12 points` | 3 | 1 | PASS |
| `verified_440` | `440` | Serum Osmolality | `chat-c04992b7e8fbde2f87dbc22c0db74b13` | `INFORM` | `rounding_review` | `C` | `288.2937 mOsm/kg` | 2 | 0 | PASS |
| `verified_391` | `391` | Sodium Correction for Hyperglycemia | `chat-cfbee8bf5a2e767c1dae765f6060d52c` | `INFORM` | `supported` | `C` | `126.84 mEq/L` | 2 | 0 | PASS |
| `verified_1012` | `1012` | Steroid Conversion Calculator | `chat-84e47547503f8b04e1923b4a564722f4` | `INFORM` | `supported` | `C` | `233.612 mg` | 2 | 0 | PASS |
| `verified_1036` | `1036` | Target weight | `chat-2d4447f1e08bc7a246f4bca5b4a9d8b7` | `INFORM` | `rounding_review` | `E` | `68.5999 kg` | 2 | 0 | PASS |
| `verified_224` | `224` | Wells' Criteria for DVT | `chat-ac5a3a8ab84343dacdd53703474f811d` | `INFORM` | `supported` | `E` | `4 points` | 2 | 0 | PASS |

## Block 18 · Deltoryx Gate MCP

Platform `84d855a`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6.2-sol` via Codex MCP (medium reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/Deltoryx Gate MCP/84d855a-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**12/20** matched the benchmark, **12/16** among `INFORM` decisions. Gate issued **4** escalations. The sessions used 53 planning rounds including 14 repairs, with 11 cases requiring no repair.

The comparison uses the first goal's certified conclusion. Numeric matches use inclusive official bounds. Dates require equality after normalization. A missing conclusion has a null match and contributes no hit. Rounds include reviews. The table uses the verification payload for derivation status and confidence interval, the first goal for comparison and grade, and the decision payload for disposition, escalation category and reasons.

| Case | Calculator | Run ID | derivation_status | formal_comparison | grade | confidence_interval | disposition | escalation_category | reasons | Resolution | Gate value | Rounds | Repairs | Match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `verified_1064` | `Estimated Date of Conception` | `chat-562056c9836f39a63a8099c190ce0727` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `2017-01-18` | `3` | `1` | `true` |
| `verified_987` | `Estimated Due Date` | `chat-7f728001b500f2ce68f79a18fdb3cada` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `2021-02-24` | `4` | `2` | `true` |
| `verified_500` | `FeverPAIN Score for Strep Pharyngitis` | `chat-fc203ed971431b48fc3ea8084d8db16f` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `1 points` | `4` | `1` | `false` |
| `verified_284` | `Fibrosis-4 (FIB-4) Index for Liver Fibrosis` | `chat-73c392e69b6f8e6dbbc8145eaa09540d` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `6.215216885769136169174713834801100 points` | `2` | `0` | `true` |
| `verified_576` | `Fractional Excretion of Sodium (FENa)` | `chat-6e54b71d22a935e9f4cdad75e2a7ae57` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `0.2137042062415196743554952510176391 percent` | `2` | `0` | `true` |
| `verified_610` | `Framingham Risk Score for Hard Coronary Heart Disease` | `chat-7767eaa304e8a8e7146c1cf3022d4301` | `not_run` | `null` | `null` | `{"basis":"not_run","claim_coverage_ratio":null,"conditional_on":"model_task_interpretation","goal_intervals":[],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `null` |
| `verified_505` | `Free Water Deficit` | `chat-3e84d779ab4f739c19fe64fbf11cc505` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `-0.7628571428571428571428571428571429 kg` | `2` | `0` | `true` |
| `verified_907` | `Glasgow Coma Score (GCS)` | `chat-6711668dfe3b6ec84de27eb5f78fc316` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `10 points` | `2` | `0` | `true` |
| `verified_415` | `Glasgow-Blatchford Bleeding Score (GBS)` | `chat-89aaf1e160e01ca0b58310c9e96586e4` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `0 points` | `4` | `2` | `true` |
| `verified_379` | `HAS-BLED Score for Major Bleeding Risk` | `chat-3ac31dae1f3119917b37a0fcff06ec8c` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `1 points` | `4` | `1` | `false` |
| `verified_269` | `HEART Score for Major Cardiac Events` | `chat-328c1e2e27660a5b0abf7085297c8673` | `incomplete` | `undetermined` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"incomplete:undetermined","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `insufficient_evidence` | `["INSUFFICIENT_EVIDENCE_IN_CORPUS"]` | `review_required` | `null` | `2` | `0` | `null` |
| `verified_455` | `HOMA-IR (Homeostatic Model Assessment for Insulin Resistance)` | `chat-e57984db79634063ebe42008e32937ad` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `null` |
| `verified_164` | `Ideal Body Weight` | `chat-41c2477351e220cd7eda9e5b05bf255b` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `57.78740157480314960629921259842520 kg` | `2` | `0` | `true` |
| `verified_594` | `LDL Calculated` | `chat-6b4dde12b8b1772bcd75a7594f697c1b` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `62.4 mg/dL` | `2` | `0` | `true` |
| `verified_155` | `MDRD GFR Equation` | `chat-2ff0bd47826a5822cf6e909569ca4f90` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `null` |
| `verified_357` | `MELD Na (UNOS/OPTN)` | `chat-358ff846da2e9805847d72bff05356aa` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `25.94 points` | `2` | `0` | `false` |
| `verified_332` | `Maintenance Fluids Calculations` | `chat-62930527aaf63e60472243fb39bff50a` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `44 mL/hr` | `2` | `0` | `true` |
| `verified_77` | `Mean Arterial Pressure (MAP)` | `chat-0f6f36d0e9e52f9cfe6a945ee09abecb` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `64.33333333333333333333333333333333 mmHg` | `3` | `1` | `true` |
| `verified_1048` | `Morphine Milligram Equivalents (MME) Calculator` | `chat-2430ee3823235bbf6dc4c6c158b6f9cd` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `61 MME/day` | `2` | `0` | `true` |
| `verified_631` | `PERC Rule for Pulmonary Embolism` | `chat-747c6f4cbe8bd2e2326a185c44b5c4b8` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `1 points` | `2` | `0` | `false` |

## 1q. Bloque 17 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`18/20` (`90.0%`)**, **`18/18` (`100.0%`)** en veredictos `INFORM`, `2` escalaciones (`verified_114`, `verified_306`), `0` fallos, `54` rondas totales (`13` reparaciones, `10/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_124` | `124` | Wells' Criteria for Pulmonary Embolism | `chat-153d4a5d65249ee77c0f5315c6c06b21` | `INFORM` | `supported` | `E` | `4.5 points` | 2 | 0 | PASS |
| `verified_939` | `939` | APACHE II Score | `chat-2816aab6a5044413814da2b6529a513a` | `INFORM` | `supported` | `E` | `22 points` | 3 | 1 | PASS |
| `verified_770` | `770` | Adjusted Body Weight | `chat-0d74cb4b06ec4fda6416dcc6f3ebca28` | `INFORM` | `rounding_review` | `E` | `50.9992 kg` | 2 | 0 | PASS |
| `verified_828` | `828` | Albumin Corrected Anion Gap | `chat-01c156021c326bdff16143d584fa6007` | `INFORM` | `supported` | `C` | `4 mEq/L` | 3 | 1 | PASS |
| `verified_857` | `857` | Albumin Corrected Delta Gap | `chat-3ac16c1439ea04e995f7f354e24fc6ed` | `INFORM` | `supported` | `C` | `6 mEq/L` | 3 | 1 | PASS |
| `verified_869` | `869` | Albumin Corrected Delta Ratio | `chat-90040ab81900cc20d3fcf2d062299fc5` | `INFORM` | `supported` | `C` | `1.1875` | 2 | 0 | PASS |
| `verified_534` | `534` | Anion Gap | `chat-59f11e2e2074125523c0e32b9655d6c2` | `INFORM` | `supported` | `E` | `28 mEq/L` | 2 | 0 | PASS |
| `verified_91` | `91` | Body Mass Index (BMI) | `chat-95c95a5fea1ed74802fd292b54f499fb` | `INFORM` | `rounding_review` | `C` | `22.3773 kg/m2` | 2 | 0 | PASS |
| `verified_753` | `753` | Body Surface Area Calculator | `chat-35ef2084c81221ddfbfba7e9bb30f14f` | `INFORM` | `rounding_review` | `C` | `2.4367 m^2` | 2 | 0 | PASS |
| `verified_58` | `58` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-53caef9c1dc58f0c903b80f8bde1bacd` | `INFORM` | `supported` | `E` | `6 points` | 3 | 1 | PASS |
| `verified_35` | `35` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-604a8c3808ec9d51b20fb687a22b55a1` | `INFORM` | `rounding_review` | `E` | `68.0428 mL/min/1.73m2` | 4 | 2 | PASS |
| `verified_555` | `555` | CURB-65 Score for Pneumonia Severity | `chat-ec1b1507a62a63c5d0a5fc7efd9d5112` | `INFORM` | `supported` | `E` | `2 points` | 4 | 2 | PASS |
| `verified_114` | `114` | Calcium Correction for Hypoalbuminemia | `chat-0f61b53b7ec102db21f50f721b3b86bb` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_976` | `976` | Caprini Score for Venous Thromboembolism (2005) | `chat-98eaeae3643d3864ee6a15b06d3c3b2b` | `INFORM` | `supported` | `E` | `8 points` | 3 | 1 | PASS |
| `verified_306` | `306` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-c92e374b944ed6c14a865565536dcde9` | `ESCALATE` | `review_required` | `—` | `—` | 4 | 1 | ESCALATE |
| `verified_472` | `472` | Charlson Comorbidity Index (CCI) | `chat-2821123d6ea275dcef8886310011fb12` | `INFORM` | `supported` | `E` | `4 points` | 3 | 1 | PASS |
| `verified_206` | `206` | Child-Pugh Score for Cirrhosis Mortality | `chat-f34c8675bca1575d3ea2fa74a3756122` | `INFORM` | `supported` | `E` | `11 points` | 2 | 0 | PASS |
| `verified_17` | `17` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-8b8e5b7f4d451114d134437a10312c9e` | `INFORM` | `rounding_review` | `E` | `73.1486 mL/min` | 4 | 2 | PASS |
| `verified_792` | `792` | Delta Gap | `chat-3f23fb14683b4d7541c085a0af06d83d` | `INFORM` | `supported` | `C` | `2.1 mEq/L` | 2 | 0 | PASS |
| `verified_807` | `807` | Delta Ratio | `chat-484969be5d9d87fdb026239faa3ed618` | `INFORM` | `rounding_review` | `C` | `0.1304` | 2 | 0 | PASS |

## Block 19 · Deltoryx Gate MCP

Platform `67d0c36`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6.2-sol` via Codex MCP (high reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/Deltoryx Gate MCP/67d0c36-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**19/20** matched the benchmark, **19/19** among `INFORM` decisions. Gate issued **1** escalations. The sessions used 43 planning rounds including 4 repairs, with 17 cases requiring no repair.

The comparison uses the first goal's certified conclusion. Numeric matches use inclusive official bounds. A missing conclusion has a null match and contributes no hit. Rounds include reviews. The table uses the verification payload for derivation status and confidence interval, the first goal for comparison and grade, and the decision payload for disposition, escalation category and reasons.

| Case | Calculator | Run ID | derivation_status | formal_comparison | grade | confidence_interval | disposition | escalation_category | reasons | Resolution | Gate value | Rounds | Repairs | Match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `verified_888` | `PSI Score: Pneumonia Severity Index for CAP` | `chat-f1cef80f03bf9860031abe112c0d609e` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `84 points` | `3` | `1` | `true` |
| `verified_187` | `QTc Bazett Calculator` | `chat-8ba70bbc9f5faad6e7f536efb42f9c73` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `537.1822781886982540814697126643296 ms` | `2` | `0` | `true` |
| `verified_698` | `QTc Framingham Calculator` | `chat-d28d90e13223d89642680f35d51ef5b7` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `469.5675675675675675675675675675676 ms` | `2` | `0` | `true` |
| `verified_671` | `QTc Fridericia Calculator` | `chat-6aa546e8170f959ada98f967bf32428d` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `566.3027715508984246447205389001377 ms` | `2` | `0` | `true` |
| `verified_712` | `QTc Hodges Calculator` | `chat-413d272f23740b7121bfec5fedab92b1` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `428.5 ms` | `2` | `0` | `true` |
| `verified_728` | `QTc Rautaharju Calculator` | `chat-76cadd494beda7c496aefc93534d6c21` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `673.4 ms` | `2` | `0` | `true` |
| `verified_254` | `Revised Cardiac Risk Index for Pre-Operative Risk` | `chat-6a147c5daf826c475cb9554d899fe869` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `1 points` | `2` | `0` | `true` |
| `verified_651` | `SIRS Criteria` | `chat-d871df389b11b63edab8ed172ea95b19` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `2 points` | `2` | `0` | `true` |
| `verified_960` | `Sequential Organ Failure Assessment (SOFA) Score` | `chat-2f01f24b0be01c4988471d4aff9e06da` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `10 points` | `2` | `0` | `true` |
| `verified_431` | `Serum Osmolality` | `chat-705fe2660afaade6328c0e556e85e764` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `308.0555555555555555555555555555556 mOsm/kg` | `3` | `1` | `true` |
| `verified_396` | `Sodium Correction for Hyperglycemia` | `chat-f020a4cf690ca3f3d9137e18ea0b1780` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `134.8 mEq/L` | `2` | `0` | `true` |
| `verified_1016` | `Steroid Conversion Calculator` | `chat-4e874f02f2e9b3364423634bd7fb6512` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `3.36 mg` | `2` | `0` | `true` |
| `verified_1035` | `Target weight` | `chat-59881fa139cba5cae77f282f39cd5030` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `57.131885736 kg` | `2` | `0` | `true` |
| `verified_228` | `Wells' Criteria for DVT` | `chat-8738e921b9bf29c692165f1a3fcd8b64` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `3 points` | `2` | `0` | `true` |
| `verified_133` | `Wells' Criteria for Pulmonary Embolism` | `chat-72d8d29fa7c9ef2e3865e7adff1efe9c` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `0 points` | `2` | `0` | `true` |
| `verified_927` | `APACHE II Score` | `chat-5bb81411549fbf1669a96580bbce1387` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `12 points` | `2` | `0` | `true` |
| `verified_767` | `Adjusted Body Weight` | `chat-12856354311013849c00c6630a8bd436` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `80.99527559055118110236220472440945 kg` | `2` | `0` | `true` |
| `verified_824` | `Albumin Corrected Anion Gap` | `chat-66280eaa710c81015decb9b918a5d50c` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `24.5 mEq/L` | `2` | `0` | `true` |
| `verified_846` | `Albumin Corrected Delta Gap` | `chat-914098a9e414b333edad3f4b7ea41f55` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `-1.25 mEq/L` | `2` | `0` | `true` |
| `verified_873` | `Albumin Corrected Delta Ratio` | `chat-c3a8410e76bfd41b68de8cb1c60d2a40` | `invalid` | `not_evaluated` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"invalid:not_evaluated","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `planner_defect` | `["PLANNER_OR_FORMAL_DEFECT"]` | `review_required` | `null` | `3` | `2` | `null` |

## Block 21 · Deltoryx Gate MCP

Platform `46b3322`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6.2-sol` via Codex MCP (high reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/Deltoryx Gate MCP/46b3322-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**17/20** matched the benchmark, **17/17** among `INFORM` decisions. Gate issued **3** escalations. The sessions used 49 planning rounds including 7 repairs, with 16 cases requiring no repair.

The comparison uses the first goal's certified conclusion. Numeric matches use inclusive official bounds. A missing conclusion has a null match and contributes no hit. Rounds include reviews. The table uses the verification payload for derivation status and confidence interval, the first goal for comparison and grade, and the decision payload for disposition, escalation category and reasons.

| Case | Calculator | Run ID | derivation_status | formal_comparison | grade | confidence_interval | disposition | escalation_category | reasons | Resolution | Gate value | Rounds | Repairs | Match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `verified_517` | `Free Water Deficit` | `chat-e7906b1a2fb7b621fdb2f7bed13c8d27` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `0.4542857142857142857142857142857143 kg` | `2` | `0` | `true` |
| `verified_917` | `Glasgow Coma Score (GCS)` | `chat-ff9bc2021215ca81adf926a0b1ea79f4` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `7 points` | `2` | `0` | `true` |
| `verified_404` | `Glasgow-Blatchford Bleeding Score (GBS)` | `chat-9a71ad57cc7abe60ef24e76cf9d84150` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `1 points` | `2` | `0` | `true` |
| `verified_376` | `HAS-BLED Score for Major Bleeding Risk` | `chat-b2f5bbf2b1fde758d33388abb1ee796c` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `2 points` | `2` | `0` | `true` |
| `verified_268` | `HEART Score for Major Cardiac Events` | `chat-ab5ea02efa1b29c2329f4b1819010d6e` | `incomplete` | `undetermined` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"incomplete:undetermined","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `insufficient_evidence` | `["INSUFFICIENT_EVIDENCE_IN_CORPUS"]` | `review_required` | `null` | `5` | `2` | `null` |
| `verified_449` | `HOMA-IR (Homeostatic Model Assessment for Insulin Resistance)` | `chat-bf81d025127ec255202434f719cf3afd` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `3.530864197530864197530864197530864 points` | `2` | `0` | `true` |
| `verified_166` | `Ideal Body Weight` | `chat-4772db5fe8c2a1af273155f6501bdd3f` | `valid` | `contradicted` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.25,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `55.09842519685039370078740157480315 kg` | `2` | `0` | `true` |
| `verified_589` | `LDL Calculated` | `chat-230e2b166fa05b1608e0433bd0d05168` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `169.2 mg/dL` | `2` | `0` | `true` |
| `verified_146` | `MDRD GFR Equation` | `chat-9487b281c3b4009805cf194ebbcbd3de` | `incomplete` | `undetermined` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"incomplete:undetermined","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `insufficient_evidence` | `["INSUFFICIENT_EVIDENCE_IN_CORPUS"]` | `review_required` | `null` | `4` | `2` | `null` |
| `verified_355` | `MELD Na (UNOS/OPTN)` | `chat-8d8be19f82c19421a5d06f1a19d22200` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `28.396 points` | `2` | `0` | `true` |
| `verified_329` | `Maintenance Fluids Calculations` | `chat-0f0c5a9497e3231a1a91541ca9927d98` | `valid` | `satisfied` | `C` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"C","kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}],"kind":"formal_evidence_bounds","lower":0.75,"upper":1.0,"width":0.25}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `93 mL/hr` | `2` | `0` | `true` |
| `verified_79` | `Mean Arterial Pressure (MAP)` | `chat-4a39305a652dc3c3cc2e2421e3cc8c59` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `91.66666666666666666666666666666667 mmHg` | `3` | `1` | `true` |
| `verified_1054` | `Morphine Milligram Equivalents (MME) Calculator` | `chat-3c4ee7aa45e753cb1f7cab21217a04ef` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `40 MME/day` | `2` | `0` | `true` |
| `verified_625` | `PERC Rule for Pulmonary Embolism` | `chat-32bc8705f0ce61af928b36b56ef48408` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `1 points` | `2` | `0` | `true` |
| `verified_895` | `PSI Score: Pneumonia Severity Index for CAP` | `chat-e79f86e08f4adc0fb23357c9f0c74892` | `incomplete` | `undetermined` | `null` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"incomplete:undetermined","goal_id":"g1","grade":null,"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}],"kind":"formal_evidence_bounds","lower":0.0,"upper":1.0,"width":1.0}` | `ESCALATE` | `insufficient_evidence` | `["INSUFFICIENT_EVIDENCE_IN_CORPUS"]` | `review_required` | `null` | `5` | `2` | `null` |
| `verified_185` | `QTc Bazett Calculator` | `chat-d9646e731fa336235dc1718341f0875c` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `rounding_review` | `614.1088665700895089135248414196583 ms` | `2` | `0` | `true` |
| `verified_690` | `QTc Framingham Calculator` | `chat-dca6cf40883369844eab1d65325c13ac` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `540 ms` | `2` | `0` | `true` |
| `verified_670` | `QTc Fridericia Calculator` | `chat-4cca5cec9708827de7eb41e9d5e22174` | `valid` | `contradicted` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_contradiction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.0,"upper":0.65,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `unconfirmed_discrepancy` | `500.0370233918025866896966694000252 ms` | `2` | `0` | `true` |
| `verified_708` | `QTc Hodges Calculator` | `chat-2bc92d99a3cbdeed19a7948342cb04c4` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `517.5 ms` | `2` | `0` | `true` |
| `verified_724` | `QTc Rautaharju Calculator` | `chat-8cb67f479c7ecb05083ad2c8eda2eeb2` | `valid` | `satisfied` | `E` | `{"claim_coverage_ratio":1.0,"conditional_on":"model_task_interpretation","goal_intervals":[{"basis":"formal_satisfaction","goal_id":"g1","grade":"E","kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}],"kind":"formal_evidence_bounds","lower":0.35,"upper":1.0,"width":0.65}` | `INFORM` | `null` | `["INFORMATION_ONLY_NO_ACTION_POLICY"]` | `supported` | `290.4 ms` | `2` | `0` | `true` |

## 1r. Bloque 20 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5)

- **Resultado contra límites oficiales:** **`15/20` (`75.0%`)**, **`15/18` (`83.3%`)** en veredictos `INFORM`, `2` escalaciones epistémicas en 0 reparaciones (`verified_104`, `verified_214`), `3` fallos atribuibles al planificador (`verified_972` Caprini Grado `E`, `verified_492` FeverPAIN Grado `E`, `verified_749` BSA Grado `C` al restar `6 kg` de pérdida ponderal), `44` rondas totales (`4` reparaciones, `17/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_530` | `530` | Anion Gap | `chat-1339417e0801c53e71c77d61f8971b04` | `INFORM` | `supported` | `C` | `39 mEq/L` | 2 | 0 | PASS |
| `verified_83` | `83` | Body Mass Index (BMI) | `chat-c30ae1dce40526c80ea8683ce17fd842` | `INFORM` | `rounding_review` | `C` | `28.0277 kg/m2` | 2 | 0 | PASS |
| `verified_749` | `749` | Body Surface Area Calculator | `chat-b8d578e76a59a0e47a81090c86d2beba` | `INFORM` | `rounding_review` | `C` | `1.4476 m^2` | 3 | 1 | FAIL |
| `verified_56` | `56` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-c70efd1e20b85142013bdfed3272e422` | `INFORM` | `supported` | `E` | `0 points` | 2 | 0 | PASS |
| `verified_34` | `34` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-cdb103c34fe2ce4c44f893ea539fb128` | `INFORM` | `rounding_review` | `E` | `22.4433 mL/min/1.73m2` | 2 | 0 | PASS |
| `verified_543` | `543` | CURB-65 Score for Pneumonia Severity | `chat-cd844740b6b192324c57b060a3cb0b80` | `INFORM` | `supported` | `E` | `1 points` | 4 | 2 | PASS |
| `verified_104` | `104` | Calcium Correction for Hypoalbuminemia | `chat-2385ff260311a37f5f181321d17bcb34` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_972` | `972` | Caprini Score for Venous Thromboembolism (2005) | `chat-977af0a04675cafcf5437e4e260904b8` | `INFORM` | `supported` | `E` | `10 points` | 2 | 0 | FAIL |
| `verified_305` | `305` | Centor Score (Modified/McIsaac) for Strep Pharyngitis | `chat-035bdf85665d4d0661a9c7682b531620` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_478` | `478` | Charlson Comorbidity Index (CCI) | `chat-35b5a662f416eee34953c19e98c12d87` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_214` | `214` | Child-Pugh Score for Cirrhosis Mortality | `chat-af3d6e1418db5a3468576de221a55883` | `ESCALATE` | `review_required` | `—` | `—` | 2 | 0 | ESCALATE |
| `verified_14` | `14` | Creatinine Clearance (Cockcroft-Gault Equation) | `chat-9f33c9cf1251af524fc7ff3ba07b1ca1` | `INFORM` | `rounding_review` | `E` | `21.9379 mL/min` | 3 | 1 | PASS |
| `verified_798` | `798` | Delta Gap | `chat-9096744435b0720b2b0f1c8b027946d2` | `INFORM` | `supported` | `C` | `4 mEq/L` | 2 | 0 | PASS |
| `verified_809` | `809` | Delta Ratio | `chat-74df327031d99d6f159657dcb9629733` | `INFORM` | `supported` | `C` | `1.5` | 2 | 0 | PASS |
| `verified_1071` | `1071` | Estimated Date of Conception | `chat-eabc3286e02ed3f1450391e56f0d3d74` | `INFORM` | `supported` | `A` | `2023-09-29` | 2 | 0 | PASS |
| `verified_1000` | `1000` | Estimated Due Date | `chat-fbd741fe3a3ab59431becc0db3bd9226` | `INFORM` | `supported` | `C` | `2009-04-06` | 2 | 0 | PASS |
| `verified_492` | `492` | FeverPAIN Score for Strep Pharyngitis | `chat-3c3478fca84aac434595e9d272037f5d` | `INFORM` | `supported` | `E` | `2 points` | 2 | 0 | FAIL |
| `verified_295` | `295` | Fibrosis-4 (FIB-4) Index for Liver Fibrosis | `chat-fa6d03f0dad00b34b363324049528595` | `INFORM` | `supported` | `C` | `3.2` | 2 | 0 | PASS |
| `verified_571` | `571` | Fractional Excretion of Sodium (FENa) | `chat-22173a2575de956bf82596ce9e4aeb99` | `INFORM` | `rounding_review` | `C` | `0.3804 percent` | 2 | 0 | PASS |
| `verified_619` | `619` | Framingham Risk Score for Hard Coronary Heart Disease | `chat-d92d8481b80e6025a6db89e14ea4ce90` | `INFORM` | `rounding_review` | `E` | `1.8136 percent` | 2 | 0 | PASS |

## 1s. Bloque 22 — Ejecución Deltoryx Gate MCP (Antigravity / `flash`, 20 casos en paralelo ×5, `bf3b1d4`)

- **Resultado contra límites oficiales:** **`17/20` (`85.0%`)**, **`17/20` (`85.0%`)** en veredictos `INFORM`, `0` escalaciones, `3` fallos de interpretación clínica degradados a Grado `E` (`verified_131` Wells PE, `verified_936` APACHE II, `verified_59` CHA2DS2-VASc), `47` rondas totales (`7` reparaciones, `13/20` en 0 reparaciones).

| Caso | Fila | Calculadora | Run ID | Disposición | Resolución | Grado | Resultado Gate | Rondas | Rep. | Ref. |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `verified_244` | `244` | Revised Cardiac Risk Index for Pre-Operative Risk | `chat-e3ec6b7a2b2f30e092b7498ac812b3de` | `INFORM` | `supported` | `E` | `1 points` | 3 | 1 | PASS |
| `verified_650` | `650` | SIRS Criteria | `chat-c81b7d761478438fd782cf8729a1f02e` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | PASS |
| `verified_954` | `954` | Sequential Organ Failure Assessment (SOFA) Score | `chat-c20583bd1576a5fa78856cbaef546838` | `INFORM` | `supported` | `E` | `14 points` | 2 | 0 | PASS |
| `verified_424` | `424` | Serum Osmolality | `chat-1d777958172a8701713eaf7f61a8249d` | `INFORM` | `rounding_review` | `C` | `304.1389 mOsm/kg` | 2 | 0 | PASS |
| `verified_394` | `394` | Sodium Correction for Hyperglycemia | `chat-cad4d884e1ca6f9fd96ca600d55efafc` | `INFORM` | `supported` | `C` | `130.408 mEq/L` | 2 | 0 | PASS |
| `verified_1007` | `1007` | Steroid Conversion Calculator | `chat-510fd40750f60996cadb018b77eee7dc` | `INFORM` | `supported` | `C` | `4.3997 mg` | 2 | 0 | PASS |
| `verified_1040` | `1040` | Target weight | `chat-e7a3dd97258a3b1814b74bae8103ad12` | `INFORM` | `supported` | `E` | `69.533 kg` | 2 | 0 | PASS |
| `verified_236` | `236` | Wells' Criteria for DVT | `chat-bf484725c5b1128d658d0d022d73345b` | `INFORM` | `supported` | `E` | `3 points` | 3 | 1 | PASS |
| `verified_131` | `131` | Wells' Criteria for Pulmonary Embolism | `chat-cd76cd548a4a2e6e08478a77b481a4ae` | `INFORM` | `supported` | `E` | `2.5 points` | 3 | 1 | FAIL |
| `verified_936` | `936` | APACHE II Score | `chat-51dd5f0e08dca893fe9e71a40302acef` | `INFORM` | `supported` | `E` | `16 points` | 3 | 1 | FAIL |
| `verified_766` | `766` | Adjusted Body Weight | `chat-201a807dad3ae6a57437a6eba9c5d6de` | `INFORM` | `rounding_review` | `E` | `65.0157 kg` | 2 | 0 | PASS |
| `verified_829` | `829` | Albumin Corrected Anion Gap | `chat-536fd89205ffffdc8a267e0ec7036a15` | `INFORM` | `supported` | `C` | `15 mEq/L` | 2 | 0 | PASS |
| `verified_858` | `858` | Albumin Corrected Delta Gap | `chat-a7aa4e142223f9831b9654c828dd7a03` | `INFORM` | `supported` | `C` | `-0.75 mEq/L` | 2 | 0 | PASS |
| `verified_863` | `863` | Albumin Corrected Delta Ratio | `chat-456a0e11dfaf6ac02e1a12a1cc0e47ff` | `INFORM` | `rounding_review` | `C` | `1.0833` | 3 | 1 | PASS |
| `verified_536` | `536` | Anion Gap | `chat-df9ba4e0b41ba466dbed66a6f785c475` | `INFORM` | `supported` | `C` | `22.2 mEq/L` | 2 | 0 | PASS |
| `verified_87` | `87` | Body Mass Index (BMI) | `chat-53c7528d6f8e39560fc09576e9913b51` | `INFORM` | `rounding_review` | `C` | `22.112 kg/m2` | 2 | 0 | PASS |
| `verified_760` | `760` | Body Surface Area Calculator | `chat-1f8dcd58697a798781579ba4da603226` | `INFORM` | `rounding_review` | `C` | `1.8181 m^2` | 2 | 0 | PASS |
| `verified_59` | `59` | CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | `chat-8d52c4659ff666cf5a662ff7cac83686` | `INFORM` | `supported` | `E` | `3 points` | 2 | 0 | FAIL |
| `verified_23` | `23` | CKD-EPI Equations for Glomerular Filtration Rate | `chat-464d7aa972c3809d77e96f134211df48` | `INFORM` | `rounding_review` | `E` | `48.441 mL/min/1.73m2` | 3 | 1 | PASS |
| `verified_544` | `544` | CURB-65 Score for Pneumonia Severity | `chat-2362e7c825f825c6f48a32018bbb38a9` | `INFORM` | `supported` | `E` | `5 points` | 3 | 1 | PASS |
