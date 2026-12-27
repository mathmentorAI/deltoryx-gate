# Proyecto MedCalc-Bench-Verified (Deltoryx Gate)

Seguimiento centralizado del benchmark **MedCalc-Bench-Verified** (`1,100` casos / `55` calculadoras clínicas, derivado de [MedCalc-Bench](https://huggingface.co/datasets/ncbi/MedCalc-Bench-v1.2)) evaluado con **Deltoryx Gate 4.0.0** y **Deltoryx Gate MCP**.

> **Privacidad y no filtración:** este directorio registra únicamente identificadores de fila (`row_number`), nombres de calculadora, bloques de trabajo y veredictos de Gate. Las notas clínicas crudas, peticiones, recibos completos y respuestas de referencia permanecen fuera de Git bajo `.build/medcalc_verified/` y `.build/benchmark-lab/`.

## Estado actual del benchmark

| Métrica | Valor |
| :--- | :---: |
| **Benchmark** | `MedCalc-Bench-Verified` |
| **Dataset SHA-256** | `9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d` |
| **Total de casos** | `1,100` (`55` calculadoras clínicas) |
| **Casos únicos resueltos** | `616 / 1,100` (`56.0%`) |
| **Casos pendientes** | `484 / 1,100` (`44.0%`) |
| **Bloques completados / pendientes** | `22` completados (`block_01`–`block_22`) · `25` pendientes (`block_23`–`block_47`) |

### Resumen agregado de los 176 casos históricos, previos a Deltoryx Gate MCP (última ejecución por fila)

| Brazo | Aciertos | Tasa |
| :--- | :---: | :---: |
| **Arm A** (modelo solver sin Gate) | `37 / 176` | `21.0%` |
| **Arm B** (solver + barrera Deltoryx Gate + 1 reparación) | `83 / 176` | `47.2%` |
| **Arm C** (resolución independiente verificada por Deltoryx Gate) | `127 / 176` | `72.2%` |

*(Estas cifras agregan ejecuciones históricas de distintas versiones de prompt desde `planner-40` hasta `planner-51` y el piloto `batch8` de Codex. Para informes controlados por revisión exacta, consulta [docs/medcalc-bench-evaluation.md](../../docs/medcalc-bench-evaluation.md) y el detalle por fila en [resolved_cases.md](resolved_cases.md).)*

### Ejecuciones interactivas con Deltoryx Gate MCP

- **Piloto Batch 7 (4 casos × 2 hosts = 8 ejecuciones):** `batch7_1050`, `batch7_219`, `batch7_294`, `batch7_315` en **Antigravity** y **Codex**.
- **`block_01` (20 casos, 20 calculadoras distintas — Antigravity / `flash`, modo bajo consumo de tokens):**
  - **Precisión frente a límites oficiales:** **`19 / 20` (`95.0%`)**
  - **Completitud de Gate:** `20 / 20` (`INFORM`, `0` escalaciones)
  - **Eficiencia:** `48` rondas de `deltoryx_plan` en total (`2.4` rondas/caso), `8` reparaciones en total (`12 / 20` casos en 0 reparaciones)
  - **Único fallo (`1 / 20`):** `verified_53` (CHA2DS2-VASc Score, grado `E`, criterio clínico interpretado).
- **`block_02` (20 casos, 20 calculadoras distintas — Antigravity / `flash`, modo bajo consumo de tokens):**
  - **Precisión frente a límites oficiales:** **`20 / 20` (`100.0%`)**
  - **Completitud de Gate:** `20 / 20` (`INFORM`, `0` escalaciones; `verified_20` re-ejecutado con protocolo completo tras subir `LIMIT` a `64000`)
  - **Eficiencia:** `47` rondas de `deltoryx_plan` en total (`2.35` rondas/caso), `7` reparaciones en total (`13 / 20` casos en 0 reparaciones).
- **`block_03` (20 casos, 20 calculadoras distintas — Antigravity / `flash`, modo bajo consumo de tokens):**
  - **Precisión frente a límites oficiales:** **`19 / 20` (`95.0%`)** — **`19 / 19` (`100.0%`)** en todos los veredictos `INFORM`
  - **Escalación epistémicamente correcta (`1 / 20`):** `verified_429` (Serum Osmolality) escaló con `INSUFFICIENT_EVIDENCE_IN_CORPUS` porque la nota reporta glucosa en `mmol/L` sin constante de conversión a `mg/dL` en el protocolo
  - **Corrección por Gate:** en `verified_169` (Ideal Body Weight), Gate detectó el error aritmético inicial del modelo (`79.9` vs `79.52 kg`) y derivó el valor exacto
  - **Eficiencia:** `44` rondas de `deltoryx_plan` en total (`2.20` rondas/caso), `4` reparaciones en total (`16 / 20` casos en 0 reparaciones).
- **`block_04` (20 casos, 20 calculadoras distintas incluyendo 8 escalas clínicas complejas — Antigravity / `flash`, modo bajo consumo de tokens):**
  - **Precisión frente a límites oficiales:** **`19 / 20` (`95.0%`)** (`0` escalaciones; acierto en Centor, FeverPAIN, Framingham, GCS, Glasgow-Blatchford, HAS-BLED, HEART, Cockcroft-Gault, CKD-EPI, FENa y fechas obstétricas)
  - **Único fallo (`1 / 20`):** `verified_43` (CHA2DS2-VASc Score, marcado por Gate como grado `E`)
  - **Eficiencia:** `46` rondas de `deltoryx_plan` en total (`2.30` rondas/caso), `6` reparaciones en total (`15 / 20` casos en 0 reparaciones).
- **`block_05` (20 casos, 20 calculadoras distintas incluyendo PSI, SOFA, SIRS, RCRI, PERC y MELD Na — Antigravity / `flash`, modo bajo consumo de tokens):**
  - **Precisión frente a límites oficiales:** **`19 / 20` (`95.0%`)** — **`19 / 19` (`100.0%`)** en todos los veredictos `INFORM`
  - **Escalación epistémicamente correcta (`1 / 20`):** `verified_590` (LDL Calculated) escaló con `INSUFFICIENT_EVIDENCE_IN_CORPUS` por lípidos en `mmol/L` sin factores molares a `mg/dL` en el protocolo
  - **Validación en vivo de `LIMIT=64000`:** `verified_253` (RCRI), `verified_658` (SIRS) y `verified_958` (SOFA) ejecutados con protocolos completos de 26–27k caracteres -> `3 / 3 PASS`
  - **Eficiencia:** `51` rondas de `deltoryx_plan` en total (`2.55` rondas/caso), `11` reparaciones en total (`13 / 20` casos en 0 reparaciones).
- **`block_06` (20 casos, 20 calculadoras distintas incluyendo APACHE II, Wells DVT/PE, CHA2DS2-VASc, CURB-65, Caprini, Centor y CCI — Antigravity / `flash`, modo bajo consumo de tokens; *bloque con 3 casos usados para mejorar el motor y re-ejecutados tras el parche*):**
  - **Resultado inicial / tras mejoras:** `14 / 20` en la primera ejecución (en `verified_384`, `verified_1015` y `verified_1032` se pasó la pregunta como `claim`, dando `INCOMPARABLE_TARGET_VALUE`); tras corregir la entrada a afirmaciones declarativas, **`17 / 20`** sobre `cab161f` (`3` escalaciones: `verified_778`, `verified_980` y `verified_140`), inspeccionadas para diagnosticar y mejorar el motor/MCP (unidades por defecto, citas completas y prevalidación de `null` + `choose/cases`, respectivamente). Tras re-ejecutar cada caso con su mejora: `18 / 20` (`verified_778`, `653209b`), `19 / 20` (`verified_980`, `9971f6f`) y **`20 / 20` (`100.0%`)** (`verified_140`, `88d79bf`) — por ello `block_06` se separa explícitamente de los bloques inéditos (`block_01`–`block_05`, `block_07`–`block_22`).
  - **Eficiencia:** `58` rondas de `deltoryx_plan` en total (`2.90` rondas/caso), `18` reparaciones en total (`8 / 20` casos en 0 reparaciones).
- **`block_07` (20 casos, 20 calculadoras distintas incluyendo Child-Pugh, Cockcroft-Gault, Framingham, FIB-4, FENa, GBS, HAS-BLED, HEART, MDRD y MELD Na — Antigravity / `flash`, snapshot `4d2bb1d-88d79bf`):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`16 / 20` (`80.0%`)** global — **`16 / 18` (`88.9%`)** en veredictos `INFORM`
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto (0 discrepancias en el recálculo aritmético independiente de los pasos ejecutados en los casos `INFORM`):
    - **Escalaciones (`2 / 20`):** `verified_458` (HOMA-IR, `INSUFFICIENT_EVIDENCE_IN_CORPUS` por insulina en `units/mL` sin conversión a `uIU/mL` en protocolo) y `verified_914` (GCS, `PLANNER_OR_FORMAL_DEFECT`: `eye_points: expected a cited constant with matching unit`, Gate retuvo la salida)
    - **Errores atribuibles al modelo planificador (`2 / 20`):** `verified_371` (HAS-BLED: `flash` no infirió predisposición a sangrado implícita; Gate degradó explícitamente a **grado `E`**) y `verified_347` (MELD Na: `flash` omitió la rama de diálisis `Cr = 4.0 mg/dL` al construir la fórmula; Gate verificó exactamente la fórmula recibida en **grado `C`** bajo su garantía explícita de no certificar completitud semántica frente al texto original)
  - **Eficiencia (con las 3 mejoras activas):** `49` rondas de `deltoryx_plan` (`2.45` rondas/caso), **`11` reparaciones** (`12 / 20` casos en 0 reparaciones) y todas las unidades físicas preservadas de extremo a extremo.
- **`block_08` (20 casos, 20 calculadoras distintas incluyendo PSI, SOFA, SIRS, RCRI, PERC, Wells DVT/PE, APACHE II y 5 fórmulas QTc — Antigravity / `flash`, snapshot `4d2bb1d-88d79bf`):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`17 / 20` (`85.0%`)** global — **`17 / 17` (`100.0%`)** en veredictos `INFORM` (`0` fallos)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Escalaciones epistémicas (`2 / 20`, 0 reparaciones):** `verified_433` (Serum Osmolality: BUN y glucosa en `mmol/L` sin factores molares en protocolo) y `verified_395` (Sodium Correction: glucosa en `mmol/L` sin factor molar en protocolo)
    - **Escalación formal (`1 / 20`):** `verified_734` (QTc Rautaharju, `MALFORMED_PROPOSAL`: el planificador omitió `concept`; Gate retuvo la salida)
  - **Eficiencia:** `47` rondas de `deltoryx_plan` (`2.35` rondas/caso), **`8` reparaciones** (`14 / 20` casos en 0 reparaciones).
- **`block_09` (20 casos, 20 calculadoras distintas incluyendo CHA2DS2-VASc, CURB-65, Caprini, Centor, Child-Pugh, Cockcroft-Gault y fechas obstétricas — Antigravity / `flash`, snapshot `4d2bb1d-88d79bf`):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`18 / 20` (`90.0%`)** global — **`18 / 18` (`100.0%`)** en veredictos `INFORM` (`0` fallos)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Escalación epistémica (`1 / 20`, 0 reparaciones):** `verified_37` (CKD-EPI: creatinina en `umol/L` sin factor de conversión a `mg/dL` en protocolo)
    - **Escalación formal (`1 / 20`):** `verified_477` (CCI, `REJECTED_SOURCE_PREMISES` / `EVENT_VALUE_CLAUSE_MISMATCH`: Gate detectó desajuste premisa-cláusula y retuvo la salida)
  - **Eficiencia:** `49` rondas de `deltoryx_plan` (`2.45` rondas/caso), **`10` reparaciones** (`11 / 20` casos en 0 reparaciones).
- **`block_10` (20 casos, 20 calculadoras distintas incluyendo FeverPAIN, FIB-4, FENa, Framingham, GCS, GBS, HAS-BLED, HEART, HOMA-IR, MDRD, MELD Na, MME, PERC, PSI y QTc Bazett — Antigravity / `flash`, snapshot multisesión `a11eacc-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`17 / 20` (`85.0%`)** global — **`17 / 20` (`85.0%`)** en veredictos `INFORM` (`0` escalaciones)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto (0 discrepancias en el recálculo aritmético independiente de los pasos ejecutados en los casos `INFORM`):
    - **Errores atribuibles al modelo planificador (`3 / 20`):** `verified_484` (FeverPAIN: `flash` interpretó `symptom_onset_within_3_days = False` en vez de `True`; Gate degradó a **grado `E`**), `verified_263` (HEART Score: `flash` interpretó `history_suspicion = Moderately suspicious` en vez de `Highly suspicious`; Gate degradó a **grado `E`**) y `verified_343` (MELD Na: `flash` omitió el tope superior de creatinina `4.0 mg/dL` en `Cr = 4.9 mg/dL` al escribir la fórmula; Gate verificó exactamente la fórmula recibida en **grado `C`**)
  - **Eficiencia:** `50` rondas de `deltoryx_plan` (`2.50` rondas/caso), **`10` reparaciones** (`10 / 20` casos en 0 reparaciones); completado en ~6.5 min con concurrencia 5× sin conflictos de sesión.
- **`block_11` (20 casos, 20 calculadoras distintas incluyendo 4 fórmulas QTc, RCRI, SIRS, SOFA, Wells DVT/PE, APACHE II, Serum Osmolality, Sodium Correction y Steroid Conversion — Antigravity / `flash`, snapshot multisesión `a11eacc-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`20 / 20` (`100.0%`)** (`0` fallos, `0` escalaciones)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto
  - **Eficiencia:** `46` rondas de `deltoryx_plan` (`2.30` rondas/caso), **`6` reparaciones** (`15 / 20` casos en 0 reparaciones).
- **`block_12` (20 casos, 20 calculadoras distintas incluyendo BSA, CHA2DS2-VASc, CKD-EPI, CURB-65, Caprini, Centor, CCI, Child-Pugh, Cockcroft-Gault, fechas obstétricas, FeverPAIN, FIB-4, FENa, Framingham y GCS — Antigravity / `flash`, snapshot multisesión `a11eacc-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`18 / 20` (`90.0%`)** global — **`18 / 18` (`100.0%`)** en veredictos `INFORM` (`0` fallos)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Escalación epistémica (`1 / 20`, 0 reparaciones):** `verified_118` (Calcium Correction: calcio en `mmol/L` sin factor de conversión a `mg/dL` ni albúmina normal en el protocolo)
    - **Escalación formal (`1 / 20`):** `verified_564` (FENa, `PROPOSED_EXPRESSION_UNIT_MISMATCH`: Gate detectó desajuste de unidades en la fórmula propuesta y retuvo la salida)
  - **Eficiencia:** `50` rondas de `deltoryx_plan` (`2.50` rondas/caso), **`11` reparaciones** (`13 / 20` casos en 0 reparaciones); incluye `verified_1076` certificado en **Grado `A`**.
- **`block_13` (20 casos, 20 calculadoras distintas incluyendo GBS, HAS-BLED, HEART, HOMA-IR, MDRD, MELD Na, MME, PERC, PSI, las 5 fórmulas QTc, RCRI y SIRS — Antigravity / `flash`, snapshot multisesión `a11eacc-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`18 / 20` (`90.0%`)** global y en `INFORM` (`0` escalaciones; en `verified_278` HEART Score, Gate detectó la discrepancia del modelo y derivó el valor oficial exacto `8`)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Errores atribuibles al modelo planificador (`2 / 20`):** `verified_364` (HAS-BLED: `flash` interpretó `uncontrolled_hypertension = False` en vez de `True`; Gate degradó a **grado `E`**) y `verified_348` (MELD Na: `flash` omitió la cláusula de hemodiálisis CVVHD ≥24h `Cr = 4.0 mg/dL` al escribir la fórmula; Gate verificó exactamente la fórmula recibida en **grado `C`**)
  - **Eficiencia:** `49` rondas de `deltoryx_plan` (`2.45` rondas/caso), **`8` reparaciones** (`13 / 20` casos en 0 reparaciones).
- **`block_15` (20 casos, 20 calculadoras distintas incluyendo Centor, CCI, Child-Pugh, Cockcroft-Gault, fechas obstétricas, FeverPAIN, FIB-4, FENa, Framingham, GCS, GBS, HAS-BLED, HEART, HOMA-IR y LDL — Antigravity / `flash`, snapshot multisesión `8fba18f-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`18 / 20` (`90.0%`)** global y en `INFORM` (`0` escalaciones; incluye `verified_1078` certificado en **Grado `A`**)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Errores atribuibles al modelo planificador (`2 / 20`, ambos degradados a Grado `E` por Gate):** `verified_483` (FeverPAIN: `flash` interpretó `severe_tonsil_inflammation = False` en vez de `True` → `3` vs `4`) y `verified_274` (HEART Score: `flash` interpretó el ECG como `Non-specific repolarization disturbance` en vez de `Normal` → `6` vs `5`)
  - **Eficiencia:** `47` rondas de `deltoryx_plan` (`2.35` rondas/caso), **`7` reparaciones** (`13 / 20` casos en 0 reparaciones).
- **`block_16` (20 casos, 20 calculadoras distintas incluyendo MDRD, MELD Na, Maintenance Fluids, MME, PERC, PSI, las 5 fórmulas QTc, RCRI, SIRS, SOFA, Serum Osmolality, Sodium Correction, Steroid Conversion y Wells DVT — Antigravity / `flash`, snapshot multisesión `8fba18f-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`20 / 20` (`100.0%`)** (`0` fallos, `0` escalaciones)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto
  - **Eficiencia (récord):** **`43` rondas** de `deltoryx_plan` (`2.15` rondas/caso), solo **`3` reparaciones** (**`17 / 20`** casos en 0 reparaciones).
- **`block_17` (20 casos, 20 calculadoras distintas incluyendo Wells PE, APACHE II, Adjusted Body Weight, Albumin Corrected AG/DG/DR, BMI, BSA, CHA2DS2-VASc, CKD-EPI, CURB-65, Calcium Correction, Caprini, Centor, CCI, Child-Pugh y Cockcroft-Gault — Antigravity / `flash`, snapshot multisesión `8fba18f-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`18 / 20` (`90.0%`)** global — **`18 / 18` (`100.0%`)** en veredictos `INFORM` (`0` fallos)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Escalaciones epistémicas (`2 / 20`):** `verified_114` (Calcium Correction, 0 reparaciones: calcio en `mmol/L` sin conversión a `mg/dL` ni albúmina normal en protocolo) y `verified_306` (Centor Score: la nota menciona bultos en el cuello sin especificar adenopatía cervical anterior dolorosa/inflamada)
  - **Eficiencia:** `54` rondas de `deltoryx_plan` (`2.70` rondas/caso), `13` reparaciones (`10 / 20` casos en 0 reparaciones).
- **`block_20` (20 casos, 20 calculadoras distintas incluyendo Anion Gap, BMI, BSA, CHA2DS2-VASc, CKD-EPI, CURB-65, Calcium Correction, Caprini, Centor, CCI, Child-Pugh, Cockcroft-Gault, Delta Gap/Ratio, fechas obstétricas, FeverPAIN, FIB-4, FENa y Framingham — Antigravity / `flash`, snapshot multisesión `8fba18f-88d79bf`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`15 / 20` (`75.0%`)** global — **`15 / 18` (`83.3%`)** en veredictos `INFORM` (incluye `verified_1071` certificado en **Grado `A`**)
  - **Comportamiento de Deltoryx Gate:** **`20 / 20` (`100.0%`)** correcto:
    - **Escalaciones epistémicas (`2 / 20`, 0 reparaciones):** `verified_104` (Calcium Correction: albúmina normal ausente en protocolo) y `verified_214` (Child-Pugh: severidad de ascitis no especificada en la nota)
    - **Errores atribuibles al modelo planificador (`3 / 20`):** `verified_972` (Caprini: `flash` interpretó `confined_to_bed_gt_72h` en vez de `on bed rest`, degradado a **Grado `E`**), `verified_492` (FeverPAIN: `flash` interpretó `absence_of_cough_or_coryza = True` en vez de `False`, degradado a **Grado `E`**) y `verified_749` (BSA: `flash` restó `6 kg` de pérdida ponderal a `52 kg` usando `46 kg` en la fórmula; Gate verificó exactamente `sqrt(46*164/3600) = 1.4476 m^2` en **Grado `C`**)
  - **Eficiencia:** `44` rondas de `deltoryx_plan` (`2.20` rondas/caso), solo **`4` reparaciones** (**`17 / 20`** casos en 0 reparaciones).
- **`block_22` (20 casos, 20 calculadoras distintas incluyendo RCRI, SIRS, SOFA, Serum Osmolality, Sodium Correction, Steroid Conversion, Target Weight, Wells DVT/PE, APACHE II, Adjusted Body Weight, Albumin Corrected AG/DG/DR, Anion Gap, BMI, BSA, CHA2DS2-VASc, CKD-EPI y CURB-65 — Antigravity / `flash`, snapshot `bf3b1d4-e48511e27e35` en `deltoryx-gate`, ejecutado en paralelo 5×):**
  - **Precisión del sistema (`flash + Gate`) frente a límites oficiales:** **`17 / 20` (`85.0%`)** global y en `INFORM` (`0` escalaciones)
  - **Atribución:** los `3` fallos (`verified_131` Wells PE `2.5` vs `5.5`, `verified_936` APACHE II `16` vs `11`, `verified_59` CHA2DS2-VASc `3` vs `4`) corresponden a criterios clínicos interpretados por `flash`, degradados explícitamente a **Grado `E`** por Gate.
  - **Eficiencia:** `47` rondas de `deltoryx_plan` (`2.35` rondas/caso), `7` reparaciones (`13 / 20` casos en 0 reparaciones).
- **Acumulado Deltoryx Gate MCP en Antigravity (`block_01`–`block_13`, `block_15`–`block_17`, `block_20`, `block_22`, 360 casos; `340` inéditos + `block_06`):** **`328 / 360` (`91.1%`)** global (`flash + Gate`), **`328 / 345` (`95.1%`)** en veredictos `INFORM`, `15` escalaciones (`11` epistémicas + `4` defecto de planificador), `869` rondas (`2.41` rondas/caso) y `152` reparaciones (`235 / 360` casos sin reparaciones). *(Sumando `block_14`, `block_18`, `block_19` y `block_21` de Codex abajo: `408` casos `INFORM` auditados con `0` discrepancias en el recálculo aritmético independiente de los pasos ejecutados; esta auditoría comprueba la aritmética, no que la fórmula o los datos elegidos sean correctos).*

#### Atribución de resultados en los 360 casos MCP de Antigravity (`block_01`–`block_13`, `block_15`–`block_17`, `block_20`, `block_22`)

| Categoría | Casos | Porcentaje | Atribución |
| :--- | :---: | :---: | :--- |
| **`INFORM` correcto frente a límites oficiales** | `328 / 360` | `91.1%` | Acierto conjunto (`flash + Gate`) |
| **`ESCALATE` epistémico correcto** (`verified_429`, `verified_590`, `verified_458`, `verified_433`, `verified_395`, `verified_37`, `verified_118`, `verified_114`, `verified_306`, `verified_104`, `verified_214`) | `11 / 360` | `3.1%` | **Acierto de Gate** (evidencia/conversión ausente en el corpus) |
| **`ESCALATE` formal correcto** (`verified_914`, `verified_734`, `verified_477`, `verified_564`) | `4 / 360` | `1.1%` | **Acierto de Gate** (retuvo plan inválido del modelo) |
| **Fallo de interpretación clínica del modelo, marcado Grado `E` por Gate** (`verified_53`, `verified_43`, `verified_371`, `verified_484`, `verified_263`, `verified_364`, `verified_483`, `verified_274`, `verified_972`, `verified_492`, `verified_131`, `verified_936`, `verified_59`) | `13 / 360` | `3.6%` | **Fallo del modelo (`flash`) · Acierto de Gate** (degradado explícitamente a `E`) |
| **Omisión/elección de fórmula del modelo en Grado `C`** (`verified_347`, `verified_343`, `verified_348` MELD Na; `verified_749` BSA) | `4 / 360` | `1.1%` | **Fallo del modelo (`flash`) · Acierto formal de Gate** (aritmética exacta sobre el plan recibido; completitud semántica fuera de garantía del núcleo) |
| **Auditoría aritmética independiente (sin código de Gate)** | **`0 / 345` `INFORM`** | **`0.0%`** | **Comprueba la aritmética de los pasos ejecutados, no que la fórmula o los datos elegidos sean correctos** |

El detalle completo por caso está en [resolved_cases.md](resolved_cases.md) y en [results/results.jsonl](results/results.jsonl).

### Block 14 · Codex × Deltoryx Gate MCP

Platform `8fba18f`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6-luna` via Codex MCP (low reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/OpenDeltoryx MCP/8fba18f-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**10/20** within the official limits, **10/11** among `INFORM` decisions. Gate issued **9** escalations. The sessions used 65 planning rounds including 29 repairs, with 3 cases requiring no repair.

| Outcome | Cases | Attribution |
|---|---|---|
| Formal escalation | 956, 435, 940, 875 | Gate correctly withheld results. The plans lost the pressure unit, retained a concentration in an osmolality sum, compared percent with a bare threshold, or subtracted albumin from a unitless constant, respectively. |
| Formal escalation | 226, 537, 32 | Gate correctly rejected arithmetic on booleans, a constant-only expression disconnected from its sources, and an undefined selector, respectively. |
| Recorded as `insufficient_evidence` | 125, 969 | The planner omitted applicable evidence. The Wells protocol supplies defaults for unmentioned binary criteria. The Caprini protocol includes the point rules the planner marked missing. Gate withheld incomplete plans. Neither receipt establishes that the corpus itself was insufficient. |
| Grade C outside limits | 109 | The planner treated the coefficient as dimensionless. Gate therefore converted the correction term from g/dL to mg/dL before addition, scaling it by 1,000. The certified value fails the benchmark. The arithmetic follows the submitted expression. Grade C does not establish protocol equivalence. |
| Within limits | 383, 1010, 1025, 773, 837, 844, 88, 743, 51, 550 | Ten certified values matched. Eight had grade C and two had grade E. Only two of the ten submitted claims were marked supported. |

No independent arithmetic error was identified in the executed expressions. The two evidence classifications above remain questionable. The benchmark counts all nine escalations and the grade C miss as unsuccessful.

Five sessions ran concurrently. The scored set excludes three attempts with altered source text (435, 1010, 226), one pre-verification read issue (125) and one incomplete review caused by a mistyped request ID (109). Each was restarted in a clean session before scoring. The coordinator checked the final receipt inputs against the blinded JSON files. Protocols came from prior input documents for the same calculator. Where variants existed, the longest complete text was used. No previous plans or answers were supplied.


[Receipt fields by case](resolved_cases.md#block-14--deltoryx-gate-mcp)

### Block 18 · Codex × Deltoryx Gate MCP

Platform `84d855a`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6.2-sol` via Codex MCP (medium reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/OpenDeltoryx MCP/84d855a-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**12/20** matched the benchmark, **12/16** among `INFORM` decisions. Gate issued **4** escalations. The sessions used 53 planning rounds including 14 repairs, with 11 cases requiring no repair.

| Outcome | Cases | Attribution |
|---|---|---|
| Matched the benchmark | 12 of 20 | The first certified conclusion matched the date or fell within the numeric bounds in 12 of 16 `INFORM` cases (75%). |
| Formal escalation | 610, 455, 155 | Gate withheld three invalid plans. The planner used a nested document alias instead of the required document ID in 610, treated the calculator name as a unit in 455 and copied a display unit absent from the registry in 155. The registry includes `mL/min/1.73m2`. |
| Evidence escalation | 269 | The HEART protocol requires the assay upper reference limit to assign a tier. The sources omit that limit. Gate correctly withheld the result. |
| Grade E interpretation error | 379 | The repaired plan marked hypertension, unstable INR and alcohol exposure absent despite supporting evidence. Gate executed those selections and graded the result E. |
| Grade E timing differences | 500, 631 | In 500 the model changed two findings to absent because a later assessment did not establish their status at admission. The benchmark uses that assessment. In 631 the model used a prehospital measurement while the benchmark uses the emergency department measurement after treatment. These timing choices explain the misses. |
| Grade C protocol gap | 357 | The supplied MELD Na protocol omits the dialysis adjustment and final integer rounding used by the benchmark. The planner followed the supplied formula. Gate verified that formula, which could not reproduce the benchmark convention from the supplied rules alone. |

No arithmetic error was identified in the inspected Gate derivations. Grade E indicates reliance on interpretation and does not establish that Gate detected a particular mistake. All 20 sessions ran independently with up to five active at once. Each received the complete protocol from a previous input for the same calculator, using the longest version when several were available. No prior proposals or reference answers were supplied. Only the blinded inputs were passed through the local MCP adapter.


[Receipt fields by case](resolved_cases.md#block-18--deltoryx-gate-mcp)

### Block 19 · Codex × Deltoryx Gate MCP

Platform `67d0c36`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6.2-sol` via Codex MCP (high reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/OpenDeltoryx MCP/67d0c36-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**19/20** matched the benchmark, **19/19** among `INFORM` decisions. Gate issued **1** escalations. The sessions used 43 planning rounds including 4 repairs, with 17 cases requiring no repair.

| Outcome | Cases | Attribution |
|---|---|---|
| Certified value within bounds | 19 of 20 | All 19 `INFORM` conclusions matched the benchmark (95% overall). Gate assigned grade E to 14 and grade C to five. |
| Formal escalation | 873 | The planner used `ratio` as a unit in the claim and retained it through two repairs. The register did not declare that unit. Gate rejected the plan with `UNKNOWN_UNIT:ratio` and returned no certified value. |

The score uses the first certified conclusion. Among the 19 matches, 14 claims were supported, two required rounding review (698, 431) and three had an unconfirmed discrepancy (187, 671, 767). A match in those last three cases does not validate the initial claim. No Gate arithmetic error was identified.

Twenty independent sessions ran with up to five active at once. Each received the complete protocol from an earlier input for the same calculator, using the longest version when variants existed. No previous proposals or reference answers were supplied. The coordinator checked the sources, question, reported run ID and planner model before scoring.


[Receipt fields by case](resolved_cases.md#block-19--deltoryx-gate-mcp)

### Block 21 · Codex × Deltoryx Gate MCP

Platform `46b3322`, Gate `88d79bf`, `gate-layers-planner-51`, OpenAI `gpt-6.2-sol` via Codex MCP (high reasoning effort). Receipts record `thinking=null`, `max_tokens=null`, `structured_output=true` (schema in prompt), `max_retries=2`, `min_confidence_lower=null`, `max_uncertainty_width=null`. Each receipt is stored at `~/Library/Application Support/OpenDeltoryx MCP/46b3322-88d79bf-cc7d209db5aa/.build/opendeltoryx-mcp/codex/<run_id>/receipt.json`.

**17/20** matched the benchmark, **17/17** among `INFORM` decisions. Gate issued **3** escalations. The sessions used 49 planning rounds including 7 repairs, with 16 cases requiring no repair.

| Outcome | Cases | Attribution |
|---|---|---|
| Certified value within bounds | 17 of 20 | All 17 `INFORM` conclusions matched the benchmark (85% overall). Gate assigned grade E to 14 and grade C to three. |
| Evidence escalation | 268 | The HEART protocol requires a tier for initial troponin. The note supplies no initial result. Gate withheld an incomplete derivation. |
| Evidence escalation | 895 | The PSI protocol specifies BUN and an X-ray finding. The note refers to blood urea without a supplied conversion to BUN and does not specify the imaging modality. The two criteria cannot be established unambiguously from these sources. |
| Unit handling during planning | 146 | Gate rejected an unregistered unit twice. The planner used `mL/min/1.73 m²` in the claim while the catalog lists `mL/min/1.73m2`. It then removed the calculation and declared the equivalence missing. Gate withheld the incomplete plan and recorded `insufficient_evidence`. The trigger was a unit spelling mismatch. |

Of the 17 matches, 11 initial claims were supported, five required rounding review and one had an unconfirmed discrepancy (670). The benchmark match for 670 applies to the certified conclusion. No arithmetic error was identified in the inspected Gate results.

Twenty independent sessions ran with up to five active at once. Each received the complete protocol from an earlier input for the same calculator, using the longest version when variants existed. No previous proposals or reference answers were supplied. The coordinator checked the sources, question, reported run ID and planner model before scoring.


[Receipt fields by case](resolved_cases.md#block-21--deltoryx-gate-mcp)

## Estructura del proyecto

```text
projects/medcalc-bench-verified/
├── README.md              # Este resumen y tablero de progreso
├── PROTOCOL.md            # Guía operativa para que cualquier IA tome un bloque y lo documente
├── resolved_cases.md      # Tabla legible: 176 casos históricos, piloto Batch 7 y bloques MCP completados
├── resolved_cases.json    # Solo la base histórica (176 casos previos a MCP + piloto Batch 7); no se actualiza
├── blocks/
│   ├── index.json         # Índice maestro de los 47 bloques (estado, filas y contadores)
│   ├── block_01.json      # 20 casos (estratificados por calculadora) y su estado
│   ├── ...
│   └── block_47.json      # Últimos 4 casos
└── results/
    ├── results.jsonl      # Log append-only de resultados con Deltoryx Gate MCP (fuente de los contadores)
    └── schema.json        # Esquema JSON obligatorio para cada línea de results.jsonl
```

## Cómo tomar un bloque (para cualquier IA)

1. Lee [PROTOCOL.md](PROTOCOL.md) antes de empezar.
2. Abre [blocks/index.json](blocks/index.json) y elige un bloque con `"status": "pending"`.
3. Marca el bloque como `"in_progress"` (indicando host/modelo en `assigned_to`) en `blocks/index.json` y `blocks/block_XX.json`.
4. Ejecuta los 20 casos del bloque con **Deltoryx Gate MCP** siguiendo el modo de bajo consumo de tokens (un subagente o sesión limpia por caso, modelo rápido/económico como planificador por defecto y reglas de unidades en la primera propuesta).
5. Añade una línea por caso en [results/results.jsonl](results/results.jsonl) cumpliendo [results/schema.json](results/schema.json).
6. Actualiza el estado del bloque a `"completed"` en `blocks/block_XX.json` y `blocks/index.json`, y actualiza las tablas de `README.md` y `resolved_cases.md`.

## Relación con otros documentos

- Evaluación controlada por revisión en `MedCalc-Bench v1.2`: [docs/medcalc-bench-evaluation.md](../../docs/medcalc-bench-evaluation.md)
- Documentación y modo ahorro de tokens de Deltoryx Gate MCP: [integrations/mcp/README.md](../../integrations/mcp/README.md)
- Comprobación de los contadores: `python scripts/check_medcalc_tracker.py` (también se ejecuta en `tests/`)
- Skill de ejecución por lotes en Antigravity: [skills/deltoryx-batch/SKILL.md](../../skills/deltoryx-batch/SKILL.md)
