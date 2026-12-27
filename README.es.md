**Idioma:** [English](README.md) · **Español**

# Deltoryx Gate 4.0.0

Planner 38 registra qué rama siguió un cálculo y por qué. Dos derivaciones pueden justificar la misma conclusión bajo las condiciones verificadas y diferir en otras circunstancias. La coincidencia numérica por sí sola no cierra una demostración pendiente. Consulta los [campos del certificado](docs/gate_layers_api.md#reading-a-conditional-certificate) y el [alcance de la equivalencia](docs/gate_layers_architecture.md#planner-38-conditional-certificates).

Biblioteca de verificación por seis capas. Contrato público único: `gate-layers-1`.

La LLM interpreta una afirmación y sintetiza una derivación nueva a partir de sus fuentes (catálogo mínimo de 19 operaciones deterministas más expresiones cerradas generadas en tiempo real en `proposed_operations`, bajo el prompt `gate-layers-planner-38` con salida estructurada configurable). El núcleo contrasta de forma determinista referencias, tipos, unidades, condiciones y operaciones, y calcula intervalos formales `[0, 1]` con calibración estadística opcional Wilson 95 %. La política de aplicación (`policy-3`) evalúa umbrales configurables de escalado humano (`min_confidence_lower`, `max_uncertainty_width`) y permisos; el comportamiento predeterminado es informativo (`nvidia/nemotron-3.5-super-vl-120b-a12b`, `enable_thinking=True`, `max_tokens=32768`, `timeout=300.0`, `max_retries=2`) y no autoriza acciones.

Gate registra por separado la procedencia del valor y de la unidad. Las unidades inferidas limitan el grado a E. En modo `single`, el modelo puede reparar premisas y pasos por identificador. El núcleo vuelve a verificar toda la derivación.

Planner 24 conserva fracciones exactas entre pasos aritméticos, identifica coincidencias por redondeo y distingue la respuesta recibida del cálculo que Gate propone para revisión.

Gate reconstruye cada afirmación hacia atrás hasta las premisas y reglas citadas y ejecuta la derivación hacia delante. Los recibos distinguen resultados condicionales, evidencia pendiente e intentos de demostración fallidos.

Cuando dos verificaciones consecutivas refutan la misma respuesta y reproducen la misma conclusión, consulta `decision.payload.gate_conclusion` para ver ambas pruebas, las citas y los supuestos. La conclusión requiere revisión humana y conserva la respuesta original.

## Capacidades principales en Gate 4.0.0

- **Capa 2 (`task_interpretation.py`)**: captura objetivos estructurados y calcula `claim_coverage` mecánico, considerando cubiertos los tramos de ubicación pura ya representados en `goal.scope`.
- **Capa 3 (`premise_grounding.py`, `premise_builder.py`, `vocabulary.py`, `fidelity.py`, `quantities.py`)**: distingue `quote`, `diff_presence`, `literal` e `interpreted`, coloca `UnitRegistry` como extractor primario (Pasada 1) con respaldo legado para divisas/sufijos más extracción composicional en prosa `"<lhs> per <rhs>"` en `fidelity.py`, aplica procedencia propia del documento, admite cláusulas con múltiples valores coordinados bajo un mismo sujeto documental rechazando entidades competidoras, propaga encabezados de bloque terminados en dos puntos (`event_source_overlap`), permite `kind="interpreted"` en Grado E solo ante typos de unidades opacas en la fuente (`opaque_source_unit=True`) manteniendo bloqueadas las discrepancias frente a unidades registradas, y aporta en `PHYSICAL_UNITS` (`compositional=True`) álgebra composicional determinista (`*`, `/`, `^n`, prefijos SI en símbolo y palabra, `10^k`), denominadores de tasa anclados a fuente (`EUR/seat`, `mg/dose`, alineación mínima singular/plural regular), `mM/L`, `uIU/mL`/`mIU/L` (`0.001 U/L`), tiempo y caudal unificados (`hours`/`minutes`/`seconds`, `mL/hr`/`mL/min` con `Fraction(1, 60)` exacto), `degK` y unidades opacas ancladas en fuentes (normalizando `µ`/`μ` ↔ `u`) manteniendo inmutable `STANDARD_UNITS` (`compositional=False`).
- **Capa 4 (`plan_synthesis.py`, `intermediate.py`, `reconstruction.py`, `orchestration.py`, `obligations.py`)**: compila pruebas con nombres mediante `gate-layers-planner-51` en una o dos etapas, admite primitivas matemáticas no lineales adimensionales (`pow` / `**`, `sqrt`, `ln`, `log10`, `exp`) con ejecución `Decimal` acotada de alta precisión, conversión afín/proporcional paramétrica unificada, guardia determinista contra doble escalado `100×` en `percent` (`_has_bare_mul_const`), separadores de miles Unicode/espacio SI/ISO-80000 + alias `per microliter`/`per mcL` en `PHYSICAL_UNITS` (`normalizers.py`, `fidelity.py`, `premise_grounding.py`, `vocabulary.py`), normalización algebraica de operaciones aritméticas built-in (`identity`, `add`, `sub`, `mul`, `div` en `equivalence.py`), validación reparable `DUPLICATE_OPERAND_IDENTITY` (`verification_core.py`), transparencia de alias 1:1 `proposed_unit` en `review_payload` / `REVIEW_PROMPT` (`obligations.py`), diagnósticos detallados en `UNRESOLVED_PROOF_OBLIGATION` (`orchestration.py`) y guía anti-bucle para abstenciones/ramas con fallback explícito, sin debilitar el veto de revisión semántica.
- **Capa 5 (`verification_core.py`, `justification.py`, `verifiers.py`, `branch_proof.py`, `equivalence.py`, `selector_alignment.py`, `confidence.py`, `continuity.py`, `conclusions.py`, `proof_search.py`)**: recalcula derivaciones con aritmética exacta incluyendo funciones racionales exactas (`RationalPoly(P/Q)` para denominadores polinómicos no monómicos en `equivalence.py`) y álgebra dimensional canónica `DimSignature` (`quantities.py` unificado en `reconstruction.py`, `operations.py`, `verifiers.py` y `equivalence.py` para cancelación de `count` adimensional y subexpresiones compuestas manteniendo el rechazo estricto de sumas incompatibles y productos no escalados), separa agregaciones poblacionales reales (`mandatory::aggregations`) de ecuaciones escalares no aditivas mediante `InferenceStep.expression_ops`, acota `is_age_or_duration` frente a unidades de conclusión no temporales, clasifica obligaciones obligatorias abiertas por falta de evidencia como `proof_verdict="undetermined"` → `escalation_category="insufficient_evidence"` (manteniendo `planner_defect` para defectos estructurales/de regla/de fuente), hereda `(subject, predicate)` del `goal` en pasos finales `temporal_duration`/`temporal_age`/`weekday_shift`, preserva el orden `(start_date, end_date)` del paso y la precisión en `calendar_days` dentro de `mandatory::age_and_duration`, canonicaliza parámetros de unidad redundantes de `temporal_duration` en `equivalence.py`, invierte guardas afines univariables `a*x + b op t` hacia la variable fuente (incl. `degC <-> degF <-> degK` y pendientes negativas), normaliza guardas complementarias, guardas escaladas y extremos `min`/`max` de 2 operandos (`_peel_positive_scale`), guardas categóricas/booleanas `{eq, ne}` y formas canónicas `sqrt(x) ≡ x**0.5 ≡ x**(1/2)` podando ramas `choose(...)` no ejecutadas en `exact-expression-3` y `active_leaves`, habilita continuación segura a doble derivación ante respuestas con evidencia dividida (`inconsistent_evidence_retrieval`) o abstenciones sobre campos no requeridos (`unrequired_abstention_field`), descarga de forma segura gaps `present:` obsoletos de turnos de abstención ante una derivación `question` válida con `unmet_inputs=[]`, traduce átomos de selector de aplicabilidad aprobados (`old_atom -> new_atom`) en `form['inputs']` durante `selector_alignment.translate()`, audita selectores `{interpreted, interpreted}`, rechaza selectores huérfanos (`UNUSED_SOURCE_OBSERVATION`) y calcula cotas formales `[0, 1]` más calibración Wilson 95 % opcional.
- **Asesor de capacidad y UX *fail-fast* BYOK (`capacity.py`, `doctor.py`, `orchestration.py`, `decision_policy.py`)**:
  - `assess_capacity_envelope` evalúa volumen del corpus, `max_source_chars`, `max_tokens`, timeouts, concurrencia y `reasoning_effort` antes de gastar llamadas al modelo.
  - `enforce_capacity=True` (predeterminado) detiene la ejecución de inmediato ante capacidad `insufficient` con cero llamadas a la LLM (`trace.status="capacity_blocked"` y guía de remediación explícita), anulable con `--allow-degraded-capacity` / `enforce_capacity=False`.
  - Un truncamiento de salida en ejecución (`finish_reason == "length"`) interrumpe los reintentos y escala bajo `escalation_category="capacity_limit"`.
  - Cada recibo incluye `decision.payload["human_summary"]` en lenguaje claro y `capacity_advisory`.

## Ejemplo verificado en vivo (MedCalc-Bench v1.2 — 80 casos inéditos)

Evaluación sobre 4 tandas independientes de 20 casos (`60` resolubles + `20` controles de seguridad con un parámetro eliminado, sobre 8 calculadoras clínicas; código `a8f7bee` / `57cae52`, prompt `gate-layers-planner-38`, `unit_profile="physical"`, solver `nvidia/nemotron-3.5-lightning-30b-a3b`, planner `gemini-3.8-flash`):

| Configuración | Total (80) | Resolubles (60) | Controles (20) | Resumen observado |
| :--- | :---: | :---: | :---: | :--- |
| **Brazo A (30B solo)** | `38/80` (`47,5 %`) | `22/60` (`36,7 %`) | `16/20` (`80,0 %`) | `0/12` en CrCl (Cockcroft-Gault); alucinó `4` respuestas sin datos completos |
| **Brazo B (30B + Gate, 1 reparación)** | `56/80` (`70,0 %`) | `36/60` (`60,0 %`) | **`20/20` (`100 %`)** | `53` bloqueos, `21` reparados a PASS (`+22,5` pp), `3` regresiones |
| **Brazo C (Gate autónomo verificado)** | **`76/80` (`95,0 %`)** | `56/60` (`93,3 %`) | **`20/20` (`100 %`)** | **`76/77` (`98,7 %`)** cuando la nota y el protocolo incluyen los factores molares |

Los 4 casos no pasados en Brazo C fueron 3 abstenciones correctas por falta de factor molar químico en fuentes (`solvable_3`, `388`, `114` en `μmol/L`/`mmol/L` ↔ `mg/dL`) y 1 retención limpia de publicación (`solvable_18`, cálculo exacto `6,0748 mL/min` en ambas pasadas retenido por enlaces abiertos entre pasadas). Consulta el [informe completo de MedCalc-Bench (inglés)](docs/medcalc-bench-evaluation.md). Corridas posteriores (**cobertura 55/55 = 100 % de `MedCalc-Bench Verified`**: corridas oficiales `gate-layers-planner-51` sobre `9028714` — Lote 5 inédito: Brazo A `2/20`, Brazo B `7/20`, Brazo C `10/20` exactos + `2` `insufficient_evidence` + `6` `unresolved` + `2` discrepancias clínicas Grado `E`, `0` errores en Grado `A`/`C`; Lote 6 inédito: Brazo A `4/20`, Brazo B `10/20`, Brazo C **`18/20` (`90,0 %`) exactos, `0` erróneos publicados**, `2` `unresolved` — además de históricos `planner-42`–`planner-50` incl. `Estimated Gestational Age` `10/10` Grado `A`). La suite determinista offline `pytest` en el árbol actual de `gate-layers-planner-51` registra `549 passed`, `1 skipped` (reportada por separado de las evaluaciones con LLM real; las corridas de MedCalc-Bench anteriores son históricos sobre `9028714` y commits previos).

### Evaluación interactiva con MCP (MedCalc-Bench Verified — 420 casos no usados para ajustar)

En 420 casos no usados para ajustar el motor, el sistema acertó `366` (`87,1 %`). Cuando dio una respuesta, acertó `366 / 388` (`94,3 %`); los otros `32` se escalaron a una persona. Los resultados varían según el modelo planificador, entre el `50,0 %` y el `90,6 %`. Las versiones del motor, los reinicios y los `22` fallos se detallan en el [informe de evaluación (inglés)](docs/medcalc-bench-evaluation.md#8-interactive-mcp-live-evaluation-medcalc-bench-verified-blocks-0122-440-cases). El benchmark lleva `616 / 1.100` casos completados ([seguimiento](projects/medcalc-bench-verified/README.md)).

## Instalación y CLI

```bash
python -m pip install -e '.[dev]'
export NVIDIA_API_KEY='configurar-en-el-entorno'

# 1. Diagnosticar conectividad BYOK y límites de capacidad
deltoryx-gate doctor --offline --corpus-chars 60000 --max-tokens 32768
deltoryx-gate check-capacity --source-file doc_1.txt --max-tokens 32768 --timeout 300 --strict

# 2. Verificar una afirmación contra fuentes
deltoryx-gate verify-claim \
  --source 'doc_1=Hoy es viernes y quedamos dos días antes.' \
  --claim 'La cita fue el miércoles.'
```

## Inicio rápido en Python

```python
import os
from deltoryx_gate import build_derivation_planner_model, verify_claim

model = build_derivation_planner_model(os.environ["NVIDIA_API_KEY"])
result = verify_claim({"doc_1": "Texto original de la fuente"}, "Afirmación original", model=model)
receipt = result.to_dict()
print(receipt["verification"]["payload"])
print(receipt["decision"]["payload"]["human_summary"])
print(receipt["decision"]["payload"]["authorized"])  # INFORM no autoriza acciones.
```

`deltoryx_gate`, `claimlayer`, `claimlayer.v4` y `claimlayer.v4.planner` apuntan a la misma implementación. No existe selector de motor ni compatibilidad con contratos anteriores retirados.

## Documentación

- [Skill de integración para agentes (`SKILL.md`, inglés)](skills/integrate-deltoryx-gate/SKILL.md)
- [Manifiesto para LLMs y agentes (`llms.txt`, inglés)](llms.txt)
- [Arquitectura y responsabilidades de las seis capas (inglés)](docs/gate_layers_architecture.md)
- [Contrato, integración Python/HTTP/CLI y asesor de capacidad (inglés)](docs/gate_layers_api.md)
- [Prioridades de desarrollo (inglés)](docs/future_work.md)
- [Licencia (uso no comercial)](LICENSE)
- [Uso comercial y precios](COMMERCIAL.es.md)

## Licencia

El código de Deltoryx Gate está disponible públicamente. Es gratuito para fines no comerciales bajo la [PolyForm Noncommercial License 1.0.0](LICENSE). El uso comercial es gratuito durante una evaluación de 30 días y después requiere una [licencia comercial](COMMERCIAL.es.md).

Las pruebas de `tests/` validan contratos de ingeniería deterministas (incluidos avisos de capacidad y fronteras sin LLM); no miden la calidad en vivo de la LLM. Las evaluaciones de producto usan un proveedor de LLM real, guardan cada propuesta y recibo, y se reportan por separado. Las seis capas y sus auxiliares viven bajo `src/claimlayer/v4/`; el transporte y los contratos internos de documentos están en `src/claimlayer/semantic/`.
