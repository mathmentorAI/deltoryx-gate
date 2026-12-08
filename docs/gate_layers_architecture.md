# Deltoryx Gate: arquitectura de seis capas

Estado: implementada en el recorrido público v4; última actualización 8 de diciembre de 2026. Contrato `gate-layers-1`. Es la única implementación de producto disponible. La evidencia de evaluación y sus limitaciones se publica por ejecución, separada de las comprobaciones de ingeniería.

La LLM responde de interpretar la afirmación, leer semánticamente las fuentes y construir la derivación adecuada. El núcleo responde de las referencias, los contratos formales y la ejecución de esa derivación. La aplicación responde de qué acciones permite con esas garantías.

Una derivación válida puede resolver una pregunta equivocada. El recibo identifica qué se interpretó y qué se comprobó; no convierte la ejecución correcta en certificación de la interpretación.

## Recorrido implementado

```mermaid
flowchart TD
    A[Petición y fuentes] --> B[1. Contexto y fuentes]
    B --> C[2. Interpretación de la tarea · LLM]
    C --> D[3. Evidencia y premisas]
    D --> E[4. Síntesis de la derivación · LLM]
    E --> F[5. Verificación determinista]
    F --> G[6. Política y presentación]
    F -. Diagnóstico para reparar .-> E
    G --> H[Resultado informativo o decisión de política explícita]
```

Las capas son módulos de la misma biblioteca; no son microservicios ni agentes adicionales. Una llamada al proveedor produce tarea, premisas y planes (o dos llamadas en modo `synthesis_mode='decomposed'`). El orquestador permite por defecto dos reparaciones (`max_retries=2`, configurables en `[0, 5]`, con soporte opcional de proveedor/modelo escalado) y conserva todas las propuestas, incluidas las defectuosas.

| Capa | Implementación | Artefacto | Garantía y responsabilidad |
| --- | --- | --- | --- |
| 1. Contexto | `context.py` | `ContextBundle` | Conserva afirmación original, fuentes, hashes, revisiones externas, rutas y coordenadas disponibles. No garantiza suficiencia ni verdad externa. |
| 2. Interpretación | `task_interpretation.py` | `TaskSpec` | Captura objetivos con sujeto, predicado, valor, polaridad, revisión, condiciones y alcance, y calcula `claim_coverage`: qué palabras de contenido de la afirmación no cita ningún `original_quote`. La equivalencia con la afirmación original pertenece a la LLM; la cobertura es mecánica, no una revisión semántica. |
| 3. Premisas | `premise_builder.py` | `PremiseSet` | Distingue cita, extracción normalizada, presencia en diff e interpretación del modelo. Guarda lo admitido y rechazado. Una cita auténtica no certifica cualquier lectura del modelo. |
| 4. Síntesis | `plan_synthesis.py` | `DerivationPlan` | La LLM conecta premisas y operaciones para cada objetivo; declara carencias y operaciones propuestas. La pertinencia de la composición pertenece al modelo. |
| 5. Núcleo | `verification_core.py` y `confidence.py` | `VerificationReceipt` | Recomprueba referencias, dependencias, tipos, unidades, reglas, condiciones y ejecución, y calcula cotas formales `[0, 1]` y calibración opcional Wilson 95 %. Compara con objetivos estructurados; no interpreta la afirmación original. |
| 6. Decisión | `decision_policy.py` | `DecisionReceipt` | Informa por defecto (`policy-3`). Aplica umbrales de confianza/incertidumbre y categorías explícitas de escalado (`escalation_category`). Autorizar exige una política de aplicación explícita y vinculada a operación, payload y contexto. |

Los módulos se encuentran bajo `src/claimlayer/v4/`. `orchestration.py` coordina el recorrido y `planner.py` conserva la entrada pública. `deltoryx_gate.v4` reexporta la misma implementación, sin bifurcar el núcleo para Deltoryx Code.

## Contratos y procedencia

Cada artefacto incluye `schema_version`, `kind`, `artifact_id`, `content_digest`, `producer`, `parents` y `payload`. Su estado se conserva como JSON canónico inmutable. Las vistas devuelven copias; cambiar un objeto de entrada no cambia un recibo ya creado.

Los padres se identifican por ID y digest. Cambiar el contexto o la tarea invalida sus dependencias. El núcleo comprueba las relaciones y vuelve a obtener los datos desde sus referencias; no confía en un campo del modelo que diga «comprobado».

La revisión externa de una fuente —por ejemplo el SHA revisado— permanece separada del digest del documento entregado. Las citas por líneas usan coordenadas del documento desde 1; se conserva también el sistema de coordenadas original disponible. En código, ruta y SHA del hallazgo se entregan como contexto, no como etiquetas esperadas.

Los hashes acreditan identidad de contenido, no verdad ni autenticidad de emisor. Los nuevos artefactos no afirman estar firmados. La formalización y los recibos no reciben una probabilidad global sin calibración aplicable.

## Evidencia, interpretación y operaciones

Se distinguen cuatro clases de premisa:

- `quote`: fragmento original comprobado; predicado `text_span`.
- `diff_presence`: presencia de líneas comprobada contra el diff; predicado `text_present`.
- `literal`: valor contrastado mediante los normalizadores y comprobaciones de extracción existentes.
- `interpreted`: interpretación de la LLM con referencia comprobada; su valor permanece atribuido al modelo.

Cuando faltan `file` o `side` en `diff_presence`, solo se deducen si todo el rango citado es cuerpo de diff (con los marcadores de fin de línea admitidos), corresponde a un único archivo y contiene un único lado. Se registran en `diff_presence.inferred_fields`, con origen `diff_structure`. No se sobrescribe una declaración contradictoria ni se deduce el archivo o lado de un rango ambiguo. La propuesta original permanece intacta.

El núcleo vuelve a comprobar las referencias. Una premisa inválida afecta a los objetivos que dependen de ella; se conserva su diagnóstico aunque otros objetivos sean independientes.

`identity` preserva sujeto, predicado, condiciones y alcance. No transforma `text_present` en una afirmación sobre aserciones de tests. `count_lines` produce `line_count` del sujeto citado y registra el rango, filtro, lado del diff y convenio utilizados. El núcleo fija el alcance medido: un rango que no cubre todo el archivo y un filtro elegido por el modelo entran en `scope` de la proposición calculada, de modo que un recuento parcial o filtrado nunca se compara como si fuera el total del sujeto (la firma no coincide y el plan es inválido y reparable, no una refutación). Una `CountDefinition` declarada por la aplicación fija su propio predicado (por ejemplo `test_function_count`) con grado B; el modelo no puede sustituir su filtro. Sin definición, la pertinencia semántica del bloque elegido sigue atribuida al modelo. Truncado o convenio de salto ambiguo dejan el objetivo `incomplete`. Una dimensión incompatible o una unidad desconocida es un defecto formal, no una refutación del comentario.

Se reutilizan el catálogo mínimo del núcleo (19 operaciones deterministas en `operations.py`: 4 temporales, 5 aritméticas exactas `Decimal`, `count_lines`, 6 comparaciones alineadas por unidades, `unit_conversion`, `identity` y `rule_application`), el lenguaje cerrado de expresiones (`reconstruction.py`) y las obligaciones formales de v4. Las llamadas de semántica abierta se desactivan dentro del núcleo y no se ejecuta código libre propuesto por la LLM.

Para lógicas nuevas o condicionales fuera del catálogo fijo (por ejemplo instanciación de reglas universales o filtros de dominio), la LLM define expresiones en tiempo real en `proposed_operations` con nodos de datos (`{"input": "x"} | {"const": scalar|null} | {"op": primitive, "args": [...]}`). Si una expresión evalúa a `null`, `_make_executor` la convierte en `missing_input` (`PROPOSED_EXPRESSION_CONDITION_NOT_MET`) dejando el objetivo `incomplete`. Estas composiciones ejecutadas por Deltoryx reciben grado `C` (o menor si dependen de una premisa interpretada); una operación sin expresión ejecutable queda en grado `D` como afirmación del modelo sin ejecutar. `ClaimNode` y `verification_core.py` normalizan condiciones tanto en diccionario como en texto manteniendo el rechazo (`FORMAL_TARGET_MISMATCH`) si una meta incondicional intenta apoyarse en una derivación condicional.

El modelo puede equivocarse al elegir un objetivo, una premisa o una composición. La arquitectura hace atribuible ese fallo; no promete eliminarlo automáticamente.

## Prompt de síntesis y configuración predeterminada vigente

El prompt activo es **`gate-layers-planner-11`** (`plan_synthesis.py`):

- **Salidas estructuradas (`structured_output=True`) en orden causal y poda por modalidad**: `OpenAICompatibleModel` serializa el cuerpo HTTP conservando el orden de declaración del esquema (`task → premises → proposed_operations → plans → assumptions`; y dentro de `plans`, `goal_id → steps → conclusion_id → missing_premises`), evitando que el decodificador genere `plans` antes que `task`/`premises` o duplique planes por `goal_id`.
- **Reparación sin re-transcripción manual de `frozen_task`**: cuando `frozen_task` está presente, `reinterpretation=false` y `task=null` reutilizan el `TaskSpec` congelado sin exigir copia literal; las ediciones de prosa en `ambiguities` no invalidan si `goals` permanece intacto. En Capa 2 (`task_interpretation.py`), `GOAL_VALUE_UNIT_MISMATCH` impide congelar una meta que combine unidad numérica con valor en texto no numérico.
- **Procedencia propia en Capa 3 (`premise_grounding.py`)**: distingue los tokens del `document_id` citado, archivo propio en `diff_binding` y encabezados estructurales del mismo span frente a tokens de otros documentos o entidades de otras cláusulas (*anti-entity-swap*).
- **Verificación de supuestos y diagnósticos en Capa 5**: `_verify_financial_derivation_assumptions` adjunta explícitamente al recibo los supuestos de modelado lineal/principal constante en lugar de refutar aritmética válida por vocabulario oculto (manteniendo refutación explícita en `correspondence_facts` o mediante `require_explicit_assumptions`). Comparaciones entre `ratio_difference` (`percentage_point`/`basis_point`) y `annual_rate_difference` (`percentage_points_per_annum`) registran `annual_rate_spread_unit_assumed`. `FORMAL_TARGET_MISMATCH`, `FORMAL_OBLIGATION_REFUTED`, `INCOMPATIBLE_TARGET_DIMENSIONS` (`repair_owner='interpretation'`) y `ARITHMETIC_INCOMPATIBLE_UNIT_DIMENSIONS` propagan evidencia y `required_change` accionables.
- **Modos de síntesis y escalado**: admite modo `single` o `decomposed` (extracción en etapa 1 + planificación en etapa 2) y proveedor/modelo escalado en reintentos (`repair_model`, `repair_synthesis_mode`, `allow_fresh_task_on_escalation`).
- **Configuración predeterminada validada**: `nvidia/nemotron-3.5-super-vl-120b-a12b` en NVIDIA NIM (`https://integrate.api.nvidia.com/v1`), `enable_thinking=True`, `max_tokens=32768`, `timeout=300.0`, `temperature=0` y `max_retries=2`. Con esta configuración se evitan los truncamientos observados en pensamiento largo (`>16k` tokens) en casos temporales multi-cláusula.

## Estados y reparación

`VerificationReceipt.payload.goals` contiene el resultado por objetivo:

| Campo | Estados |
| --- | --- |
| `derivation_status` | `valid`, `invalid`, `incomplete`, `not_run` |
| `formal_comparison` | `satisfied`, `contradicted`, `undetermined`, `not_evaluated` |

El recibo agregado conserva objetivos, comprobaciones de evidencia, pasos recalculados, supuestos, carencias y errores. `semantic_coverage` permanece `not_assessed`: contar objetivos cubiertos no demuestra que la LLM no haya omitido una cláusula de la petición. Lo que sí se registra es la cobertura mecánica de la capa 2 (`TaskSpec.payload.claim_coverage`): tramos de la afirmación que ningún objetivo cita. Se conservan como `UNCOVERED_CLAIM_SPANS` en el recibo y se excluyen del feedback de reparación del plan; la tarea permanece fijada. La decisión los muestra junto al resultado formal y una `ActionPolicy` exige por defecto cobertura completa para autorizar (`require_full_claim_coverage`). Una cobertura completa no certifica que cada objetivo interprete bien su fragmento.

La tarea queda fijada durante la reparación del plan. Una reinterpretación debe ser explícita, genera otro artefacto e invalida sus dependencias sin ampliar el presupuesto. Un intento fallido no reutiliza un recibo exitoso de otro intento.

`plans` contiene únicamente objetos de plan; una entrada de otro tipo se rechaza con posición, contenido y la indicación de que `proposed_operations` pertenece al nivel superior. El error de cambio de proposición mediante `identity` muestra la entrada y salida declarada y pide declarar la carencia mediante `conclusion_id=null` y `missing_premises`, conservando la tarea, en lugar de renombrar el predicado. Estos diagnósticos no reparan automáticamente ni relajan el verificador.

Cada error separa etapa, detector y responsable de reparación. La causa se marca como desconocida cuando no se ha determinado. Los errores del proveedor pertenecen a infraestructura; no significan ausencia de evidencia. Agotar intentos nunca convierte un plan en válido.

## Política predeterminada, intervalos `[0, 1]` y autorización (`policy-3`)

La capa 5 (`confidence.py`) calcula cotas formales de evidencia en `[0, 1]` (`kind="formal_evidence_bounds"`, condicionadas a `model_task_interpretation`) a partir de los grados `A`–`E` (`GRADE_LOWER_WEIGHTS`: `A=1.0`, `B=0.9`, `C=0.75`, `D=0.4`, `E=0.35`), escalando además el límite inferior si `claim_coverage_ratio < 1.0`. En confirmaciones grado `A` el intervalo es `[1.0, 1.0]`; en refutaciones grado `A` es `[0.0, 0.0]` (certeza direccional de refutación `1 - upper = 1.0`); y en derivaciones `incomplete` o defectuosas colapsa a `[0.0, 1.0]`. Si el `DomainProfile` aporta `EmpiricalCalibration(wilson_bins=...)` sobre muestra histórica medida, se adjunta adicionalmente el intervalo Wilson 95 % (`empirical_confidence_interval`); sin datos reales queda en `calibration_status="uncalibrated"` (`calibrated_correctness_probability=null`).

Sin `ActionPolicy`, un resultado formal completo devuelve `INFORM`, `scope=report` y `authorized=false` (salvo que supere los umbrales opcionales `min_confidence_lower` o `max_uncertainty_width`, en cuyo caso devuelve `ESCALATE` con `escalation_category="confidence_threshold"`). Los recorridos incompletos, inválidos o bloqueados terminan en `ESCALATE` con categorías explícitas: `insufficient_evidence`, `planner_defect`, `confidence_threshold`, `policy_requirement` o `infrastructure_error`.

Una autorización `PASS` requiere una política explícita de aplicación con ID, versión, aceptación explícita de la interpretación del modelo, umbral de ejecución y digests de contexto y payload. Todos los objetivos deben estar satisfechos y cumplir ese umbral. Un error formal no puede ser compensado por pesos.

El recibo queda vinculado a la verificación y al contexto. Antes de consumir una autorización, `decision_is_current` comprueba además la operación y la política vigentes. El servicio permite instalar la política mediante `DELTORYX_ACTION_POLICY_FILE`; el cliente HTTP no puede suministrar su propia política.

Los recibos son decisiones, no ejecutan por sí mismos una acción externa. La explicación distingue interpretación atribuida, resultado formal y permiso operativo.

## Interfaz pública única

La biblioteca se publica como `deltoryx-gate` 4.0.0 y tiene un único contrato de producto, `gate-layers-1`. Los importadores `deltoryx_gate` y `claimlayer.v4` resuelven la misma implementación.

Las entradas son `claimlayer.v4.planner.verify_claim`, `POST /api/v1/v4/claims/verify` y el comando `deltoryx-gate verify-claim`. El almacén acepta exclusivamente recibos de este contrato y calcula sus métricas. No hay selector de versión, ruta alternativa ni fallback a otro motor.

Véase [contrato y ejemplos de integración](gate_layers_api.md).

## Evaluación y límites

Las comprobaciones de ingeniería validan contratos, referencias, aislamiento, unidades, hashes, autorización y transporte. No se presentan como calidad del producto.

Las evaluaciones nuevas entran por `verify_claim` o la API v4 con una LLM real que construye la derivación desde cero para cada afirmación y control. Se guardan propuestas defectuosas y reparaciones; se excluyen del contexto etiquetas esperadas, resultados anteriores y respuestas posteriores de autores. No se usan planes manuales, replays, respuestas cacheadas ni modelos simulados. Una caída del proveedor conserva lo completado y deja pendientes explícitos.

El conjunto inicial comprende doce casos OCR y catorce regresiones temporales conocidas. Son regresiones conocidas, no un nuevo conjunto independiente ni una demostración de generalización. La comprobación HTTP añade cuatro llamadas reales para validar el recorrido de servicio y persistencia. Su éxito de transporte se informa separado del acierto de los cálculos.

Para resultados y recibos de la plataforma, consultar `evidence/gate_layers/README.md`. La mejora de interpretación y la utilidad para decidir revisiones deben medirse; no se deducen de esta reorganización.
