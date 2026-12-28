# Protocolo de ejecución por bloques — MedCalc-Bench-Verified

Esta guía permite que cualquier agente de IA (Antigravity, Claude, Codex, etc.) tome un bloque de 20 casos pendientes del benchmark **MedCalc-Bench-Verified**, lo verifique con **Deltoryx Gate (Deltoryx Gate MCP)** gastando los mínimos tokens posibles y documente el resultado de forma uniforme.

## 1. Reglas de integridad y privacidad

- **Nunca** incluyas notas clínicas crudas, textos completos de protocolos, peticiones/respuestas completas de Gate ni respuestas de referencia (`ground_truth`) en archivos versionados en Git.
- **No** modifiques las particiones de los bloques ya creados (`row_numbers` en `blocks/block_XX.json`).
- **No** emitas recomendaciones clínicas ni cálculos independientes como si fueran el veredicto de Gate: registra únicamente el veredicto devuelto por `deltoryx_report`.
- Si el servidor MCP `deltoryx-gate` no está disponible o devuelve un error de infraestructura, detente y marca el caso/bloque con el bloqueo en lugar de inventar resultados.

## 2. Seleccionar y reservar un bloque

1. Consulta `blocks/index.json` y selecciona el primer bloque con `"status": "pending"` (por ejemplo, `block_01`).
2. Cambia `"status"` a `"in_progress"` y rellena `"assigned_to"` (por ejemplo `"antigravity/gemini-flash"` o `"codex/gpt-5"`) tanto en `blocks/index.json` como en `blocks/block_XX.json`.

## 3. Ejecución en modo bajo consumo de tokens

Para evitar que el contexto crezca cuadráticamente entre casos:

1. **Una sesión o subagente limpio por caso:** no encadenes los 20 casos en una misma conversación larga. El coordinador solo despacha un caso a la vez (o en pequeños lotes) a un subagente limpio y recoge el resumen de una línea.
2. **Modelo planificador económico por defecto:** usa un modelo rápido/barato (p. ej. `flash`) para los turnos mecánicos de `deltoryx_plan`, congelado para todo el bloque.
3. **Regla estricta de puntuación y repeticiones:**
   - **Cuenta siempre la primera ejecución completa con entrada válida.**
   - **Un `ESCALATE` es un resultado final**; no se repite un caso con el mismo ni con otro modelo para intentar mejorarlo.
   - **Solo se permite repetir un caso ante un fallo técnico o de entrada demostrable** (p. ej. protocolo truncado/alterado, `claim` mal formado, error HTTP `429` o sesión abortada sin veredicto) **detectado antes de puntuar** frente a la referencia.
   - **Toda repetición debe registrarse con su motivo demostrable y conservar ambos recibos** en disco.
4. **Evitar rondas de reparación innecesarias:**
   - No inventes unidades compuestas fuera de la lista `units` del payload; haz primero adimensionales los operandos antes de escalar.
   - Usa `kind: "literal"` siempre que el número y su unidad estén escritos en la fuente.
   - Para criterios booleanos interpretados, declara `boolean_basis` como `"stated"` (con cita), `"inferred"` (con cita y `basis_note`) o `"not_mentioned"` (sin cita del registro del sujeto, con `default_rule_id` opcional apuntando a un hecho `quote`).
   - Copia `goal.unit` literalmente de la afirmación; si es incompatible con la dimensión calculada, no la sustituyas en silencio.
   - Usa `cases(...)` dentro de la fórmula para tablas por tramos y reutiliza `@cN` de `concept_registry` y los campos de `request.unchanged` en reparaciones.
5. **Flujo MCP por caso:**
   - Inicia la verificación con `deltoryx_verify(...)` (o la herramienta local de MedCalc si está habilitada en tu entorno privado).
   - Responde cada petición viva (`proposal`, `repair`, `review`) con `deltoryx_plan(session, id, proposal, model=...)` indicando el identificador real del modelo activo si se conoce.
   - Finaliza siempre con `deltoryx_report(session, language="es")` antes de pasar al siguiente caso.

## 4. Documentar los resultados

Por cada caso terminado:

1. Añade una línea JSON válida en `results/results.jsonl` ajustada a `results/schema.json`:
   ```json
   {"case_id":"verified_101","row_number":"101","block_id":"block_01","calculator_name":"...","host":"antigravity","model":"...","run_id":"...","platform_commit":"...","gate_commit":"...","disposition":"INFORM","resolution":"...","comparison":"...","grade":"A","gate_value":null,"gate_unit":null,"plan_rounds":2,"repairs":0,"recorded_at_utc":"2026-12-23T18:00:00+00:00"}
   ```
2. Actualiza el estado de ese caso en `blocks/block_XX.json` (`"status": "completed"`).
3. Al completar los 20 casos del bloque:
   - Marca `"status": "completed"` en `blocks/block_XX.json` y `blocks/index.json`.
   - Actualiza los contadores de progreso en `README.md` y añade los resultados al resumen de `resolved_cases.md`.
