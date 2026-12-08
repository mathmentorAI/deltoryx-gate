# Desarrollo de Gate 4.0.0

El trabajo continúa exclusivamente sobre las [seis capas](gate_layers_architecture.md) y el contrato `gate-layers-1`. Estas prioridades describen mejoras de la implementación actual, sin introducir otro motor ni otra ruta de producto.

1. **Cuellos de botella en diffs de código (`--suite ocr`).** Con `gate-layers-planner-11` (`6031a7f`) la batería temporal/aritmética alcanzó **14/14** casos correctos; el foco pasa a los cuatro bloqueos medidos en diffs: alcance y latencia de PRs multifichero (22 archivos / ~34.5k tokens provocando timeouts a 300 s), propagación de `revision_mode` desde `diff_binding` en premisas `quote`/`literal`, literales con `_` en código (`30_000`) / alcance de `count_lines`, y fragmentación sintáctica en `EVENT_VALUE_MISMATCH` sobre código + separación entre metas mecánicas y juicios de comportamiento.
2. **Latencia de Capa 4 en producción.** Reducir los tokens de razonamiento necesarios mediante afinado de `decomposed`, selección de contexto multifichero y plantillas de reparación, manteniendo cero falsos positivos.
3. **Calibración empírica real (Wilson 95 %).** Recopilar cuentas históricas adjudicadas independientemente por dominio y banda de grado (`wilson_bins`) para activar `empirical_confidence_interval` medido además de las cotas formales `[0, 1]`.
4. **Endurecimiento operativo de producto.** Incorporar trabajos asíncronos/colas para llamadas largas con razonamiento, autenticación multi-tenant, conectores documentales/PR reales y trazabilidad de alertas por umbral (`confidence_threshold`).

La validación de ingeniería se informa por separado. Los resultados disponibles no demuestran aún una mejora de priorización de los comentarios OCR. Véase el [contrato de integración](gate_layers_api.md) para las garantías y límites actuales.
