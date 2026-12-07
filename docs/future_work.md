# Desarrollo de Gate 4.0.0

El trabajo continúa exclusivamente sobre las [seis capas](gate_layers_architecture.md) y el contrato `gate-layers-1`. Estas prioridades describen mejoras de la implementación actual, sin introducir otro motor ni otra ruta de producto.

1. **Interpretación y latencia de Capa 4.** Reducir los tokens de razonamiento necesarios (~10k–25k actualmente en casos temporales con `super-vl-120b`) mediante afinado del modo `decomposed` y plantillas de reparación, manteniendo cero falsos positivos.
2. **Evaluación unificada y cobertura de diffs/código.** Ejecutar sobre el nuevo `HEAD` (con los valores predeterminados de `32768` tokens y `max_retries=2`) la batería completa de 26 casos, incluidos los 12 casos OCR/diff de `evaluation/inputs.json` y conjuntos independientes reservados.
3. **Calibración empírica real (Wilson 95 %).** Recopilar cuentas históricas adjudicadas independientemente por dominio y banda de grado (`wilson_bins`) para activar `empirical_confidence_interval` medido además de las cotas formales `[0, 1]`.
4. **Endurecimiento operativo de producto.** Incorporar trabajos asíncronos/colas para llamadas largas con razonamiento (~50–295 s), autenticación multi-tenant, conectores documentales/PR reales y trazabilidad de alertas por umbral (`confidence_threshold`).

La validación de ingeniería se informa por separado. Los resultados disponibles no demuestran aún una mejora de priorización de los comentarios OCR. Véase el [contrato de integración](gate_layers_api.md) para las garantías y límites actuales.
