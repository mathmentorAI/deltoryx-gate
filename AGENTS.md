# Evaluaciones de Deltoryx Gate y Deltoryx Code

Cada prueba nueva del producto debe ejecutar v4 con una LLM real que construya el motor de inferencia específico de cada caso. La entrada es la afirmación original y sus fuentes. La LLM propone las premisas, sus referencias y las operaciones que las conectan con la conclusión. El verificador de Deltoryx contrasta las premisas con las fuentes, comprueba las operaciones y ejecuta la derivación admitida.

Usa `POST /api/v1/v4/claims/verify` o `claimlayer.v4.planner.verify_claim` con el modelo configurado. En una comparación con otra herramienta, aplica este recorrido a cada hallazgo y también a cada control modificado. Registra el modelo, la propuesta recibida, el resultado de la verificación y su justificación. Una propuesta defectuosa de la LLM cuenta como fallo del recorrido y debe constar en los resultados.

Queda descartado ejecutar evaluaciones de producto con reglas estáticas, verificadores aislados, planes escritos a mano, propuestas grabadas, cachés de respuestas o modelos simulados. Esto también se aplica a los pilotos, las comparativas y los modos por defecto de sus ejecutables. Si el proveedor está inaccesible, detén la prueba, identifica los casos pendientes y registra el bloqueo de infraestructura por separado. No ejecutes una alternativa ni atribuyas al producto un resultado para esos casos.

Los resultados históricos deben interpretarse según la versión y el recorrido que realmente se ejecutaron.

## Única versión de producto

El desarrollo continúa exclusivamente sobre Deltoryx Gate 4.0.0 y la arquitectura de seis capas con contrato `gate-layers-1`. Las entradas son `claimlayer.v4.planner.verify_claim`, `POST /api/v1/v4/claims/verify` y `deltoryx-gate verify-claim`. `deltoryx_gate` y `claimlayer` importan la misma implementación.

No se deben restaurar motores, rutas, interfaces, ejemplos ni ejecutables de versiones anteriores, ni introducir un selector para utilizarlos. Los auxiliares internos de extracción y cálculo forman parte del núcleo actual. Las comprobaciones de ingeniería de contratos y empaquetado se informan separadas de las evaluaciones de producto con LLM real.

## Sin tablas ni reglas de patrones

El producto no se mejora con listas que haya que mantener. Esta norma se aplica al código, a los prompts y a las propuestas de diseño.

1. **Queda descartado añadir o proponer** tablas de alias o sinónimos, listas de palabras, expresiones regulares que interpreten el significado de un texto, catálogos de fórmulas y reglas por unidad, calculadora, idioma o sector. Tampoco como solución provisional ni aportadas por la aplicación.
2. **Reparto de papeles.** El modelo interpreta el lenguaje y declara lo que ha interpretado. Gate comprueba esa declaración por su estructura: cita exacta, valor, dimensiones, operaciones y dependencias.
3. **El grado depende de lo que Gate comprueba**, no de la etiqueta del modelo ni de una palabra encontrada en el texto. Si algo no se puede demostrar, queda sin determinar.
4. **Ante un caso que falla**, busca la causa general. Si la solución necesita enumerar casos, no es válida: detente y plantéalo al responsable del proyecto.
5. **Solo se admiten** definiciones exactas y estables (por ejemplo, 1 kg = 1000 g) y analizadores de lenguajes formales con gramática cerrada (JSON, diff, expresiones matemáticas). No pueden usarse para deducir intención ni significado.
6. **El código anterior que no cumpla esta norma no se amplía ni se toma como precedente.** Se sustituye por un mecanismo general cuando se trabaje en esa parte.

## Registro y reporte estricto de ejemplos y salidas actuales

Para no mezclar peras con manzanas, todo reporte, tabla o comparativa de ejemplos de Deltoryx debe cumplir estas reglas sin excepción:

1. **Solo la versión actual (`HEAD`) cuenta como resultado actual.** Al informar resultados de ejemplos, declara siempre el commit exacto (`git rev-parse --short HEAD`), la versión de prompt (`DERIVATION_PLANNER_PROMPT_VERSION`), el modelo y proveedor reales, los parámetros activos (`thinking`, `max_tokens`, `structured_output`, reintentos y umbrales `min_confidence_lower` / `max_uncertainty_width`) y la ruta del recibo JSON de esa corrida.
2. **Prohibido mezclar resultados ejecutados con no ejecutados o con tests unitarios.** Nunca incluyas en una misma tabla de resultados del producto:
   - casos de `evaluation/inputs.json` que no se ejecutaron en esa misma corrida con LLM real;
   - salidas esperadas o teóricas mezcladas con salidas reales observadas;
   - comprobaciones unitarias o deterministas de `pytest` (sin LLM real);
   - corridas de commits o versiones de prompt anteriores (por ejemplo `gate-layers-planner-7` frente a `gate-layers-planner-8`, o antes/después de un cambio de Capas 4–6).
3. **Separación obligatoria en dos bloques.** Si mencionas casos pendientes junto a casos ejecutados, sepáralos explícitamente en: (a) **Ejecutados en el `HEAD` actual con LLM real**, reportando literalmente desde el recibo `derivation_status`, `formal_comparison`, `grade`, `confidence_interval`, `disposition`, `escalation_category` y `reasons`; y (b) **No ejecutados en el `HEAD` actual**, sin atribuirles ningún output de producto.
4. **Distinción entre naturaleza del caso y salida real del sistema.** Diferencia siempre si un caso es resoluble o indeterminado según sus fuentes frente a lo que realmente devolvió Deltoryx en la ejecución (incluyendo si escaló por `insufficient_evidence` o por `planner_defect`).
5. **Invalidación automática tras cambios.** Cualquier cambio en prompts, esquemas, bucle de reparación, verificación o política de decisión convierte las corridas anteriores en **históricas**. No pueden citarse como salidas de la versión actual hasta volver a ejecutar el conjunto completo sobre el nuevo `HEAD`.

## Idioma de documentación y README en GitHub

`deltoryx-gate` es el único repositorio del producto. Mantener de forma permanente:

1. **README principal en inglés (`README.md`)**: la portada de GitHub (`README.md`) se mantiene siempre en **inglés**, con un enlace visible en la parte superior a su traducción al español (`README.es.md`).
2. **Traducción al español sincronizada (`README.es.md`)**: mantener `README.es.md` en español con un enlace visible en la parte superior de vuelta a `README.md`. Si en algún destino solo se admite un único README, se usa exclusivamente el inglés (`README.md`).
3. **Documentación técnica en inglés**: toda la documentación técnica del repositorio (`docs/*.md`) se escribe y actualiza siempre en **inglés**. No revertir a español `README.md` ni la documentación técnica en futuras actualizaciones.

## Documentos internos

Los análisis internos (legales, comerciales, de seguridad o de estrategia) no se guardan en este repositorio. Van en un repositorio privado.
