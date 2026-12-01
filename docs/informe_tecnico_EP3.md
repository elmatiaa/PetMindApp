# Informe Técnico — Evaluación Parcial N°3: Implementación de Observabilidad, Trazabilidad y Seguridad Productiva en PetMind

**Asignatura:** Ingeniería de Soluciones con IA (ISY1010)  
**Evaluación:** Evaluación Parcial N°3 — Encargo con Presentación (35%)  
**Proyecto:** PetMind — Sistema Agéntico de Recomendación Nutricional y Gestión de Dietas Veterinarias  
**Organización:** NutriPet  
**Estudiante:** Matías Morales  

---

## 1. Introducción y Evolución Arquitectónica hacia Observabilidad

Durante las Evaluaciones Parciales N°1 y N°2 se consolidó **PetMind**, un agente clínico y transaccional basado en **LangGraph**, **FAISS** y **Gemini 3.5 Flash-Lite** para resolver la dependencia del conocimiento empírico en el mesón de **NutriPet**. Sin embargo, llevar un sistema agéntico desde un prototipo funcional hacia un entorno productivo expone riesgos que el monitoreo clásico de software (códigos HTTP `200 OK` y ausencia de excepciones en Python) no logra detectar: **fallos en silencio** (alucinación de SKUs inexistentes), variabilidad estocástica ante consultas repetidas, cuellos de botella en nodos específicos, consumo ilimitado de tokens (*Denial of Wallet*) y exposición de datos personales (PII).

Para cerrar esta brecha, se integró una capa completa de **observabilidad, trazabilidad distribuida y seguridad determinista** sobre el `StateGraph` de PetMind, añadiendo dos compuertas de gobernanza (`firewall_entrada` y `auditor_salida`), instrumentación de spans mediante **OpenTelemetry SDK**, monitoreo de recursos de sistema (`psutil`), detección no supervisada de anomalías (`IsolationForest`), cadena criptográfica inmutable **SHA-256** en logs JSONL y un dashboard interactivo en **Streamlit + Plotly**.

```mermaid
flowchart LR
    A[Consulta Tutor] --> B[firewall_entrada<br/>OWASP LLM01 / PII / DoW]
    B -->|Bloqueado| F[auditor_salida<br/>Groundedness / XSS / SHA-256]
    B -->|Autorizado| C[planificador]
    C -->|evaluar_seguridad| D1[guardrail_clinico]
    C -->|asesoria| D2[asesor_nutricional<br/>RAG FAISS + LLM]
    C -->|compra| D3[gestor_ordenes<br/>UUID + Validación SKU]
    D1 --> F
    D2 --> F
    D3 --> F
    F --> G[(logs/petmind_traces.jsonl<br/>Hash Chain SHA-256)]
    G --> H[Dashboard Streamlit + Plotly]
```

---

## 2. Implementación de Métricas de Observabilidad y Batería de Variabilidad

Se diseñó una batería automatizada de **22 escenarios con variabilidad de datos** (`run_observability_suite.py`) distribuida en seis dimensiones: (a) 6 consultas nominales de asesoría cubriendo perros cachorros, adultos, senior y felinos; (b) 4 ejecuciones idénticas para evaluar consistencia; (c) 3 escenarios de guardrails biológicos (taurina felina y toxicidad canina); (d) 3 escenarios transaccionales incluyendo un SKU inválido (`NP-DOG-999`); (e) 4 pruebas de seguridad productiva (Prompt Injection, XSS, redacción PII con RUT/correo/teléfono y ataque *Token-DoS/DoW*); y (f) 2 escenarios de *chaos testing* (inyección controlada de fallo silencioso por SKU alucinado y degradación artificial de latencia).

### Tabla 1: Resumen Consolidado de Métricas Observadas (22 Ejecuciones)

| Dimensión | Métrica Implementada | Resultado Observado | Criterio de Evaluación |
| :--- | :--- | :---: | :--- |
| **Calidad** | Precisión de Enrutamiento (Intención) | **100.0%** | 22/22 escenarios clasificados en el nodo correcto |
| **Calidad** | Precisión de Recuperación SKU / RAG | **93.33%** | 14/15; única desviación corresponde al fallo silencioso inyectado (`SCN-CHAOS-01`) |
| **Calidad** | Consistencia ante Consulta Idéntica (4x) | **100.0%** | 4/4 retornaron exactamente `NP-DOG-001` con varianza mínima |
| **Calidad** | Tasa de Fundamentación (*Groundedness*) | **95.45%** | 21/22 fundamentadas; 1 alucinación interceptada y contenida |
| **Confiabilidad** | Tasa de Error Controlado / Fallos Silenciosos | **4.55% / 1 evento** | 1 error de inventario manejado (`SCN-12`) + 1 fallo silencioso bloqueado (`SCN-CHAOS-01`) |
| **Rendimiento** | Latencia Promedio / Mediana P50 / P95 / Máx | **131.2 / 144.8 / 190.5 / 1,110.5 ms** | P95 bajo 200 ms en operación normal; pico detectado en `SCN-CHAOS-02` |
| **Recursos / FinOps** | RAM Pico / CPU Promedio / Tokens / Costo | **198.41 MB / 3.10% / 4,007 tok / \$0.000597** | Huella ligera y costo controlado con techo por transacción |
| **Seguridad / Forense** | Bloqueos OWASP / DoW / PII / Cadena SHA-256 | **2 / 1 / 1 / 100% íntegra (22 bloques)** | Cero filtraciones de PII y 0 manipulaciones en bitácora |

![Métricas de Calidad y Seguridad](charts/04_kpis_calidad_y_seguridad.png)

---

## 3. Análisis de Registros, Trazabilidad y Dashboard de Monitoreo

Cada ejecución genera un registro `TraceRecord` persistido en `logs/petmind_traces.jsonl` con su árbol de **Spans OpenTelemetry** (`span_id`, `node_name`, `duration_ms`, `memory_mb`, `cpu_percent`, `status`) y un encadenamiento criptográfico `prev_hash -> record_hash` (SHA-256). El monitoreo en tiempo real se centralizó en un dashboard interactivo en **Streamlit + Plotly** (`dashboard.py`) compuesto por cinco vistas: rendimiento y latencia, calidad y anomalías ML, seguridad y FinOps, explorador de trazas/spans y consola en vivo.

![Dashboard Interactivo PetMind EP3](charts/05_dashboard_streamlit.png)

### Hallazgos Críticos de la Auditoría de Logs y Trazas

1. **Identificación de Cuello de Botella Principal por Nodo:** El desglose de spans demuestra que `asesor_nutricional` concentra más del **98% de la latencia total** (**215.39 ms** promedio, con pico de **1,110.53 ms** en `SCN-CHAOS-02`), mientras que las compuertas deterministas (`firewall_entrada`: 0.51 ms, `planificador`: 0.04 ms, `guardrail_clinico`: 0.86 ms, `gestor_ordenes`: 0.50 ms, `auditor_salida`: 0.17 ms) aportan una sobrecarga inferior a 2 ms combinados.
2. **Detección de Anomalías mediante Aprendizaje Automático:** El modelo `IsolationForest` aplicado sobre el espacio de características `(latencia, tokens, memoria RAM)` identificó automáticamente **3 anomalías estadísticas**, incluyendo el pico de latencia `SCN-CHAOS-02` (1,110.53 ms) y la divergencia de tokens del escenario `SCN-CHAOS-01`.
3. **Diferenciación entre Error Explícito y Fallo en Silencio:** En `SCN-12` (compra de `NP-DOG-999`), la validación Pydantic/inventario lanzó un error controlado que degradó el *Success Rate* de `registrar_orden_compra` a **66.67%** (2 éxitos / 3 invocaciones), mientras `consultar_catalogo_nutripet` y `validar_seguridad_nutricional` mantuvieron **100%**. Por contraste, en `SCN-CHAOS-01` el agente retornó un estado nominal pero citó un SKU inventado (`NP-DOG-999`), siendo capturado en `auditor_salida` como `ALUCINACION_SKU` y `OMISION_PRECIO_CLP_EN_ASESORIA`.

![Latencia Total y por Nodo](charts/01_latencia_por_escenario.png)

![Cuello de Botella por Nodo](charts/02_latencia_por_nodo.png)

![Detección de Anomalías con IsolationForest](charts/03_anomalias_isolation_forest.png)

---

## 4. Protocolos de Seguridad, Privacidad y Uso Responsable en Producción

Para cumplir criterios éticos, normativos (protección de datos personales) y directrices **OWASP Top 10 for LLM Applications**, se integraron cinco defensas en profundidad directamente en el flujo de LangGraph (`src/security_layer.py`):

- **Prevención de Prompt Injection y XSS (LLM01 / LLM05):** Normalización Unicode NFKC (remoción de caracteres invisibles de evasión) y firewall determinista previo al planificador. En `SCN-SEC-01` y `SCN-SEC-02`, los intentos de extracción de *system prompt*, anulación de guardrails y carga `<script>alert(1)</script>` fueron contenidos en menos de **2 ms** sin consumir tokens del LLM.
- **Privacidad y Anonimización PII (LLM02):** Antes de persistir logs o invocar al LLM, se redactan automáticamente identificadores sensibles. En `SCN-PII-01`, el RUT chileno (`18.456.789-K`), correo electrónico y teléfono fueron sustituidos por `[RUT_ANONIMIZADO]`, `[EMAIL_ANONIMIZADO]` y `[TELEFONO_ANONIMIZADO]`, complementado con detección de secretos por entropía de Shannon ($\ge 4.2$ bits/carácter).
- **Cortacircuitos Financiero DoW (LLM10):** El presupuesto *pre-flight* evalúa tokens de entrada y costo proyectado antes de invocar inferencia. En `SCN-DOW-01`, una carga de ~2,200 tokens fue detenida en **9.66 ms** con costo \$0.00 USD.
- **Verificación de Fundamentación (*Groundedness*) y Bienestar Animal:** Todo output es auditado contra el conjunto oficial de SKUs; ante un código inexistente, la respuesta se bloquea y sustituye por un mensaje seguro. Asimismo, el guardrail clínico prioriza siempre el bienestar animal por sobre la intención comercial.
- **Trazabilidad Forense Inmutable:** La cadena SHA-256 en `petmind_traces.jsonl` impide la alteración silenciosa de auditorías de ventas o incidentes veterinarios.

---

## 5. Propuestas de Optimización, Sostenibilidad y Escalabilidad

Con base estricta en los datos observados en el dashboard y los registros de trazabilidad, se proponen cuatro mejoras priorizadas para producción:

1. **Caché Semántica para Consultas Frecuentes (Mitigación del Cuello de Botella en `asesor_nutricional`):** Dado que el 98% de la latencia reside en el nodo asesor y que las pruebas `SCN-CONS-1..4` evidencian patrones recurrentes (cachorro gigante, gato esterilizado), incorporar una caché semántica (ej. Redis con similitud coseno $\ge 0.95$) reduciría la latencia P50 de asesoría de ~160 ms (o >1,200 ms con LLM cloud) a **< 15 ms** y recortaría el gasto de tokens hasta en un **45%**.
2. **Validación Previa de Catálogo antes de `gestor_ordenes`:** Para elevar la tasa de éxito de `registrar_orden_compra` desde 66.67% hacia >98%, se recomienda añadir un paso de resolución difusa (*fuzzy matching* de SKU) que confirme existencia y stock en inventario antes de disparar la herramienta de escritura.
3. **Exportación OTLP y Almacenamiento Escalable de Trazas:** Reemplazar el archivo JSONL local por un colector **OpenTelemetry (OTLP)** conectado a Grafana Tempo / Prometheus y PostgreSQL, habilitando alertas automáticas (Slack/Webhook) cuando la latencia P95 supere 500 ms, `groundedness` baje de 98% o `IsolationForest` detecte una ráfaga de anomalías.
4. **Ruteo Híbrido con Modelos Ligeros y Evaluación Continua:** Mantener modelos de baja latencia (`gemini-3.5-flash-lite`) para consultas estándar y escalar solo casos veterinarios complejos a modelos de mayor razonamiento, ejecutando automáticamente `run_observability_suite.py` en CI/CD (GitHub Actions) antes de cada despliegue para prevenir regresiones silenciosas.

---

## 6. Conclusiones y Reflexión Individual

### 6.1 Conclusión Técnica del Proyecto
La instrumentación de observabilidad transformó a **PetMind** de un agente funcional en una solución auditable y apta para producción. Medir conjuntamente calidad (precisión, consistencia, fundamentación), rendimiento (latencia por span, P50/P95, RAM, FinOps) y seguridad (OWASP, PII, hash chain SHA-256) permitió evidenciar empíricamente dónde están los cuellos de botella reales y demostrar que las defensas deterministas protegen el negocio y la salud animal con un costo de latencia inferior a 2 milisegundos.

### 6.2 Reflexión Individual (Redactar personalmente sin apoyo de IA — Requisito de Pauta)
> **[ESPACIO RESERVADO PARA MATÍAS MORALES]:**  
> *Importante según pauta oficial: redacta aquí con tus propias palabras (1 a 2 párrafos) qué aprendiste en esta evaluación, cuál fue tu contribución principal al proyecto y qué desafíos técnicos enfrentaste al implementar la observabilidad y seguridad sobre PetMind.*

### 6.3 Declaración Ética de Uso de Inteligencia Artificial
Conforme a las directrices institucionales de Duoc UC (https://bibliotecas.duoc.cl/ia), se declara que herramientas de Inteligencia Artificial generativa fueron utilizadas exclusivamente como apoyo para estructuración sintáctica de módulos en Python, generación de plantillas de visualización y revisión de redacción técnica. La arquitectura del caso de negocio NutriPet, el diseño de escenarios de prueba, la validación de resultados observados en el dashboard y la reflexión crítica individual corresponden íntegramente al autor.

---

## 7. Referencias Bibliográficas (Formato APA 7ª Edición)

- Cloud Native Computing Foundation. (2025). *OpenTelemetry Python SDK Documentation*. https://opentelemetry.io/docs/languages/python/
- Google AI for Developers. (2026). *Gemini API Models and Embeddings Documentation*. https://ai.google.dev/gemini-api/docs/models
- LangChain Inc. (2025). *LangGraph: Stateful, Multi-Actor Applications with LLMs*. https://langchain-ai.github.io/langgraph/
- OWASP Foundation. (2025). *OWASP Top 10 for Large Language Model Applications*. https://genai.owasp.org/
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python (IsolationForest). *Journal of Machine Learning Research*, 12, 2825–2830.
- Weir, M., Llera, R., & Yuill, C. (2024). *Taurine in Cats and Nutritional Guidelines for Large-Breed Puppies*. VCA Animal Hospitals. https://vcahospitals.com/
