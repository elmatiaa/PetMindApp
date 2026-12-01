# PetMind: Sistema Agéntico Nutricional Veterinario con Observabilidad y Seguridad Productiva

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Framework: LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Observability: OpenTelemetry](https://img.shields.io/badge/Observability-OpenTelemetry-425CC7.svg)](https://opentelemetry.io/)
[![Dashboard: Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Model: Gemini 3.5 Flash-Lite](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash--Lite-4285F4.svg)](https://ai.google.dev/)

**Asignatura:** Ingeniería de Soluciones con IA (ISY1010 / ISY0101)  
**Organización:** NutriPet  
**Estudiante:** Matías Morales  

---

## 1. Resumen Ejecutivo

**PetMind** es un sistema agéntico conversacional, clínico y transaccional construido sobre **LangGraph** para asistir la operación en mesón de **NutriPet**. En su evolución hacia producción (**EP3 — Implementación de Observabilidad**), el agente integra:

1. **Observabilidad y Trazabilidad Distribuida:** Instrumentación de spans por nodo con **OpenTelemetry SDK**, monitoreo de CPU/RAM (`psutil`), contabilidad FinOps (tokens y costo USD) y detección no supervisada de anomalías con `IsolationForest`.
2. **Protocolos de Seguridad y Uso Responsable (OWASP Top 10 LLM):** Firewall de entrada determinista (sanitización Unicode NFKC, anti-Prompt Injection, anonimización automática de PII —RUT, email, teléfono— y cortacircuitos *Denial of Wallet*) + Auditor de salida (anti-XSS, verificación de fundamentación/*Groundedness* y detección de fallos en silencio).
3. **Auditoría Forense Inmutable:** Registro de eventos discretos en `logs/petmind_traces.jsonl` protegidos mediante una cadena criptográfica **SHA-256** (`append-only hash chain`).
4. **Dashboard Interactivo de Monitoreo:** Aplicación web en **Streamlit + Plotly** (`dashboard.py`) con KPIs de calidad, cuellos de botella por nodo, anomalías ML, bitácora de seguridad y consola en vivo.

---

## 2. Arquitectura Observable y Orquestación (LangGraph)

```mermaid
flowchart TD
    Start([Mensaje del Tutor]) --> FW["Nodo firewall_entrada<br/>OWASP LLM01 / Redacción PII / Budget DoW"]
    FW -->|Bloqueado| Aud["Nodo auditor_salida<br/>Groundedness / Anti-XSS / SHA-256"]
    FW -->|Autorizado| Plan["Nodo planificador<br/>Clasificación de Intención"]

    Plan -->|evaluar_seguridad| Guard["Nodo guardrail_clinico<br/>Tool: validar_seguridad_nutricional"]
    Plan -->|asesoria| Ases["Nodo asesor_nutricional<br/>Tool: consultar_catalogo_nutripet (FAISS + LLM)"]
    Plan -->|compra| Ord["Nodo gestor_ordenes<br/>Tool: registrar_orden_compra (UUID + SKU)"]

    Guard --> Aud
    Ases --> Aud
    Ord --> Aud
    Aud --> Logs[("logs/petmind_traces.jsonl<br/>Spans OTel + Hash Chain SHA-256")]
    Logs --> Dash["Dashboard Streamlit + Plotly"]
```

---

## 3. Métricas Observadas (Batería de 22 Escenarios con Variabilidad)

| Métrica | Resultado | Detalle |
| :--- | :---: | :--- |
| Precisión de Enrutamiento | **100.0%** | 22/22 escenarios clasificados correctamente |
| Precisión SKU / RAG | **93.33%** | 14/15 (desviación única en *chaos test* de alucinación contenida) |
| Consistencia (4x consulta idéntica) | **100.0%** | 4/4 resultados idénticos (`NP-DOG-001`) |
| Tasa de Fundamentación (*Groundedness*) | **95.45%** | Alucinación de SKU inexistente interceptada en `auditor_salida` |
| Latencia P50 / P95 / Máx | **144.8 / 190.5 / 1,110.5 ms** | Cuello de botella localizado en `asesor_nutricional` (215.4 ms prom.) |
| RAM Pico / Costo FinOps | **198.41 MB / \$0.000597 USD** | 4,007 tokens totales, 3.10% CPU promedio |
| Seguridad y Trazabilidad | **2 OWASP / 1 DoW / 1 PII** | Cadena SHA-256 100% íntegra (22/22 bloques), 3 anomalías ML detectadas |

![Dashboard PetMind EP3](docs/charts/05_dashboard_streamlit.png)

---

## 4. Estructura del Repositorio

```text
PetMind/
├── src/
│   ├── __init__.py
│   ├── security_layer.py                  # Firewall OWASP, PII, FinOps DoW, Groundedness
│   ├── observability.py                   # OpenTelemetry, Spans, SHA-256 chain, IsolationForest
│   └── petmind_agent.py                   # StateGraph observable de PetMind (Gemini / Local)
├── run_observability_suite.py             # Batería de 22 escenarios de variabilidad y caos
├── dashboard.py                           # Dashboard interactivo en Streamlit + Plotly
├── export_report_charts.py                # Exportador de gráficos PNG para el informe
├── data/
│   ├── catalogo_nutripet.json             # Catálogo oficial con análisis garantizado
│   └── guias_clinicas.json                # Protocolos veterinarios VCA Animal Hospitals
├── logs/
│   ├── petmind_traces.jsonl               # Trazas inmutables con cadena criptográfica SHA-256
│   ├── summary_metrics.json               # Resumen consolidado de KPIs
│   └── ordenes_auditadas.json             # Registro transaccional de órdenes de compra
├── docs/
│   ├── informe_tecnico_EP3.md             # Informe técnico EP3 (Markdown)
│   ├── Informe_Tecnico_EP3_PetMind.docx   # Informe técnico EP3 (Word listo para entrega)
│   ├── informe_tecnico_EP2.md             # Informe técnico EP2
│   └── charts/                            # Capturas y gráficos del dashboard
├── PetMind_Agente_NutriPet_ISY0101.ipynb  # Notebook principal de ejecución en Google Colab
└── requirements.txt                       # Dependencias del proyecto
```

---

## 5. Instrucciones de Ejecución y Validación

### 5.1 Instalación Local
```bash
git clone https://github.com/elmatiaa/PetMindApp.git
cd PetMindApp
python -m venv venv
# Windows PowerShell: .\venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 5.2 Ejecutar Batería de Observabilidad y Generar Logs
El sistema soporta ejecución **en vivo con Google Gemini** (si se configura `GOOGLE_API_KEY`) o en **modo local determinista** (FAISS + TF-IDF) sin requerir credenciales externas:

```bash
# Opcional: configurar clave real de Gemini
# PowerShell: $env:GOOGLE_API_KEY="tu-api-key"
# Bash: export GOOGLE_API_KEY="tu-api-key"

# 1. Ejecutar los 22 escenarios y generar logs encadenados SHA-256
python run_observability_suite.py

# 2. Exportar gráficos de análisis para documentación
python export_report_charts.py
```

### 5.3 Iniciar el Dashboard Interactivo de Monitoreo
```bash
streamlit run dashboard.py
```
Luego abre `http://localhost:8501` en tu navegador para explorar métricas, cuellos de botella por nodo, anomalías ML, auditoría SHA-256 y probar consultas en vivo.

### 5.4 Ejecución del Notebook en Google Colab
1. Abre [Google Colab](https://colab.research.google.com/) y carga `PetMind_Agente_NutriPet_ISY0101.ipynb` desde GitHub (`elmatiaa/PetMindApp`).
2. Agrega `GOOGLE_API_KEY` en **Secrets** de Colab.
3. Ejecuta **Entorno de ejecución > Ejecutar todas las celdas**.
