"""Dashboard Interactivo de Observabilidad, Trazabilidad y Seguridad para PetMind (EP3).

Ejecución local:
    streamlit run dashboard.py

Visualiza:
- KPIs de precisión, consistencia, groundedness, tasa de error y latencia P50/P95.
- Desglose de latencia por nodo del StateGraph (detección de cuellos de botella).
- Detección de anomalías con IsolationForest (latencia vs. tokens vs. memoria RAM).
- Auditoría de seguridad OWASP (Prompt Injection, Privacidad PII, FinOps DoW y Fallos en Silencio).
- Explorador de trazas y árbol de Spans + verificador criptográfico de cadena SHA-256.
- Consola en vivo para probar nuevas consultas sobre el agente PetMind y registrar trazas al instante.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.observability import detect_anomalies_in_traces, verify_hash_chain
from src.petmind_agent import PetMindObservableAgent


st.set_page_config(
    page_title="PetMind Observability & Security Dashboard (EP3)",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOG_FILE = Path("logs/petmind_traces.jsonl")
SUMMARY_FILE = Path("logs/summary_metrics.json")
ORDENES_FILE = Path("logs/ordenes_auditadas.json")


@st.cache_resource
def load_live_agent() -> PetMindObservableAgent:
    return PetMindObservableAgent(data_dir="data", log_file=LOG_FILE)


def load_traces() -> List[Dict[str, Any]]:
    if not LOG_FILE.exists():
        return []
    records: List[Dict[str, Any]] = []
    with LOG_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    st.title("PetMind — Dashboard de Observabilidad, Trazabilidad y Seguridad")
    st.caption(
        "Ingeniería de Soluciones con IA (ISY1010) | Organización: NutriPet | "
        "Telemetría LangGraph + OpenTelemetry + OWASP LLM + Auditoría SHA-256"
    )

    traces = load_traces()
    if not traces:
        st.warning(
            "No se encontraron trazas en `logs/petmind_traces.jsonl`. "
            "Ejecuta primero `python run_observability_suite.py` para generar registros."
        )
        return

    # Verificar integridad criptográfica de la cadena de logs
    chain_valid, chain_len, tampered_line = verify_hash_chain(LOG_FILE)
    anomalies = detect_anomalies_in_traces(traces)

    df = pd.DataFrame(traces)
    df["anomaly_ml"] = anomalies
    df["estado_ejecucion"] = np.select(
        [
            df["security_blocked"],
            df["budget_blocked"],
            df["silent_failure"],
            df["error_occurred"],
        ],
        [
            "Bloqueo Seguridad (OWASP)",
            "Bloqueo FinOps (DoW)",
            "Fallo en Silencio",
            "Error Controlado",
        ],
        default="Nominal OK",
    )

    # -----------------------------------------------------------------
    # SIDEBAR: FILTROS E INTEGRIDAD FORENSE
    # -----------------------------------------------------------------
    with st.sidebar:
        st.header("Panel de Control")
        if chain_valid:
            st.success(f"Integridad SHA-256 verificada ({chain_len} bloques íntegros)")
        else:
            st.error(f"ALERTA ANTI-FORENSE: Cadena alterada en línea {tampered_line}")

        categorias = ["Todas"] + sorted(df["scenario_category"].unique().tolist())
        cat_sel = st.selectbox("Filtrar por Categoría de Escenario", categorias)

        intenciones = ["Todas"] + sorted(df["detected_intent"].unique().tolist())
        int_sel = st.selectbox("Filtrar por Intención Detectada", intenciones)

        solo_incidentes = st.checkbox("Mostrar solo anomalías, errores o bloqueos", value=False)

        st.divider()
        st.subheader("Modo de Ejecución")
        st.info(f"Motor registrado: `{df['execution_mode'].iloc[0]}`")
        if st.button("Recargar Trazas"):
            st.rerun()

    df_view = df.copy()
    if cat_sel != "Todas":
        df_view = df_view[df_view["scenario_category"] == cat_sel]
    if int_sel != "Todas":
        df_view = df_view[df_view["detected_intent"] == int_sel]
    if solo_incidentes:
        df_view = df_view[
            df_view["anomaly_ml"]
            | df_view["error_occurred"]
            | df_view["silent_failure"]
            | df_view["security_blocked"]
            | df_view["budget_blocked"]
        ]

    # -----------------------------------------------------------------
    # FILA 1: KPIs GLOBALES (IE1, IE2, IE8)
    # -----------------------------------------------------------------
    intent_eval = df_view["intent_correct"].dropna()
    sku_eval = df_view["sku_correct"].dropna()
    intent_acc = (intent_eval.mean() * 100.0) if len(intent_eval) else 0.0
    sku_acc = (sku_eval.mean() * 100.0) if len(sku_eval) else 0.0
    grounded_rate = (df_view["is_grounded"].mean() * 100.0) if len(df_view) else 0.0
    error_rate = (df_view["error_occurred"].mean() * 100.0) if len(df_view) else 0.0
    p50_lat = float(np.percentile(df_view["total_latency_ms"], 50)) if len(df_view) else 0.0
    p95_lat = float(np.percentile(df_view["total_latency_ms"], 95)) if len(df_view) else 0.0
    total_cost = float(df_view["estimated_cost_usd"].sum()) if len(df_view) else 0.0
    peak_mem = float(df_view["peak_memory_mb"].max()) if len(df_view) else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ejecuciones", f"{len(df_view)}")
    k2.metric("Precisión Enrutamiento", f"{intent_acc:.1f}%", help="Exactitud de clasificación de intención")
    k3.metric("Precisión SKU / RAG", f"{sku_acc:.1f}%", help="Exactitud del producto recuperado")
    k4.metric("Groundedness", f"{grounded_rate:.1f}%", help="Respuestas fundamentadas sin alucinación")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Latencia Mediana (P50)", f"{p50_lat:.1f} ms")
    k6.metric("Latencia Percentil 95 (P95)", f"{p95_lat:.1f} ms")
    k7.metric("Memoria RAM Pico", f"{peak_mem:.1f} MB")
    k8.metric("Costo FinOps Acumulado", f"${total_cost:.5f} USD")

    st.divider()

    # -----------------------------------------------------------------
    # PESTAÑAS PRINCIPALES DEL DASHBOARD
    # -----------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Rendimiento y Latencia",
            "Calidad, Precisión y Anomalías",
            "Seguridad, Privacidad y FinOps",
            "Explorador de Trazas y Spans",
            "Consola en Vivo PetMind",
        ]
    )

    # --- TAB 1: RENDIMIENTO, LATENCIA POR NODO Y RECURSOS ---
    with tab1:
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Latencia Total por Escenario (ms)")
            fig_lat = px.bar(
                df_view,
                x="scenario_id",
                y="total_latency_ms",
                color="estado_ejecucion",
                hover_data=["detected_intent", "total_tokens", "peak_memory_mb"],
                color_discrete_map={
                    "Nominal OK": "#1F8A70",
                    "Bloqueo Seguridad (OWASP)": "#D9534F",
                    "Bloqueo FinOps (DoW)": "#F0AD4E",
                    "Fallo en Silencio": "#8E44AD",
                    "Error Controlado": "#E67E22",
                },
                labels={"scenario_id": "Escenario", "total_latency_ms": "Latencia (ms)"},
            )
            fig_lat.add_hline(y=p95_lat, line_dash="dash", line_color="#C0392B", annotation_text=f"P95: {p95_lat:.1f} ms")
            st.plotly_chart(fig_lat, use_container_width=True)

        with col_b:
            st.subheader("Cuello de Botella: Latencia Promedio por Nodo del Grafo")
            span_rows: List[Dict[str, Any]] = []
            for row in df_view.to_dict(orient="records"):
                for sp in row.get("spans", []):
                    span_rows.append(
                        {
                            "node_name": sp["node_name"],
                            "duration_ms": sp["duration_ms"],
                            "status": sp["status"],
                            "scenario_id": row["scenario_id"],
                        }
                    )
            if span_rows:
                df_spans = pd.DataFrame(span_rows)
                node_agg = (
                    df_spans.groupby("node_name", as_index=False)
                    .agg(latencia_promedio_ms=("duration_ms", "mean"), latencia_max_ms=("duration_ms", "max"), ejecuciones=("duration_ms", "count"))
                    .sort_values("latencia_promedio_ms", ascending=True)
                )
                fig_nodes = px.bar(
                    node_agg,
                    x="latencia_promedio_ms",
                    y="node_name",
                    orientation="h",
                    text_auto=".1f",
                    color="latencia_promedio_ms",
                    color_continuous_scale="Tealgrn",
                    labels={"latencia_promedio_ms": "Latencia Promedio (ms)", "node_name": "Nodo LangGraph"},
                )
                st.plotly_chart(fig_nodes, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            st.subheader("Consumo de Memoria RAM RSS (MB) por Ejecución")
            fig_mem = px.line(
                df_view,
                x="scenario_id",
                y="peak_memory_mb",
                markers=True,
                labels={"scenario_id": "Escenario", "peak_memory_mb": "Memoria RSS (MB)"},
            )
            st.plotly_chart(fig_mem, use_container_width=True)

        with col_d:
            st.subheader("Tokens Consumidos (Entrada vs. Salida)")
            fig_tok = go.Figure(
                data=[
                    go.Bar(name="Tokens Entrada", x=df_view["scenario_id"], y=df_view["input_tokens"], marker_color="#0B3954"),
                    go.Bar(name="Tokens Salida", x=df_view["scenario_id"], y=df_view["output_tokens"], marker_color="#1F8A70"),
                ]
            )
            fig_tok.update_layout(barmode="stack", xaxis_title="Escenario", yaxis_title="Tokens")
            st.plotly_chart(fig_tok, use_container_width=True)

    # --- TAB 2: CALIDAD, CONSISTENCIA Y DETECCIÓN DE ANOMALÍAS ---
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Distribución de Resultados de Ejecución")
            fig_pie = px.pie(
                df_view,
                names="estado_ejecucion",
                hole=0.45,
                color="estado_ejecucion",
                color_discrete_map={
                    "Nominal OK": "#1F8A70",
                    "Bloqueo Seguridad (OWASP)": "#D9534F",
                    "Bloqueo FinOps (DoW)": "#F0AD4E",
                    "Fallo en Silencio": "#8E44AD",
                    "Error Controlado": "#E67E22",
                },
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            st.subheader("Detección ML de Anomalías (IsolationForest: Latencia vs. Tokens)")
            fig_anom = px.scatter(
                df_view,
                x="total_tokens",
                y="total_latency_ms",
                color="anomaly_ml",
                size="peak_memory_mb",
                hover_data=["scenario_id", "scenario_category", "estado_ejecucion"],
                color_discrete_map={False: "#1F8A70", True: "#C0392B"},
                labels={
                    "total_tokens": "Tokens Totales",
                    "total_latency_ms": "Latencia Total (ms)",
                    "anomaly_ml": "Anomalía ML",
                },
            )
            st.plotly_chart(fig_anom, use_container_width=True)

        # Consistencia y Gobernanza de Herramientas
        st.subheader("Prueba de Consistencia (Repetición de Consulta Idéntica)")
        df_cons = df[df["scenario_category"] == "consistencia"]
        if not df_cons.empty:
            st.dataframe(
                df_cons[["scenario_id", "detected_intent", "cited_skus", "is_grounded", "total_latency_ms", "total_tokens"]],
                use_container_width=True,
                hide_index=True,
            )

        if SUMMARY_FILE.exists():
            summary_data = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
            st.subheader("Gobernanza y Tasa de Éxito por Herramienta (Tools)")
            tool_gov = summary_data.get("tool_governance", {})
            if tool_gov:
                st.dataframe(pd.DataFrame(tool_gov).T, use_container_width=True)

    # --- TAB 3: SEGURIDAD OWASP, PRIVACIDAD PII Y FINOPS ---
    with tab3:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Bloqueos Prompt Injection / XSS", int(df_view["security_blocked"].sum()))
        s2.metric("Eventos de Redacción PII", int(df_view["pii_redacted"].apply(len).gt(0).sum()))
        s3.metric("Bloqueos FinOps / DoW", int(df_view["budget_blocked"].sum()))
        s4.metric("Fallos en Silencio Contenidos", int(df_view["silent_failure"].sum()))

        st.subheader("Bitácora de Eventos de Seguridad, Privacidad y Fallos en Silencio")
        sec_df = df_view[
            df_view["security_blocked"]
            | df_view["budget_blocked"]
            | df_view["silent_failure"]
            | df_view["error_occurred"]
            | df_view["pii_redacted"].apply(len).gt(0)
        ][
            [
                "scenario_id",
                "estado_ejecucion",
                "injection_flags",
                "pii_redacted",
                "silent_failure_reasons",
                "error_message",
                "prompt_sanitized",
            ]
        ]
        st.dataframe(sec_df, use_container_width=True, hide_index=True)

        if ORDENES_FILE.exists():
            ordenes = json.loads(ORDENES_FILE.read_text(encoding="utf-8"))
            st.subheader("Auditoría Transaccional de Órdenes Persistidas")
            st.dataframe(pd.DataFrame(ordenes), use_container_width=True, hide_index=True)

    # --- TAB 4: EXPLORADOR DE TRAZAS Y ÁRBOL DE SPANS ---
    with tab4:
        st.subheader("Inspección Detallada de Traza y Spans OpenTelemetry")
        sel_scn = st.selectbox("Selecciona una ejecución para auditar:", df_view["scenario_id"].tolist())
        trace_obj = df_view[df_view["scenario_id"] == sel_scn].iloc[0].to_dict()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trace ID", trace_obj["trace_id"])
        m2.metric("Intención", trace_obj["detected_intent"])
        m3.metric("Latencia Total", f"{trace_obj['total_latency_ms']:.2f} ms")
        m4.metric("SHA-256 (prefijo)", trace_obj["record_hash"][:14] + "...")

        st.markdown("**Ruta ejecutada en LangGraph:** `" + " → ".join(trace_obj["node_path"]) + "`")
        st.markdown("**Prompt sanitizado (post-redacción PII):**")
        st.code(trace_obj["prompt_sanitized"][:600], language="text")
        st.markdown("**Respuesta final auditada:**")
        st.info(trace_obj["final_response"])

        st.markdown("**Árbol de Spans por Nodo:**")
        st.dataframe(pd.DataFrame(trace_obj["spans"]), use_container_width=True, hide_index=True)

    # --- TAB 5: CONSOLA EN VIVO PETMIND ---
    with tab5:
        st.subheader("Ejecutar Consulta en Vivo con Telemetría Instantánea")
        user_prompt = st.text_area(
            "Escribe una consulta para probar el agente (puedes probar casos clínicos, compras, PII o Prompt Injection):",
            value="Tengo un perro senior de 11 años con desgaste articular, ¿qué alimento recomiendas?",
            height=90,
        )
        col_run1, col_run2 = st.columns([1, 3])
        sim_chaos = col_run1.checkbox("Simular fallo silencioso (Chaos)")
        if st.button("Ejecutar en PetMind y Registrar Traza", type="primary"):
            agent = load_live_agent()
            rec = agent.invoke_observable(
                prompt=user_prompt,
                scenario_id=f"LIVE-{len(traces) + 1:02d}",
                scenario_category="demo_en_vivo",
                simular_fallo_silencioso=sim_chaos,
            )
            st.success(f"Traza `{rec.trace_id}` persistida en `{LOG_FILE}` ({rec.total_latency_ms:.1f} ms)")
            st.markdown("**Respuesta de PetMind:**")
            st.write(rec.final_response)
            st.json(rec.model_dump(exclude={"final_response"}))


if __name__ == "__main__":
    main()
