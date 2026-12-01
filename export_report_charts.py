"""Genera gráficos de alta resolución (PNG) a partir de logs/petmind_traces.jsonl
para incrustar en el Informe Técnico EP3 (Word/PDF) y en la presentación.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.observability import detect_anomalies_in_traces


OUT_DIR = Path("docs/charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_traces() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path("logs/petmind_traces.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    traces = load_traces()
    df = pd.DataFrame(traces)
    df["anomaly_ml"] = detect_anomalies_in_traces(traces)
    df["estado"] = np.select(
        [df["security_blocked"], df["budget_blocked"], df["silent_failure"], df["error_occurred"]],
        ["Bloqueo OWASP", "Bloqueo FinOps DoW", "Fallo Silencioso", "Error Controlado"],
        default="Nominal OK",
    )

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Gráfico de Latencia Total por Escenario + P50 / P95
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=180)
    color_map = {
        "Nominal OK": "#1F8A70",
        "Bloqueo OWASP": "#C0392B",
        "Bloqueo FinOps DoW": "#D68910",
        "Fallo Silencioso": "#7D3C98",
        "Error Controlado": "#E67E22",
    }
    colors = [color_map[s] for s in df["estado"]]
    ax.bar(df["scenario_id"], df["total_latency_ms"], color=colors, edgecolor="#0B3954", linewidth=0.5)
    p50 = float(np.percentile(df["total_latency_ms"], 50))
    p95 = float(np.percentile(df["total_latency_ms"], 95))
    ax.axhline(p50, color="#0B3954", linestyle=":", linewidth=1.3, label=f"Mediana P50 ({p50:.1f} ms)")
    ax.axhline(p95, color="#C0392B", linestyle="--", linewidth=1.5, label=f"Percentil P95 ({p95:.1f} ms)")
    ax.set_title("PetMind EP3 — Latencia Total por Escenario y Clasificación de Ejecución", fontsize=12, fontweight="bold", color="#03162A")
    ax.set_ylabel("Latencia Total (ms)")
    ax.set_xlabel("Escenario de Prueba")
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    # Leyenda de estados
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=lbl) for lbl, c in color_map.items()]
    lines, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + lines, loc="upper left", fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_latencia_por_escenario.png")
    plt.close(fig)

    # 2. Cuello de Botella: Latencia Promedio por Nodo LangGraph
    span_rows = [
        {"node_name": sp["node_name"], "duration_ms": sp["duration_ms"]}
        for row in traces
        for sp in row.get("spans", [])
    ]
    df_spans = pd.DataFrame(span_rows)
    node_agg = df_spans.groupby("node_name", as_index=False)["duration_ms"].mean().sort_values("duration_ms")

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=180)
    bars = ax.barh(node_agg["node_name"], node_agg["duration_ms"], color="#0B3954", edgecolor="#1F8A70")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 2.5, bar.get_y() + bar.get_height() / 2, f"{w:.2f} ms", va="center", fontsize=9, fontweight="bold")
    ax.set_title("Análisis de Cuellos de Botella — Latencia Promedio por Nodo (Spans OpenTelemetry)", fontsize=11.5, fontweight="bold", color="#03162A")
    ax.set_xlabel("Duración Promedio (ms)")
    ax.set_xlim(0, node_agg["duration_ms"].max() * 1.18)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_latencia_por_nodo.png")
    plt.close(fig)

    # 3. Detección ML de Anomalías (IsolationForest: Latencia vs Tokens + Memoria)
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=180)
    norm = df[~df["anomaly_ml"]]
    anom = df[df["anomaly_ml"]]
    ax.scatter(norm["total_tokens"], norm["total_latency_ms"], s=norm["peak_memory_mb"] * 0.65, c="#1F8A70", alpha=0.82, edgecolors="#03162A", label="Ejecución Normal")
    ax.scatter(anom["total_tokens"], anom["total_latency_ms"], s=anom["peak_memory_mb"] * 0.9, c="#C0392B", marker="X", edgecolors="black", label="Anomalía ML (IsolationForest)")
    for _, row in anom.iterrows():
        ax.annotate(row["scenario_id"], (row["total_tokens"], row["total_latency_ms"]), textcoords="offset points", xytext=(7, 5), fontsize=8.5, fontweight="bold", color="#922B21")
    ax.set_title("Detección No Supervisada de Anomalías (IsolationForest: Latencia vs. Tokens)", fontsize=11.5, fontweight="bold", color="#03162A")
    ax.set_xlabel("Consumo Total de Tokens")
    ax.set_ylabel("Latencia Total (ms)")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_anomalias_isolation_forest.png")
    plt.close(fig)

    # 4. Panel Consolidado de Calidad, Gobernanza de Herramientas y Seguridad
    summary = json.loads(Path("logs/summary_metrics.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=180)

    kpis = {
        "Precisión\nIntención": summary["intent_accuracy_pct"],
        "Precisión\nSKU/RAG": summary["sku_accuracy_pct"],
        "Consistencia\n(4x)": summary["consistency_pct"],
        "Groundedness": summary["groundedness_rate_pct"],
    }
    bars1 = ax1.bar(list(kpis.keys()), list(kpis.values()), color=["#0B3954", "#1F8A70", "#2E86C1", "#28B463"])
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Porcentaje (%)")
    ax1.set_title("Métricas de Calidad y Confiabilidad (IE1)", fontsize=11, fontweight="bold", color="#03162A")
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")

    sec_events = {
        "Bloqueos\nOWASP": summary["security_blocks_count"],
        "Bloqueos\nFinOps DoW": summary["budget_blocks_count"],
        "Redacciones\nPII": summary["pii_redactions_count"],
        "Fallos en\nSilencio": summary["silent_failure_count"],
        "Anomalías\nML": summary["anomalies_detected_ml"],
    }
    bars2 = ax2.bar(list(sec_events.keys()), list(sec_events.values()), color=["#C0392B", "#D68910", "#2980B9", "#7D3C98", "#E67E22"])
    ax2.set_ylim(0, max(sec_events.values()) + 1.5)
    ax2.set_ylabel("Cantidad de Eventos")
    ax2.set_title("Eventos de Seguridad, Privacidad y Anomalías (IE3/IE8)", fontsize=11, fontweight="bold", color="#03162A")
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{int(b.get_height())}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_kpis_calidad_y_seguridad.png")
    plt.close(fig)

    print(f"[OK] 4 gráficos exportados en {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
