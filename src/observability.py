"""Motor de Observabilidad, Trazabilidad Distribuida y Auditoría Forense para PetMind.

Implementa:
- OpenTelemetry SDK para spans distribuidos en memoria y exportación estructurada.
- Árbol de Spans (`SpanRecord`) por nodo del StateGraph (planificador, guardrail, asesor, ordenes, firewall).
- Registro de eventos discretos JSONL con cadena de hashes SHA-256 (append-only hash chain).
- Telemetría de recursos del sistema (RAM RSS en MB, % CPU con psutil).
- Contabilidad FinOps (tokens de entrada/salida, throughput tokens/s y costo acumulado en USD).
- Análisis de anomalías mediante IsolationForest sobre latencia, tokens y memoria.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from pydantic import BaseModel, Field


GENESIS_HASH = "0" * 64


# =====================================================================
# 1. ESQUEMAS DE TELEMETRÍA Y AUDITORÍA FORENSE
# =====================================================================

class SpanRecord(BaseModel):
    span_id: str
    trace_id: str
    parent_span_id: Optional[str] = None
    node_name: str
    status: str = "OK"
    start_ts: str
    end_ts: str
    duration_ms: float
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    attributes: Dict[str, Any] = Field(default_factory=dict)


class ToolGovernanceMetric(BaseModel):
    tool_name: str
    invocations: int = 0
    successes: int = 0
    failures: int = 0

    @property
    def success_rate(self) -> float:
        return round((self.successes / self.invocations) * 100.0, 2) if self.invocations else 100.0


class TraceRecord(BaseModel):
    """Registro consolidado por ejecución de PetMind (persistido en JSONL)."""

    trace_id: str
    timestamp_utc: str
    scenario_id: str
    scenario_category: str
    execution_mode: str  # "gemini_live" | "local_deterministic"
    prompt_sanitized: str
    expected_intent: Optional[str] = None
    detected_intent: str
    expected_sku: Optional[str] = None
    cited_skus: List[str] = Field(default_factory=list)
    hallucinated_skus: List[str] = Field(default_factory=list)

    # Métricas de calidad / precisión (IE1)
    intent_correct: Optional[bool] = None
    sku_correct: Optional[bool] = None
    is_grounded: bool = True
    silent_failure: bool = False
    silent_failure_reasons: List[str] = Field(default_factory=list)
    error_occurred: bool = False
    error_message: Optional[str] = None

    # Métricas de seguridad y privacidad (IE8)
    security_blocked: bool = False
    injection_flags: List[str] = Field(default_factory=list)
    pii_redacted: List[str] = Field(default_factory=list)
    budget_blocked: bool = False

    # Métricas de rendimiento, latencia y recursos (IE2)
    total_latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: float = 0.0
    estimated_cost_usd: float = 0.0
    peak_memory_mb: float = 0.0
    avg_cpu_percent: float = 0.0

    # Trazabilidad de nodos (IE3)
    node_path: List[str] = Field(default_factory=list)
    spans: List[SpanRecord] = Field(default_factory=list)
    final_response: str = ""

    # Integridad forense inmutable (SHA-256 hash chain)
    prev_hash: str = GENESIS_HASH
    record_hash: str = ""


# =====================================================================
# 2. GESTOR DE OBSERVABILIDAD OPENTELEMETRY + LOGGING INMUTABLE
# =====================================================================

class PetMindObservabilityManager:
    """Administra trazas OpenTelemetry, spans, métricas de recursos y logs JSONL encadenados."""

    PRICE_INPUT_PER_1M = 0.075   # USD / 1M tokens (Gemini Flash-Lite tier)
    PRICE_OUTPUT_PER_1M = 0.30   # USD / 1M tokens

    def __init__(self, log_file: str | Path = "logs/petmind_traces.jsonl") -> None:
        self.log_path = Path(log_file)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.process = psutil.Process(os.getpid())
        self.tool_metrics: Dict[str, ToolGovernanceMetric] = {}
        self.last_hash = self._load_last_hash()

        # Configuración segura de OpenTelemetry TracerProvider
        if not isinstance(trace.get_tracer_provider(), TracerProvider):
            resource = Resource.create({"service.name": "petmind-agent", "service.version": "3.0.0"})
            trace.set_tracer_provider(TracerProvider(resource=resource))
        self.tracer = trace.get_tracer("petmind.observability")

    def _load_last_hash(self) -> str:
        if not self.log_path.exists():
            return GENESIS_HASH
        last = GENESIS_HASH
        try:
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        last = obj.get("record_hash", last)
        except Exception:
            return GENESIS_HASH
        return last

    def reset_logs(self) -> None:
        """Limpia el archivo de logs antes de una corrida limpia de benchmarks."""
        if self.log_path.exists():
            self.log_path.unlink()
        self.last_hash = GENESIS_HASH
        self.tool_metrics.clear()

    def sample_resources(self) -> Tuple[float, float]:
        """Retorna (cpu_percent, memory_rss_mb) del proceso actual."""
        mem_mb = round(self.process.memory_info().rss / (1024 * 1024), 2)
        cpu_pct = round(psutil.cpu_percent(interval=None), 2)
        return cpu_pct, mem_mb

    def start_span(
        self,
        trace_id: str,
        node_name: str,
        parent_span_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "span_id": uuid.uuid4().hex[:12],
            "trace_id": trace_id,
            "parent_span_id": parent_span_id,
            "node_name": node_name,
            "start_perf": time.perf_counter(),
            "start_ts": datetime.now(timezone.utc).isoformat(),
            "otel_span": self.tracer.start_span(node_name),
        }

    def end_span(
        self,
        handle: Dict[str, Any],
        status: str = "OK",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> SpanRecord:
        duration_ms = round((time.perf_counter() - handle["start_perf"]) * 1000.0, 2)
        cpu_pct, mem_mb = self.sample_resources()
        attrs = attributes or {}

        otel_span = handle["otel_span"]
        for k, v in attrs.items():
            otel_span.set_attribute(k, str(v))
        otel_span.set_attribute("petmind.status", status)
        otel_span.set_attribute("petmind.duration_ms", duration_ms)
        otel_span.end()

        return SpanRecord(
            span_id=handle["span_id"],
            trace_id=handle["trace_id"],
            parent_span_id=handle["parent_span_id"],
            node_name=handle["node_name"],
            status=status,
            start_ts=handle["start_ts"],
            end_ts=datetime.now(timezone.utc).isoformat(),
            duration_ms=duration_ms,
            cpu_percent=cpu_pct,
            memory_mb=mem_mb,
            attributes=attrs,
        )

    def record_tool_outcome(self, tool_name: str, success: bool) -> None:
        if tool_name not in self.tool_metrics:
            self.tool_metrics[tool_name] = ToolGovernanceMetric(tool_name=tool_name)
        m = self.tool_metrics[tool_name]
        m.invocations += 1
        if success:
            m.successes += 1
        else:
            m.failures += 1

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        cost = (
            (input_tokens / 1_000_000) * self.PRICE_INPUT_PER_1M
            + (output_tokens / 1_000_000) * self.PRICE_OUTPUT_PER_1M
        )
        return round(cost, 6)

    @staticmethod
    def compute_hash(payload_dict: Dict[str, Any]) -> str:
        canonical = json.dumps(payload_dict, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def persist_trace(self, record: TraceRecord) -> TraceRecord:
        """Encadena criptográficamente el registro con el hash previo y escribe en JSONL."""
        record.prev_hash = self.last_hash
        body = record.model_dump()
        body.pop("record_hash", None)
        record.record_hash = self.compute_hash(body)
        self.last_hash = record.record_hash

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")
        return record


# =====================================================================
# 3. AUDITORÍA FORENSE Y DETECCIÓN DE ANOMALÍAS (ISOLATION FOREST)
# =====================================================================

def verify_hash_chain(log_file: str | Path) -> Tuple[bool, int, Optional[int]]:
    """Verifica que ningún registro del log JSONL haya sido manipulado (anti-tampering)."""
    path = Path(log_file)
    if not path.exists():
        return True, 0, None

    expected_prev = GENESIS_HASH
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            count += 1
            obj = json.loads(line)
            if obj.get("prev_hash") != expected_prev:
                return False, count, idx
            stored_hash = obj.pop("record_hash", "")
            recomputed = PetMindObservabilityManager.compute_hash(obj)
            if stored_hash != recomputed:
                return False, count, idx
            expected_prev = stored_hash
    return True, count, None


def detect_anomalies_in_traces(traces: List[Dict[str, Any]]) -> List[bool]:
    """Ejecuta IsolationForest sobre (latencia, tokens, memoria) para marcar ejecuciones anómalas."""
    if len(traces) < 5:
        return [False] * len(traces)

    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    features = np.array(
        [
            [
                float(t.get("total_latency_ms", 0.0)),
                float(t.get("total_tokens", 0)),
                float(t.get("peak_memory_mb", 0.0)),
            ]
            for t in traces
        ]
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = IsolationForest(contamination=0.12, random_state=42)
    preds = model.fit_predict(scaled)
    return [bool(p == -1) for p in preds]
