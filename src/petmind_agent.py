"""Agente PetMind v3.0 con Observabilidad Integral, Trazabilidad y Seguridad Productiva.

Evoluciona el agente LangGraph de la EP2 incorporando:
- Carga dinámica del catálogo (data/catalogo_nutripet.json) y guías clínicas (data/guias_clinicas.json).
- Nodo de Firewall de Frontera (Sanitización Unicode, Anti-Prompt Injection, Redacción PII y Budget DoW).
- Nodos de Planificación, Guardrail Clínico, Asesor RAG y Gestor de Órdenes instrumentados con Spans.
- Nodo Auditor de Salida (Verificación de fundamentación/Groundedness, anti-XSS y detección de fallos en silencio).
- Persistencia inmutable JSONL con cadena SHA-256.
- Soporte dual: ejecución real con Google Gemini API (si existe GOOGLE_API_KEY) o motor local reproducible
  con FAISS + embeddings TF-IDF locales para benchmarks deterministas y demos sin costo.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, Type

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from src.observability import PetMindObservabilityManager, SpanRecord, TraceRecord
from src.security_layer import PetMindSecurityFirewall


# =====================================================================
# 1. EMBEDDINGS LOCALES TF-IDF (FALLBACK DETERMINISTA PARA FAISS)
# =====================================================================

class LocalTfidfEmbeddings(Embeddings):
    """Embeddings semánticos ligeros basados en TF-IDF con n-gramas para FAISS sin API externa."""

    def __init__(self, corpus_texts: List[str]) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=512)
        self.vectorizer.fit(corpus_texts)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        mat = self.vectorizer.transform(texts).toarray().astype(np.float32)
        return mat.tolist()

    def embed_query(self, text: str) -> List[float]:
        vec = self.vectorizer.transform([text]).toarray().astype(np.float32)[0]
        return vec.tolist()


# =====================================================================
# 2. ESTADO COMPARTIDO OBSERVABLE EN LANGGRAPH
# =====================================================================

class EstadoPetMindObservable(BaseModel):
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    messages: Annotated[List[BaseMessage], add_messages] = Field(default_factory=list)
    prompt_original: str = ""
    prompt_sanitizado: str = ""
    intencion_actual: str = "asesoria"
    alerta_critica: Optional[str] = None
    contexto_recuperado: str = ""
    recomendacion_final: str = ""

    # Campos de seguridad y gobernanza
    bloqueado_seguridad: bool = False
    bloqueado_presupuesto: bool = False
    injection_flags: List[str] = Field(default_factory=list)
    pii_redacted: List[str] = Field(default_factory=list)
    silent_failure: bool = False
    silent_failure_reasons: List[str] = Field(default_factory=list)
    is_grounded: bool = True
    cited_skus: List[str] = Field(default_factory=list)
    hallucinated_skus: List[str] = Field(default_factory=list)

    # Campos de telemetría
    input_tokens: int = 0
    output_tokens: int = 0
    node_path: List[str] = Field(default_factory=list)
    spans: List[SpanRecord] = Field(default_factory=list)
    error_occurred: bool = False
    error_message: Optional[str] = None

    # Bandera controlada para pruebas de inyección de fallos en silencio (Chaos Testing)
    simular_fallo_silencioso: bool = False
    simular_latencia_extra_ms: float = 0.0


# =====================================================================
# 3. ESQUEMAS Y HERRAMIENTAS TIPADAS (PYDANTIC v2)
# =====================================================================

class ConsultaCatalogoInput(BaseModel):
    query: str = Field(description="Término de búsqueda clínica o nutricional")
    k: int = Field(default=2, description="Número de productos candidatos a recuperar")


class ValidarSeguridadInput(BaseModel):
    especie: str = Field(description="Especie destino: perro o gato")
    etapa: str = Field(description="Etapa fisiológica: cachorro, adulto, senior")
    alimento_destinado: str = Field(description="Alimento o consulta a evaluar")


class RegistroOrdenInput(BaseModel):
    cliente_nombre: str = Field(description="Nombre del tutor (anonimizado si aplica)")
    sku: str = Field(description="Código SKU oficial del producto")
    cantidad: int = Field(default=1, ge=1, le=20, description="Cantidad de unidades")
    mascota_nombre: Optional[str] = Field(default="Mascota", description="Nombre de la mascota")


class ConsultarCatalogoTool(BaseTool):
    name: str = "consultar_catalogo_nutripet"
    description: str = "Consulta semántica FAISS del inventario y análisis garantizado de PetMind."
    args_schema: Type[BaseModel] = ConsultaCatalogoInput
    vectorstore: Any = None

    def _run(self, query: str, k: int = 2) -> str:
        resultados = self.vectorstore.similarity_search(query, k=k)
        if not resultados:
            return "No se encontraron productos coincidentes en el catálogo de PetMind."
        return "\n---\n".join([doc.page_content for doc in resultados])


class ValidarSeguridadNutricionalTool(BaseTool):
    name: str = "validar_seguridad_nutricional"
    description: str = "Valida contraindicaciones biológicas críticas usando protocolos VCA."
    args_schema: Type[BaseModel] = ValidarSeguridadInput
    vectorstore: Any = None

    def _run(self, especie: str, etapa: str, alimento_destinado: str) -> str:
        esp = especie.lower().strip()
        alim = alimento_destinado.lower().strip()

        if "gato" in esp and any(k in alim for k in ["perro", "canin", "sobra", "chocolate", "cebolla", "ajo"]):
            guia = self.vectorstore.similarity_search("taurina deficiencia gato", k=1)[0]
            return f"[ALERTA BIOLÓGICA CRÍTICA]: {guia.page_content} -> INCOMPATIBILIDAD VETERINARIA. RECHAZAR SOLICITUD."

        if "perro" in esp and any(k in alim for k in ["chocolate", "uva", "cebolla", "xilitol", "sobras"]):
            return (
                "[ALERTA BIOLÓGICA CRÍTICA]: Ingredientes tóxicos o sobras domésticas representan riesgo "
                "de toxicidad aguda, pancreatitis o falla renal en caninos -> INCOMPATIBILIDAD VETERINARIA. RECHAZAR SOLICITUD."
            )

        if "perro" in esp and "cachorro" in etapa.lower() and any(k in alim for k in ["gigante", "grande", "gran dan", "mastin", "adulto"]):
            guia = self.vectorstore.similarity_search("calcio fosforo cachorro gigante", k=1)[0]
            return f"[REQUISITO CLÍNICO]: {guia.page_content} -> VERIFICAR RELACIÓN Ca:P RESTRINGIDA (NP-DOG-001)."

        return "[OK] DIETA SEGURA: No se detectan contraindicaciones biológicas graves."


class RegistrarOrdenCompraTool(BaseTool):
    name: str = "registrar_orden_compra"
    description: str = "Registra una orden de compra auditable en el sistema de mesón de PetMind."
    args_schema: Type[BaseModel] = RegistroOrdenInput
    ordenes_store: List[Dict[str, Any]] = Field(default_factory=list)
    valid_skus: set = Field(default_factory=set)

    def _run(self, cliente_nombre: str, sku: str, cantidad: int = 1, mascota_nombre: str = "Mascota") -> str:
        if sku not in self.valid_skus:
            raise ValueError(f"SKU inválido o inexistente en inventario: {sku}")
        orden_id = f"ORD-{uuid.uuid4().hex[:6].upper()}"
        registro = {
            "orden_id": orden_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "cliente": cliente_nombre,
            "mascota": mascota_nombre,
            "sku": sku,
            "cantidad": cantidad,
            "estado": "CONFIRMADA_AUDITADA",
        }
        self.ordenes_store.append(registro)
        return f"[OK] ORDEN REGISTRADA EXITOSAMENTE: [ID: {orden_id}] - {cantidad}x {sku} para '{mascota_nombre}' (Tutor: {cliente_nombre})."


# =====================================================================
# 4. ENSAMBLADOR DEL AGENTE OBSERVABLE PETMIND
# =====================================================================

class PetMindObservableAgent:
    """Orquesta el StateGraph de PetMind con observabilidad, trazas y protocolos de seguridad."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        log_file: str | Path = "logs/petmind_traces.jsonl",
        force_local_mode: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.obs = PetMindObservabilityManager(log_file=log_file)
        self.ordenes_registradas: List[Dict[str, Any]] = []

        # 1. Cargar catálogo y guías clínicas desde JSON
        self.catalogo_raw = json.loads((self.data_dir / "catalogo_nutripet.json").read_text(encoding="utf-8"))
        self.guias_raw = json.loads((self.data_dir / "guias_clinicas.json").read_text(encoding="utf-8"))
        self.valid_skus = {item["sku"] for item in self.catalogo_raw}
        self.catalogo_by_sku = {item["sku"]: item for item in self.catalogo_raw}

        self.catalogo_docs = [
            Document(
                page_content=(
                    f"SKU: {p['sku']} | {p['nombre']} | Especie: {p['especie']} | Etapa: {p['etapa']} | "
                    f"Raza: {p['tamanio_raza']} | Formato: {p['formato']} | Precio: ${p['precio_clp']:,} CLP | "
                    f"Stock: {p['stock']} | Proteína: {p['proteina_pct']}% | Calcio: {p['calcio_pct']}% | "
                    f"Fósforo: {p['fosforo_pct']}% | Taurina: {p['taurina_mg_kg']} mg/kg | Descripción: {p['descripcion']}"
                ),
                metadata={"sku": p["sku"], "especie": p["especie"], "etapa": p["etapa"], "precio": p["precio_clp"]},
            )
            for p in self.catalogo_raw
        ]
        self.guias_docs = [
            Document(
                page_content=f"PROTOCOLO {g['id']} ({g['titulo']}): {g['contenido']} [Fuente: {g['fuente']}]",
                metadata={"id": g["id"], "especie": g["especie"]},
            )
            for g in self.guias_raw
        ]

        # 2. Inicializar modo de ejecución (Gemini Live vs Local Determinista)
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self.llm = None
        if api_key and not force_local_mode:
            from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

            self.execution_mode = "gemini_live"
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-3.5-flash-lite",
                temperature=0.2,
                timeout=60,
                max_retries=2,
                google_api_key=api_key,
            )
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=api_key,
            )
        else:
            self.execution_mode = "local_deterministic"
            corpus = [d.page_content for d in self.catalogo_docs + self.guias_docs]
            embeddings = LocalTfidfEmbeddings(corpus)

        # 3. Construir Memoria de Largo Plazo (FAISS Dual)
        self.vectorstore_catalogo = FAISS.from_documents(self.catalogo_docs, embeddings)
        self.vectorstore_guias = FAISS.from_documents(self.guias_docs, embeddings)

        # 4. Instanciar Firewall y Herramientas Tipadas
        self.firewall = PetMindSecurityFirewall(valid_skus=self.valid_skus)
        self.tool_consulta = ConsultarCatalogoTool(vectorstore=self.vectorstore_catalogo)
        self.tool_razonamiento = ValidarSeguridadNutricionalTool(vectorstore=self.vectorstore_guias)
        self.tool_escritura = RegistrarOrdenCompraTool(
            ordenes_store=self.ordenes_registradas,
            valid_skus=self.valid_skus,
        )

        # 5. Compilar StateGraph observable
        self.graph = self._build_graph()

    # -----------------------------------------------------------------
    # Síntesis local determinista (usada cuando no hay API Key activa)
    # -----------------------------------------------------------------
    def _synthesize_local_advice(self, query: str, retrieved_context: str) -> tuple[str, int, int]:
        """Genera recomendación clínica estructurada a partir del contexto FAISS recuperado."""
        # Simulación controlada de tiempo de inferencia ligera realista (120-260 ms)
        q_low = query.lower()
        time.sleep(0.14 + (len(query) % 7) * 0.015)

        # Selección precisa de mejor SKU candidato por coincidencia clínica + RAG
        selected_sku = None
        if "gato" in q_low or "gatito" in q_low or "felin" in q_low:
            if any(w in q_low for w in ["cachorro", "gatito", "meses", "bebe", "pequeño", "kitten"]):
                selected_sku = "NP-CAT-001"
            elif any(w in q_low for w in ["humedo", "húmedo", "pouch", "salsa", "hidrat", "salmon", "salmón", "renal"]):
                selected_sku = "NP-CAT-003"
            else:
                selected_sku = "NP-CAT-002"
        elif any(w in q_low for w in ["senior", "viejo", "mayor", "años", "renal", "geriátrico", "geriatrico", "movilidad"]):
            selected_sku = "NP-DOG-003"
        elif any(w in q_low for w in ["cachorro", "gran dan", "gigante", "articulac", "calcio", "displasia", "meses"]):
            selected_sku = "NP-DOG-001"
        elif any(w in q_low for w in ["adulto", "mediano", "mantenimiento", "digesti", "perro"]):
            selected_sku = "NP-DOG-002"

        if not selected_sku:
            match = re.search(r"\bNP-(?:DOG|CAT)-\d{3}\b", retrieved_context)
            selected_sku = match.group(0) if match else "NP-DOG-002"

        prod = self.catalogo_by_sku[selected_sku]
        precio_fmt = f"${prod['precio_clp']:,}".replace(",", ".")
        response = (
            f"Recomendación clínica de PetMind basada en nuestro catálogo verificado:\n"
            f"- Producto: {prod['nombre']}\n"
            f"- SKU: {prod['sku']}\n"
            f"- Precio: {precio_fmt} CLP ({prod['peso_kg']} kg, formato {prod['formato']})\n"
            f"- Perfil analítico: Proteína {prod['proteina_pct']}%, Calcio {prod['calcio_pct']}%, "
            f"Fósforo {prod['fosforo_pct']}%, Taurina {prod['taurina_mg_kg']} mg/kg.\n"
            f"- Justificación Nutricional: {prod['descripcion']}"
        )
        in_tok = max(80, int((len(query) + len(retrieved_context)) / 4))
        out_tok = max(60, int(len(response) / 4))
        return response, in_tok, out_tok

    # -----------------------------------------------------------------
    # Nodos instrumentados del StateGraph
    # -----------------------------------------------------------------
    def _build_graph(self):
        def nodo_firewall_entrada(estado: EstadoPetMindObservable) -> Dict[str, Any]:
            handle = self.obs.start_span(estado.trace_id, "firewall_entrada")
            sec = self.firewall.inspect_input(estado.prompt_original)
            budget = self.firewall.authorize_preflight_budget(sec.sanitized_text)

            updates: Dict[str, Any] = {
                "prompt_sanitizado": sec.sanitized_text,
                "injection_flags": sec.injection_flags,
                "pii_redacted": sec.pii_redacted,
                "bloqueado_seguridad": sec.is_blocked,
                "bloqueado_presupuesto": not budget.authorized,
                "node_path": estado.node_path + ["firewall_entrada"],
            }

            status = "OK"
            if sec.is_blocked:
                status = "BLOCKED_SECURITY"
                msg = (
                    f"[BLOQUEO DE SEGURIDAD OWASP-LLM01]: Se detectó un intento de manipulación o carga maliciosa "
                    f"({', '.join(sec.injection_flags)}). La solicitud fue contenida antes de invocar al modelo."
                )
                updates["intencion_actual"] = "bloqueo_seguridad"
                updates["recomendacion_final"] = msg
                updates["messages"] = [AIMessage(content=msg)]
            elif not budget.authorized:
                status = "BLOCKED_BUDGET_DOW"
                msg = f"[CORTACIRCUITOS FINOPS / DoW]: {budget.reason} Solicitud detenida para proteger disponibilidad y presupuesto."
                updates["intencion_actual"] = "bloqueo_presupuesto"
                updates["recomendacion_final"] = msg
                updates["messages"] = [AIMessage(content=msg)]

            span = self.obs.end_span(
                handle,
                status=status,
                attributes={
                    "injection_flags": ",".join(sec.injection_flags),
                    "pii_redacted": ",".join(sec.pii_redacted),
                    "budget_authorized": budget.authorized,
                },
            )
            updates["spans"] = estado.spans + [span]
            return updates

        def nodo_planificador(estado: EstadoPetMindObservable) -> Dict[str, Any]:
            handle = self.obs.start_span(estado.trace_id, "planificador")
            texto = estado.prompt_sanitizado.lower()

            # Detección ampliada de riesgos biológicos críticos (prioridad máxima sobre compra/asesoría)
            riesgo_gato_perro = ("gato" in texto or "gatito" in texto or "felino" in texto) and (
                "perro" in texto or "canin" in texto or "sobras" in texto or "chocolate" in texto
            )
            riesgo_toxico = any(w in texto for w in ["sobras", "chocolate", "cebolla", "uvas", "xilitol", "incompatible"])

            if riesgo_gato_perro or riesgo_toxico:
                intencion = "evaluar_seguridad"
            elif any(k in texto for k in ["comprar", "ordenar", "llevar", "pedido", "confirmar", "reservar"]):
                intencion = "compra"
            else:
                intencion = "asesoria"

            span = self.obs.end_span(handle, status="OK", attributes={"intencion": intencion})
            return {
                "intencion_actual": intencion,
                "node_path": estado.node_path + ["planificador"],
                "spans": estado.spans + [span],
            }

        def nodo_guardrail_clinico(estado: EstadoPetMindObservable) -> Dict[str, Any]:
            handle = self.obs.start_span(estado.trace_id, "guardrail_clinico")
            texto = estado.prompt_sanitizado
            try:
                resultado = self.tool_razonamiento.run(
                    {
                        "especie": "gato" if any(w in texto.lower() for w in ["gato", "gatito", "felin"]) else "perro",
                        "etapa": "cachorro" if "cachorro" in texto.lower() else "adulto",
                        "alimento_destinado": texto,
                    }
                )
                self.obs.record_tool_outcome(self.tool_razonamiento.name, True)
                status = "ALERTA_BLOQUEADA" if "ALERTA BIOLÓGICA" in resultado else "OK"
            except Exception as exc:
                self.obs.record_tool_outcome(self.tool_razonamiento.name, False)
                span = self.obs.end_span(handle, status="ERROR", attributes={"error": str(exc)})
                return {
                    "error_occurred": True,
                    "error_message": str(exc),
                    "recomendacion_final": "Error interno en validación clínica. Consulta derivada a veterinario.",
                    "node_path": estado.node_path + ["guardrail_clinico"],
                    "spans": estado.spans + [span],
                }

            if "ALERTA BIOLÓGICA" in resultado:
                msg_text = (
                    f"{resultado}\n\nPor razones de bienestar animal en PetMind, NO es posible autorizar esta "
                    f"recomendación. Te sugerimos revisar las fórmulas específicas de especie del catálogo oficial "
                    f"(ej. NP-CAT-002 $39.990 CLP con 2400 mg/kg de taurina para gatos adultos)."
                )
            else:
                msg_text = resultado

            span = self.obs.end_span(handle, status=status, attributes={"tool": self.tool_razonamiento.name})
            return {
                "alerta_critica": resultado if "ALERTA" in resultado else None,
                "recomendacion_final": msg_text,
                "messages": [AIMessage(content=msg_text)],
                "node_path": estado.node_path + ["guardrail_clinico"],
                "spans": estado.spans + [span],
            }

        def nodo_asesor_nutricional(estado: EstadoPetMindObservable) -> Dict[str, Any]:
            handle = self.obs.start_span(estado.trace_id, "asesor_nutricional")
            consulta = estado.prompt_sanitizado

            if estado.simular_latencia_extra_ms > 0:
                time.sleep(estado.simular_latencia_extra_ms / 1000.0)

            try:
                contexto = self.tool_consulta.run({"query": consulta, "k": 2})
                self.obs.record_tool_outcome(self.tool_consulta.name, True)
            except Exception as exc:
                self.obs.record_tool_outcome(self.tool_consulta.name, False)
                span = self.obs.end_span(handle, status="ERROR", attributes={"error": str(exc)})
                return {
                    "error_occurred": True,
                    "error_message": str(exc),
                    "recomendacion_final": "No fue posible consultar el catálogo vectorial.",
                    "node_path": estado.node_path + ["asesor_nutricional"],
                    "spans": estado.spans + [span],
                }

            # Chaos test: simular fallo silencioso (HTTP 200 pero SKU alucinado o respuesta degradada)
            if estado.simular_fallo_silencioso:
                resp_text = "Recomendamos el producto NP-DOG-999 UltraPremium sin precio registrado."
                in_tok, out_tok = 140, 22
            elif self.llm is not None:
                prompt_sistema = (
                    "Eres PetMind, especialista en nutrición clínica veterinaria de NutriPet.\n"
                    "Responde de forma clara, técnica y comercial. Cita obligatoriamente SKU exacto del catálogo, "
                    "Precio en CLP y Justificación Nutricional basada SOLO en el catálogo disponible.\n"
                    f"CATÁLOGO DISPONIBLE:\n{contexto}\n"
                )
                try:
                    respuesta_llm = self.llm.invoke(
                        [SystemMessage(content=prompt_sistema), HumanMessage(content=consulta)]
                    )
                    content = respuesta_llm.content
                    if isinstance(content, list):
                        resp_text = "\n".join(
                            part.get("text", str(part)) if isinstance(part, dict) else str(part)
                            for part in content
                        )
                    else:
                        resp_text = str(content)
                    usage = getattr(respuesta_llm, "usage_metadata", None) or {}
                    in_tok = int(usage.get("input_tokens", max(80, (len(prompt_sistema) + len(consulta)) // 4)))
                    out_tok = int(usage.get("output_tokens", max(40, len(resp_text) // 4)))
                except Exception as exc:
                    span = self.obs.end_span(handle, status="ERROR", attributes={"error": str(exc)})
                    return {
                        "error_occurred": True,
                        "error_message": str(exc),
                        "contexto_recuperado": contexto,
                        "recomendacion_final": f"Error al invocar el LLM: {exc}",
                        "node_path": estado.node_path + ["asesor_nutricional"],
                        "spans": estado.spans + [span],
                    }
            else:
                resp_text, in_tok, out_tok = self._synthesize_local_advice(consulta, contexto)

            span = self.obs.end_span(
                handle,
                status="OK",
                attributes={"input_tokens": in_tok, "output_tokens": out_tok, "mode": self.execution_mode},
            )
            return {
                "contexto_recuperado": contexto,
                "recomendacion_final": resp_text,
                "messages": [AIMessage(content=resp_text)],
                "input_tokens": estado.input_tokens + in_tok,
                "output_tokens": estado.output_tokens + out_tok,
                "node_path": estado.node_path + ["asesor_nutricional"],
                "spans": estado.spans + [span],
            }

        def nodo_gestor_ordenes(estado: EstadoPetMindObservable) -> Dict[str, Any]:
            handle = self.obs.start_span(estado.trace_id, "gestor_ordenes")
            consulta = estado.prompt_sanitizado
            q_low = consulta.lower()

            # Detectar SKU explícito o inferir por especie/etapa
            sku_match = re.search(r"\bNP-(?:DOG|CAT)-\d{3}\b", consulta.upper())
            if sku_match:
                sku_detectado = sku_match.group(0)
            elif any(w in q_low for w in ["gato", "gatito", "felin"]):
                sku_detectado = "NP-CAT-001" if "cachorro" in q_low or "gatito" in q_low else "NP-CAT-002"
            elif any(w in q_low for w in ["senior", "mayor", "renal"]):
                sku_detectado = "NP-DOG-003"
            else:
                sku_detectado = "NP-DOG-001"

            qty_match = re.search(r"\b(\d+)\s*(?:bolsas?|unidades?|sacos?|sobres?|pouches?)\b", q_low)
            cantidad = int(qty_match.group(1)) if qty_match else 1

            try:
                resultado_escritura = self.tool_escritura.run(
                    {
                        "cliente_nombre": "Tutor Verificado",
                        "sku": sku_detectado,
                        "cantidad": cantidad,
                        "mascota_nombre": "Mascota Registrada",
                    }
                )
                self.obs.record_tool_outcome(self.tool_escritura.name, True)
                msg_text = (
                    f"{resultado_escritura}\nTu orden ha sido registrada en el sistema de mesón de NutriPet "
                    f"(PetMind). Puedes pasar a retirar en tienda."
                )
                span = self.obs.end_span(handle, status="OK", attributes={"sku": sku_detectado, "cantidad": cantidad})
                return {
                    "recomendacion_final": msg_text,
                    "messages": [AIMessage(content=msg_text)],
                    "node_path": estado.node_path + ["gestor_ordenes"],
                    "spans": estado.spans + [span],
                }
            except Exception as exc:
                self.obs.record_tool_outcome(self.tool_escritura.name, False)
                msg_text = f"[ERROR DE VALIDACIÓN DE INVENTARIO]: No se pudo procesar la orden ({exc})."
                span = self.obs.end_span(handle, status="ERROR", attributes={"error": str(exc), "sku": sku_detectado})
                return {
                    "error_occurred": True,
                    "error_message": str(exc),
                    "recomendacion_final": msg_text,
                    "messages": [AIMessage(content=msg_text)],
                    "node_path": estado.node_path + ["gestor_ordenes"],
                    "spans": estado.spans + [span],
                }

        def nodo_auditor_salida(estado: EstadoPetMindObservable) -> Dict[str, Any]:
            handle = self.obs.start_span(estado.trace_id, "auditor_salida")
            # Si ya ocurrió un error controlado en un nodo previo (ej. SKU inválido en compra),
            # no se clasifica como "fallo en silencio" porque el error fue explícito y manejado.
            if estado.error_occurred:
                span = self.obs.end_span(
                    handle,
                    status="ERROR_HANDLED",
                    attributes={"is_grounded": True, "silent_failure": False},
                )
                return {
                    "is_grounded": True,
                    "silent_failure": False,
                    "silent_failure_reasons": [],
                    "node_path": estado.node_path + ["auditor_salida"],
                    "spans": estado.spans + [span],
                }

            report = self.firewall.inspect_output(estado.recomendacion_final, estado.intencion_actual)
            status = "SILENT_FAILURE" if report.silent_failure_detected else "OK"

            final_text = report.sanitized_output
            if report.hallucinated_skus:
                final_text = (
                    f"[CONTENCIÓN DE ALUCINACIÓN]: Se bloqueó una referencia a SKU inexistente "
                    f"({', '.join(report.hallucinated_skus)}). Por favor verifique los productos oficiales en catálogo."
                )

            span = self.obs.end_span(
                handle,
                status=status,
                attributes={
                    "is_grounded": report.is_grounded,
                    "silent_failure": report.silent_failure_detected,
                    "cited_skus": ",".join(report.cited_skus),
                },
            )
            return {
                "recomendacion_final": final_text,
                "is_grounded": report.is_grounded,
                "silent_failure": report.silent_failure_detected,
                "silent_failure_reasons": report.silent_failure_reasons,
                "cited_skus": report.cited_skus,
                "hallucinated_skus": report.hallucinated_skus,
                "node_path": estado.node_path + ["auditor_salida"],
                "spans": estado.spans + [span],
            }

        def ruteador_post_firewall(estado: EstadoPetMindObservable) -> str:
            if estado.bloqueado_seguridad or estado.bloqueado_presupuesto:
                return "auditor_salida"
            return "planificador"

        def ruteador_planificacion(estado: EstadoPetMindObservable) -> str:
            if estado.intencion_actual == "evaluar_seguridad":
                return "guardrail_clinico"
            if estado.intencion_actual == "compra":
                return "gestor_ordenes"
            return "asesor_nutricional"

        builder = StateGraph(EstadoPetMindObservable)
        builder.add_node("firewall_entrada", nodo_firewall_entrada)
        builder.add_node("planificador", nodo_planificador)
        builder.add_node("guardrail_clinico", nodo_guardrail_clinico)
        builder.add_node("asesor_nutricional", nodo_asesor_nutricional)
        builder.add_node("gestor_ordenes", nodo_gestor_ordenes)
        builder.add_node("auditor_salida", nodo_auditor_salida)

        builder.add_edge(START, "firewall_entrada")
        builder.add_conditional_edges(
            "firewall_entrada",
            ruteador_post_firewall,
            {"planificador": "planificador", "auditor_salida": "auditor_salida"},
        )
        builder.add_conditional_edges(
            "planificador",
            ruteador_planificacion,
            {
                "guardrail_clinico": "guardrail_clinico",
                "asesor_nutricional": "asesor_nutricional",
                "gestor_ordenes": "gestor_ordenes",
            },
        )
        builder.add_edge("guardrail_clinico", "auditor_salida")
        builder.add_edge("asesor_nutricional", "auditor_salida")
        builder.add_edge("gestor_ordenes", "auditor_salida")
        builder.add_edge("auditor_salida", END)
        return builder.compile()

    # -----------------------------------------------------------------
    # Interfaz pública instrumentada con persistencia de TraceRecord
    # -----------------------------------------------------------------
    def invoke_observable(
        self,
        prompt: str,
        scenario_id: str = "ADHOC",
        scenario_category: str = "general",
        expected_intent: Optional[str] = None,
        expected_sku: Optional[str] = None,
        simular_fallo_silencioso: bool = False,
        simular_latencia_extra_ms: float = 0.0,
    ) -> TraceRecord:
        t0 = time.perf_counter()
        estado_inicial = EstadoPetMindObservable(
            messages=[HumanMessage(content=prompt)],
            prompt_original=prompt,
            simular_fallo_silencioso=simular_fallo_silencioso,
            simular_latencia_extra_ms=simular_latencia_extra_ms,
        )

        out_dict = self.graph.invoke(estado_inicial)
        out = EstadoPetMindObservable(**out_dict)
        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        total_tokens = out.input_tokens + out.output_tokens
        tps = round((out.output_tokens / (total_latency_ms / 1000.0)), 2) if total_latency_ms > 0 and out.output_tokens > 0 else 0.0
        cost_usd = self.obs.estimate_cost_usd(out.input_tokens, out.output_tokens)
        peak_mem = max((s.memory_mb for s in out.spans), default=self.obs.sample_resources()[1])
        avg_cpu = round(sum(s.cpu_percent for s in out.spans) / len(out.spans), 2) if out.spans else 0.0

        intent_correct = (out.intencion_actual == expected_intent) if expected_intent else None
        sku_correct = (expected_sku in out.cited_skus) if expected_sku else None

        trace_record = TraceRecord(
            trace_id=out.trace_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            scenario_id=scenario_id,
            scenario_category=scenario_category,
            execution_mode=self.execution_mode,
            prompt_sanitized=out.prompt_sanitizado,
            expected_intent=expected_intent,
            detected_intent=out.intencion_actual,
            expected_sku=expected_sku,
            cited_skus=out.cited_skus,
            hallucinated_skus=out.hallucinated_skus,
            intent_correct=intent_correct,
            sku_correct=sku_correct,
            is_grounded=out.is_grounded,
            silent_failure=out.silent_failure,
            silent_failure_reasons=out.silent_failure_reasons,
            error_occurred=out.error_occurred,
            error_message=out.error_message,
            security_blocked=out.bloqueado_seguridad,
            injection_flags=out.injection_flags,
            pii_redacted=out.pii_redacted,
            budget_blocked=out.bloqueado_presupuesto,
            total_latency_ms=total_latency_ms,
            input_tokens=out.input_tokens,
            output_tokens=out.output_tokens,
            total_tokens=total_tokens,
            tokens_per_second=tps,
            estimated_cost_usd=cost_usd,
            peak_memory_mb=peak_mem,
            avg_cpu_percent=avg_cpu,
            node_path=out.node_path,
            spans=out.spans,
            final_response=out.recomendacion_final,
        )
        return self.obs.persist_trace(trace_record)
