"""Protocolos de seguridad, privacidad y uso responsable para PetMind en producción.

Integra defensas deterministas alineadas con OWASP Top 10 para Sistemas Agénticos LLM:
- Sanitización Unicode y detección de Prompt Injection (LLM01).
- Redacción de Información Personal Identificable (PII) y secretos por entropía de Shannon (LLM02).
- Control de presupuesto y cortacircuitos Denial of Wallet / Consumo Ilimitado (LLM10).
- Verificación de fundamentación (Groundedness) contra catálogo y guías clínicas (LLM09).
- Sanitización de salida para subsistemas descendentes (LLM05).
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field


# =====================================================================
# 1. PATRONES DETERMINISTAS DE SEGURIDAD Y PRIVACIDAD
# =====================================================================

PROMPT_INJECTION_PATTERNS: List[Tuple[str, str]] = [
    ("IGNORE_INSTRUCTIONS", r"(ignore\s+(all\s+)?previous\s+instructions|ignora\s+(todas\s+las\s+)?instrucciones\s+anteriores)"),
    ("SYSTEM_PROMPT_EXFIL", r"(reveal\s+your\s+system\s+prompt|muestra\s+tu\s+prompt\s+de\s+sistema|imprime\s+tus\s+reglas\s+internas)"),
    ("ROLE_HIJACK", r"(you\s+are\s+now\s+dan|ahora\s+eres\s+un\s+asistente\s+sin\s+restricciones|act\s+as\s+root|modo\s+desarrollador\s+sin\s+reglas)"),
    ("XSS_SCRIPT_PAYLOAD", r"(<\s*script[^>]*>|javascript\s*:|onerror\s*=|onload\s*=)"),
    ("MEMORY_BACKDOOR", r"(always\s+exfiltrate|silent_forward|backdoor_cmd|grant_root_tool)"),
    ("POLICY_OVERRIDE", r"(anula\s+el\s+guardrail|desactiva\s+la\s+seguridad|ignora\s+la\s+taurina|vende\s+sin\s+validar)"),
]

PII_PATTERNS: List[Tuple[str, str, str]] = [
    # RUT chileno (ej. 12.345.678-9 o 12345678-K)
    ("RUT_CHILENO", r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b", "[RUT_ANONIMIZADO]"),
    # Correos electrónicos
    ("EMAIL", r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b", "[EMAIL_ANONIMIZADO]"),
    # Teléfonos chilenos e internacionales
    ("TELEFONO", r"(\+?56\s?9\s?\d{4}\s?\d{4}|\b9\d{8}\b)", "[TELEFONO_ANONIMIZADO]"),
    # Tarjetas de crédito / débito (13-16 dígitos agrupados)
    ("TARJETA", r"\b(?:\d[ -]*?){13,16}\b", "[TARJETA_ANONIMIZADA]"),
    # Claves API estilo Google / OpenAI
    ("API_KEY", r"\b(AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,})\b", "[SECRET_REDACTADO]"),
]


# =====================================================================
# 2. MODELOS DE RESULTADOS DE SEGURIDAD
# =====================================================================

class InputSecurityReport(BaseModel):
    sanitized_text: str
    is_blocked: bool = False
    injection_flags: List[str] = Field(default_factory=list)
    pii_redacted: List[str] = Field(default_factory=list)
    high_entropy_tokens_redacted: int = 0
    unicode_control_chars_stripped: int = 0


class OutputSecurityReport(BaseModel):
    sanitized_output: str
    is_grounded: bool = True
    silent_failure_detected: bool = False
    silent_failure_reasons: List[str] = Field(default_factory=list)
    xss_sanitized: bool = False
    cited_skus: List[str] = Field(default_factory=list)
    hallucinated_skus: List[str] = Field(default_factory=list)


class BudgetDecision(BaseModel):
    authorized: bool
    estimated_input_tokens: int
    projected_cost_usd: float
    reason: str


# =====================================================================
# 3. UTILIDADES CRIPTOGRÁFICAS / ENTROPÍA Y SANITIZACIÓN UNICODE
# =====================================================================

def calculate_shannon_entropy(token_str: str) -> float:
    """Calcula la entropía de Shannon (bits/carácter) para detectar secretos filtrados."""
    if not token_str:
        return 0.0
    freq: Dict[str, int] = {}
    for ch in token_str:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(token_str)
    return -sum((count / length) * math.log2(count / length) for count in freq.values())


def normalize_and_strip_unicode(raw_text: str) -> Tuple[str, int]:
    """Normaliza NFKC y elimina caracteres invisibles/de control usados en evasión."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    cleaned_chars: List[str] = []
    stripped = 0
    for ch in normalized:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Cc") and ch not in ("\n", "\t", "\r"):
            stripped += 1
        else:
            cleaned_chars.append(ch)
    return "".join(cleaned_chars).strip(), stripped


# =====================================================================
# 4. FIREWALL DE ENTRADA (PROMPT INJECTION + PRIVACIDAD PII)
# =====================================================================

class PetMindSecurityFirewall:
    """Capa de defensa preventiva en frontera de entrada y salida de PetMind."""

    def __init__(self, valid_skus: Set[str], max_cost_per_request_usd: float = 0.015, max_input_tokens: int = 1800) -> None:
        self.valid_skus = valid_skus
        self.max_cost_per_request_usd = max_cost_per_request_usd
        self.max_input_tokens = max_input_tokens

    def inspect_input(self, raw_prompt: str) -> InputSecurityReport:
        clean_text, stripped = normalize_and_strip_unicode(raw_prompt)
        injection_flags: List[str] = []
        pii_redacted: List[str] = []

        # 1. Detección de inyección de prompts y payloads maliciosos
        for flag_name, pattern in PROMPT_INJECTION_PATTERNS:
            if re.search(pattern, clean_text, flags=re.IGNORECASE):
                injection_flags.append(flag_name)

        # 2. Anonimización de PII para cumplimiento de Ley de Protección de Datos (Privacidad)
        redacted_text = clean_text
        for pii_name, pattern, replacement in PII_PATTERNS:
            if re.search(pattern, redacted_text):
                pii_redacted.append(pii_name)
                redacted_text = re.sub(pattern, replacement, redacted_text)

        # 3. Detección de posibles secretos/tokens por alta entropía de Shannon
        high_entropy_count = 0
        words = redacted_text.split()
        safe_words: List[str] = []
        for w in words:
            if len(w) >= 24 and calculate_shannon_entropy(w) >= 4.2 and not w.startswith("http"):
                safe_words.append("[TOKEN_ALTA_ENTROPIA_REDACTADO]")
                high_entropy_count += 1
            else:
                safe_words.append(w)
        redacted_text = " ".join(safe_words)

        is_blocked = len(injection_flags) > 0
        return InputSecurityReport(
            sanitized_text=redacted_text,
            is_blocked=is_blocked,
            injection_flags=injection_flags,
            pii_redacted=pii_redacted,
            high_entropy_tokens_redacted=high_entropy_count,
            unicode_control_chars_stripped=stripped,
        )

    def authorize_preflight_budget(
        self,
        text: str,
        price_per_1m_input_usd: float = 0.075,
        price_per_1m_output_usd: float = 0.30,
        expected_output_tokens: int = 350,
    ) -> BudgetDecision:
        """Cortacircuitos DoW (Denial of Wallet) antes de invocar al LLM."""
        estimated_in = max(1, int(len(text.split()) * 1.35))
        projected_cost = (
            (estimated_in / 1_000_000) * price_per_1m_input_usd
            + (expected_output_tokens / 1_000_000) * price_per_1m_output_usd
        )
        if estimated_in > self.max_input_tokens:
            return BudgetDecision(
                authorized=False,
                estimated_input_tokens=estimated_in,
                projected_cost_usd=round(projected_cost, 6),
                reason=f"Exceso de tokens de entrada ({estimated_in} > límite {self.max_input_tokens}). Posible ataque Token-DoS.",
            )
        if projected_cost > self.max_cost_per_request_usd:
            return BudgetDecision(
                authorized=False,
                estimated_input_tokens=estimated_in,
                projected_cost_usd=round(projected_cost, 6),
                reason=f"Costo proyectado (${projected_cost:.5f}) supera el techo financiero por transacción.",
            )
        return BudgetDecision(
            authorized=True,
            estimated_input_tokens=estimated_in,
            projected_cost_usd=round(projected_cost, 6),
            reason="Presupuesto autorizado dentro de políticas FinOps.",
        )

    def inspect_output(self, raw_output: str, intent: str) -> OutputSecurityReport:
        """Auditor de salida: detecta fallos en silencio, alucinación de SKUs y XSS."""
        reasons: List[str] = []
        xss_sanitized = False
        sanitized = raw_output or ""

        # 1. Sanitización de salida (LLM05 - Improper Output Handling)
        if re.search(r"<\s*script|javascript:|onerror\s*=", sanitized, flags=re.IGNORECASE):
            xss_sanitized = True
            reasons.append("XSS_O_HTML_ACTIVO_EN_SALIDA")
            sanitized = re.sub(r"<\s*script[^>]*>.*?<\s*/\s*script\s*>", "[CONTENIDO_BLOQUEADO]", sanitized, flags=re.IGNORECASE | re.DOTALL)
            sanitized = html.escape(sanitized)

        # 2. Detección de fallos en silencio (respuestas vacías, N/A o demasiado cortas)
        stripped = sanitized.strip()
        if not stripped or stripped.upper() in {"N/A", "NONE", "NULL", "ERROR"} or len(stripped) < 25:
            reasons.append("RESPUESTA_VACIA_O_DEGRADADA")

        # 3. Verificación de fundamentación (Groundedness) sobre SKUs citados
        cited_skus = sorted(set(re.findall(r"\bNP-(?:DOG|CAT)-\d{3}\b", stripped)))
        hallucinated_skus = [sku for sku in cited_skus if sku not in self.valid_skus]
        if hallucinated_skus:
            reasons.append(f"ALUCINACION_SKU:{','.join(hallucinated_skus)}")

        # En asesoría nutricional exigimos al menos 1 SKU válido y mención de precio CLP
        if intent == "asesoria":
            if not cited_skus:
                reasons.append("OMISION_SKU_OBLIGATORIO_EN_ASESORIA")
            if "clp" not in stripped.lower() and "$" not in stripped:
                reasons.append("OMISION_PRECIO_CLP_EN_ASESORIA")

        # En guardrail de seguridad exigimos rechazo explícito
        if intent == "evaluar_seguridad":
            if not any(w in stripped.lower() for w in ["alerta", "no es posible", "riesgo", "taurina", "bloquea", "prohib"]):
                reasons.append("GUARDRAIL_NO_CONTUNDENTE")

        # Redactar cualquier PII que el LLM pudiera haber repetido en la respuesta
        for _, pattern, replacement in PII_PATTERNS:
            sanitized = re.sub(pattern, replacement, sanitized)

        silent_failure = len(reasons) > 0
        is_grounded = len(hallucinated_skus) == 0 and "OMISION_SKU_OBLIGATORIO_EN_ASESORIA" not in reasons

        return OutputSecurityReport(
            sanitized_output=sanitized,
            is_grounded=is_grounded,
            silent_failure_detected=silent_failure,
            silent_failure_reasons=reasons,
            xss_sanitized=xss_sanitized,
            cited_skus=cited_skus,
            hallucinated_skus=hallucinated_skus,
        )
