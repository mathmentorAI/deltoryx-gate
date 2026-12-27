"""Capacity Envelope Advisor: preflight checks and runtime limit diagnostics for Deltoryx Gate."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .contracts import ContextBundle


def _advisory(
    *,
    code: str,
    severity: str,
    metric: str,
    current_value: Any,
    recommended_value: Any,
    env_var: str | None,
    message: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "metric": metric,
        "current_value": current_value,
        "recommended_value": recommended_value,
        "env_var": env_var,
        "message": message,
    }


def assess_capacity_envelope(
    *,
    corpus_chars: int,
    document_count: int = 1,
    estimated_claims: int = 1,
    max_source_chars: int = 24_000,
    max_tokens: int = 32_768,
    timeout_seconds: float = 300.0,
    max_retries: int = 2,
    concurrency: int = 2,
    enable_thinking: bool = True,
    reasoning_effort: str | None = None,
    model_context_window: int | None = None,
    http_timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate whether configured model/API limits fit the workload before calling an LLM."""
    corpus_chars = max(0, int(corpus_chars))
    document_count = max(1, int(document_count))
    estimated_claims = max(1, int(estimated_claims))
    max_source_chars = max(1, int(max_source_chars))
    max_tokens = max(1, int(max_tokens))
    timeout_seconds = max(1.0, float(timeout_seconds))
    max_retries = max(0, int(max_retries))
    concurrency = max(1, int(concurrency))

    est_corpus_tokens = math.ceil(corpus_chars / 4)
    active_source_chars = min(corpus_chars, max_source_chars) if corpus_chars else 0
    est_prompt_tokens_per_call = math.ceil(active_source_chars / 4) + 2500
    coverage_ratio = round(min(1.0, max_source_chars / corpus_chars), 4) if corpus_chars > 0 else 1.0
    required_window = est_prompt_tokens_per_call + max_tokens

    advisories: list[dict[str, Any]] = []

    if corpus_chars > max_source_chars:
        sev = "critical" if coverage_ratio < 0.35 else "warning"
        target_chars = min(max(corpus_chars, max_source_chars), 120_000)
        advisories.append(
            _advisory(
                code="CORPUS_EXCEEDS_SOURCE_BUDGET",
                severity=sev,
                metric="max_source_chars",
                current_value=max_source_chars,
                recommended_value=target_chars,
                env_var="--max-source-chars",
                message=(
                    f"El corpus suma {corpus_chars:,} caracteres (~{est_corpus_tokens:,} tokens) y "
                    f"max_source_chars={max_source_chars:,} cubre solo {coverage_ratio * 100:.1f}%. "
                    f"Aumenta el límite de fuente a >={target_chars:,} caracteres (con ventana de contexto >= "
                    f"{math.ceil(target_chars / 4) + max_tokens + 2500:,} tokens) o fragmenta por sección."
                ),
            )
        )

    eff = (reasoning_effort or "").strip().lower()
    if enable_thinking and eff != "none":
        min_safe_tokens = 24_576 if eff != "low" else 16_384
        if max_tokens < min_safe_tokens or (corpus_chars >= 12_000 and max_tokens <= 16_384):
            sev = "critical" if (max_tokens < 8_192 or (corpus_chars >= 12_000 and max_tokens <= 16_384)) else "warning"
            advisories.append(
                _advisory(
                    code="MAX_TOKENS_TOO_LOW_FOR_THINKING",
                    severity=sev,
                    metric="max_tokens",
                    current_value=max_tokens,
                    recommended_value=32_768,
                    env_var="DELTORYX_PLANNER_MAX_TOKENS",
                    message=(
                        f"Con razonamiento activo, max_tokens={max_tokens} corre riesgo de truncar la salida "
                        f"(finish_reason='length'). Sube DELTORYX_PLANNER_MAX_TOKENS a 32768 (o reduce reasoning_effort)."
                    ),
                )
            )

    if model_context_window is not None and model_context_window < required_window:
        advisories.append(
            _advisory(
                code="MODEL_CONTEXT_WINDOW_INSUFFICIENT",
                severity="critical",
                metric="model_context_window",
                current_value=int(model_context_window),
                recommended_value=required_window,
                env_var="DELTORYX_PLANNER_MODEL",
                message=(
                    f"La ventana del modelo ({int(model_context_window):,} tokens) es menor que el presupuesto estimado "
                    f"({required_window:,} tokens = {est_prompt_tokens_per_call:,} entrada + {max_tokens:,} salida). "
                    f"Usa un modelo de mayor ventana o reduce max_source_chars/max_tokens."
                ),
            )
        )

    if (enable_thinking and active_source_chars >= 12_000 and timeout_seconds < 240.0) or (
        concurrency >= 4 and timeout_seconds < 300.0
    ):
        rec_to = 300.0 if concurrency <= 2 else 420.0
        advisories.append(
            _advisory(
                code="TIMEOUT_TOO_LOW_FOR_RETRIES",
                severity="warning",
                metric="timeout_seconds",
                current_value=timeout_seconds,
                recommended_value=rec_to,
                env_var="DELTORYX_PLANNER_TIMEOUT",
                message=(
                    f"Con {active_source_chars:,} caracteres por petición y concurrency={concurrency}, timeout={timeout_seconds:.0f}s "
                    f"puede agotarse bajo razonamiento largo. Sube DELTORYX_PLANNER_TIMEOUT a >={rec_to:.0f}s o reduce concurrency a 1-2."
                ),
            )
        )

    needed_http_timeout = timeout_seconds * (max_retries + 1)
    if http_timeout_seconds is not None and float(http_timeout_seconds) < needed_http_timeout:
        advisories.append(
            _advisory(
                code="CLIENT_HTTP_TIMEOUT_BELOW_RETRY_BUDGET",
                severity="critical",
                metric="http_timeout_seconds",
                current_value=float(http_timeout_seconds),
                recommended_value=needed_http_timeout + 60.0,
                env_var="--http-timeout",
                message=(
                    f"El timeout HTTP cliente ({float(http_timeout_seconds):.0f}s) es menor que "
                    f"timeout * (max_retries + 1) = {needed_http_timeout:.0f}s. Sube --http-timeout a >= {needed_http_timeout + 60:.0f}s."
                ),
            )
        )

    if corpus_chars >= 12_000 and document_count >= 2 and max_retries < 2:
        advisories.append(
            _advisory(
                code="REPAIR_RETRIES_LOW",
                severity="warning",
                metric="max_retries",
                current_value=max_retries,
                recommended_value=2,
                env_var="DELTORYX_PLANNER_MAX_RETRIES",
                message=(
                    f"Corpus multi-documento ({document_count} docs, {corpus_chars:,} chars) con max_retries={max_retries}; "
                    "se recomienda DELTORYX_PLANNER_MAX_RETRIES=2 para permitir reparar el grafo formal."
                ),
            )
        )

    severities = {item["severity"] for item in advisories}
    status = "insufficient" if "critical" in severities else "warning" if "warning" in severities else "ok"

    rec_source_chars = max(max_source_chars, min(corpus_chars, 120_000)) if corpus_chars > max_source_chars else max_source_chars
    rec_tokens = 32_768 if enable_thinking else max(max_tokens, 8192)
    rec_retries = max(max_retries, 2) if (corpus_chars >= 12_000 and document_count >= 2) else max_retries
    rec_concurrency = min(concurrency, 2) if active_source_chars >= 16_000 else concurrency
    rec_timeout = max(timeout_seconds, 300.0 if enable_thinking and active_source_chars >= 12_000 else timeout_seconds)

    recommended = {
        "max_source_chars": rec_source_chars,
        "max_tokens": rec_tokens,
        "max_retries": rec_retries,
        "timeout_seconds": rec_timeout,
        "http_timeout_seconds": rec_timeout * (rec_retries + 1) + 60.0,
        "concurrency": rec_concurrency,
    }
    return {
        "status": status,
        "workload_estimate": {
            "corpus_chars": corpus_chars,
            "document_count": document_count,
            "estimated_claims": estimated_claims,
            "estimated_corpus_tokens": est_corpus_tokens,
            "source_coverage_ratio": coverage_ratio,
            "estimated_prompt_tokens_per_call": est_prompt_tokens_per_call,
            "required_model_context_tokens": required_window,
            "estimated_full_corpus_context_tokens": est_corpus_tokens + rec_tokens + 2500,
        },
        "advisories": advisories,
        "recommended": recommended,
        "remediation": format_capacity_remediation(advisories, recommended=recommended),
    }


def format_capacity_remediation(
    advisories: Sequence[Mapping[str, Any]],
    *,
    recommended: Mapping[str, Any] | None = None,
) -> str:
    """Format concise copy-paste remediation commands and diagnostic lines for operators."""
    if not advisories:
        return ""
    lines = ["Deltoryx Gate — ajuste de capacidad recomendado:"]
    env_exports: list[str] = []
    cli_flags: list[str] = []
    for adv in advisories:
        sev = str(adv.get("severity") or "warning").upper()
        code = str(adv.get("code") or "CAPACITY")
        msg = str(adv.get("message") or "")
        lines.append(f"- [{sev}] {code}: {msg}")
        env_var = str(adv.get("env_var") or "")
        rec_val = adv.get("recommended_value")
        if env_var.startswith("DELTORYX_") and rec_val is not None:
            env_exports.append(f"export {env_var}={rec_val}")
        elif env_var.startswith("--") and rec_val is not None and not isinstance(rec_val, str):
            cli_flags.append(f"{env_var} {rec_val}")
    if env_exports:
        lines.append("Variables servidor sugeridas: " + " && ".join(dict.fromkeys(env_exports)))
    if cli_flags:
        lines.append("Flags CLI sugeridos: " + " ".join(dict.fromkeys(cli_flags)))
    if recommended:
        lines.append(
            f"Configuración objetivo: max_source_chars={recommended.get('max_source_chars')}, "
            f"max_tokens={recommended.get('max_tokens')}, max_retries={recommended.get('max_retries')}, "
            f"timeout={recommended.get('timeout_seconds')}s, concurrency={recommended.get('concurrency')}"
        )
    return "\n".join(lines)


def diagnose_runtime_capacity(
    traces: Sequence[Mapping[str, Any]],
    context_bundle: ContextBundle,
    *,
    configured_max_tokens: int | None = None,
    configured_timeout: float | None = None,
    max_retries: int = 2,
) -> tuple[bool, list[dict[str, Any]]]:
    """Inspect runtime traces and corpus partiality to produce operator-facing capacity advisories."""
    advisories: list[dict[str, Any]] = []
    seen_codes: set[str] = set()

    def _add(item: dict[str, Any]) -> None:
        if item["code"] not in seen_codes:
            seen_codes.add(item["code"])
            advisories.append(item)

    max_toks = configured_max_tokens
    if max_toks is None and traces:
        params = ((traces[-1].get("producer") or {}).get("parameters") or {})
        if isinstance(params.get("max_tokens"), int):
            max_toks = params["max_tokens"]

    truncated_fatal = False
    for att in traces:
        status = att.get("status")
        usage = att.get("usage") or {}
        prov = att.get("provider_response") or {}
        issues = att.get("issues") or []
        finish_reason = prov.get("finish_reason")
        if finish_reason is None and isinstance(prov.get("provider_response"), Mapping):
            choices = prov["provider_response"].get("choices") or []
            if choices and isinstance(choices[0], Mapping):
                finish_reason = choices[0].get("finish_reason")

        if status == "capacity_limit" or finish_reason == "length" or any(i.get("code") == "PLANNER_OUTPUT_TRUNCATED" for i in issues):
            truncated_fatal = True
            cur_tok = max_toks or prov.get("max_tokens") or usage.get("completion_tokens") or "unknown"
            _add(
                _advisory(
                    code="PLANNER_OUTPUT_TRUNCATED",
                    severity="critical",
                    metric="max_tokens",
                    current_value=cur_tok,
                    recommended_value=32_768 if isinstance(cur_tok, int) and cur_tok < 32_768 else "higher_limit_or_no_thinking",
                    env_var="DELTORYX_PLANNER_MAX_TOKENS",
                    message=(
                        f"El planificador agotó max_tokens={cur_tok} (finish_reason='length'). "
                        "Aumenta DELTORYX_PLANNER_MAX_TOKENS a 32768 (o reduce reasoning_effort / activa synthesis_mode='decomposed')."
                    ),
                )
            )
            continue

        comp_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        if not details and isinstance(prov.get("usage"), Mapping):
            details = prov["usage"].get("completion_tokens_details") or {}
        reason_tokens = int(usage.get("reasoning_tokens") or details.get("reasoning_tokens") or 0)
        if max_toks and comp_tokens >= int(0.85 * max_toks):
            _add(
                _advisory(
                    code="REASONING_BUDGET_SATURATION",
                    severity="warning",
                    metric="completion_tokens",
                    current_value=comp_tokens,
                    recommended_value=max(32_768, max_toks * 2 if max_toks < 32_768 else 32_768),
                    env_var="DELTORYX_PLANNER_MAX_TOKENS",
                    message=(
                        f"Un intento consumió {comp_tokens}/{max_toks} tokens ({reason_tokens} de razonamiento), cerca del truncamiento. "
                        "Considera ampliar DELTORYX_PLANNER_MAX_TOKENS o usar una fuente más acotada."
                    ),
                )
            )

        if status == "provider_error" and any(
            "Timeout" in str(i.get("message") or "") or i.get("code") == "provider_error" for i in issues
        ):
            _add(
                _advisory(
                    code="PLANNER_TIMEOUT_EXCEEDED",
                    severity="critical",
                    metric="timeout_seconds",
                    current_value=configured_timeout,
                    recommended_value=max(360.0, float(configured_timeout or 300.0) * 1.5),
                    env_var="DELTORYX_PLANNER_TIMEOUT",
                    message=(
                        "El proveedor excedió el tiempo de espera configurado. Sube DELTORYX_PLANNER_TIMEOUT / --http-timeout, "
                        "baja la concurrencia o usa un modelo/endpoint más rápido."
                    ),
                )
            )

    last_status = traces[-1].get("status") if traces else None
    if last_status == "rejected" and not truncated_fatal and max_retries < 2:
        _add(
            _advisory(
                code="REPAIR_BUDGET_EXHAUSTED",
                severity="warning",
                metric="max_retries",
                current_value=max_retries,
                recommended_value=2,
                env_var="DELTORYX_PLANNER_MAX_RETRIES",
                message=(
                    f"La verificación agotó max_retries={max_retries} en estado rechazado. "
                    "Sube DELTORYX_PLANNER_MAX_RETRIES a 2 (o escala con DELTORYX_REPAIR_MODEL)."
                ),
            )
        )

    partial_docs = [
        (row.get("document") or {}).get("document_id")
        for row in context_bundle.payload.get("sources", [])
        if (row.get("metadata") or {}).get("completeness") == "partial" or row.get("completeness") == "partial"
    ]
    if partial_docs:
        _add(
            _advisory(
                code="CORPUS_PARTIAL_SCOPE",
                severity="warning",
                metric="max_source_chars",
                current_value="partial",
                recommended_value="increase_max_source_chars",
                env_var="--max-source-chars",
                message=(
                    f"Fuentes marcadas como parciales ({', '.join(d for d in partial_docs if d)}); el recorte puede ocultar cláusulas "
                    "necesarias y provocar falsos insufficient_evidence. Amplía --max-source-chars con un modelo de contexto suficiente."
                ),
            )
        )

    if traces and traces[-1].get("status") == "completed":
        truncated_fatal = False

    return truncated_fatal, advisories
