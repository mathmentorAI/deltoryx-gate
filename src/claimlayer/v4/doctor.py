"""BYOK provider & environment diagnostic helper (`deltoryx-gate doctor`)."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .capacity import assess_capacity_envelope, format_capacity_remediation
from .plan_synthesis import (
    DEFAULT_PLANNER_BASE_URL,
    DEFAULT_PLANNER_ENABLE_THINKING,
    DEFAULT_PLANNER_MAX_RETRIES,
    DEFAULT_PLANNER_MAX_TOKENS,
    DEFAULT_PLANNER_MODEL,
    DEFAULT_PLANNER_TIMEOUT,
)


def _probe_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    enable_thinking: bool,
    reasoning_effort: str | None,
    structured: bool,
    http_opener: Callable[..., Any],
) -> tuple[bool, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": 'Return JSON {"ok": true} only.' if structured else "Reply with OK.",
            }
        ],
    }
    from .plan_synthesis import _supports_chat_template_kwargs

    if _supports_chat_template_kwargs(base_url):
        body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if structured:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "doctor_probe",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        }
    req = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.monotonic()
    try:
        with http_opener(req, timeout=timeout) as resp:
            raw = json.loads(resp.read(500_000).decode("utf-8"))
        latency_ms = round((time.monotonic() - t0) * 1000, 1)
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = raw.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return True, {
            "latency_ms": latency_ms,
            "finish_reason": choice.get("finish_reason"),
            "response_model": raw.get("model") or model,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "content_preview": str(msg.get("content") or "")[:80],
        }
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(1024).decode("utf-8", errors="replace")
        except Exception:
            pass
        return False, {"http_status": exc.code, "error": detail or str(exc), "latency_ms": round((time.monotonic() - t0) * 1000, 1)}
    except (URLError, TimeoutError, ValueError, OSError) as exc:
        return False, {"error": f"{type(exc).__name__}: {exc}", "latency_ms": round((time.monotonic() - t0) * 1000, 1)}


def run_provider_doctor(
    *,
    base_url: str = DEFAULT_PLANNER_BASE_URL,
    model: str = DEFAULT_PLANNER_MODEL,
    api_key_env: str = "NVIDIA_API_KEY",
    api_key: str | None = None,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    max_tokens: int = DEFAULT_PLANNER_MAX_TOKENS,
    max_retries: int = DEFAULT_PLANNER_MAX_RETRIES,
    enable_thinking: bool = DEFAULT_PLANNER_ENABLE_THINKING,
    reasoning_effort: str | None = None,
    corpus_chars: int = 0,
    max_source_chars: int = 24_000,
    offline: bool = False,
    http_opener: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    """Check BYOK credentials, capacity envelope, provider connectivity, and json_schema support."""
    checks: list[dict[str, Any]] = []
    resolved_key = (api_key if api_key is not None else os.environ.get(api_key_env, "")).strip()

    if resolved_key:
        checks.append(
            {
                "name": "api_key_configured",
                "status": "ok",
                "detail": f"Variable de entorno '{api_key_env}' configurada (longitud={len(resolved_key)}).",
            }
        )
    else:
        checks.append(
            {
                "name": "api_key_configured",
                "status": "error",
                "detail": f"Falta la clave en la variable de entorno '{api_key_env}'.",
                "recommendation": f"export {api_key_env}=<tu_api_key>",
            }
        )

    probe_chars = corpus_chars if corpus_chars > 0 else 12_000
    cap = assess_capacity_envelope(
        corpus_chars=probe_chars,
        document_count=2 if probe_chars >= 12_000 else 1,
        max_source_chars=max_source_chars,
        max_tokens=max_tokens,
        timeout_seconds=timeout,
        max_retries=max_retries,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    cap_status = "error" if cap["status"] == "insufficient" else ("warning" if cap["status"] == "warning" else "ok")
    checks.append(
        {
            "name": "capacity_envelope",
            "status": cap_status,
            "detail": (
                f"status={cap['status']} para {probe_chars:,} chars "
                f"(max_source_chars={max_source_chars:,}, max_tokens={max_tokens}, timeout={timeout:.0f}s)."
            ),
            "advisories": cap["advisories"],
            "recommended": cap["recommended"],
        }
    )

    recommendations: list[str] = [a["message"] for a in cap["advisories"]]
    if not resolved_key:
        recommendations.insert(0, f"Define la variable {api_key_env} antes de ejecutar Deltoryx Gate.")

    if offline or not resolved_key:
        reason = "modo --offline activo" if offline else "sin clave API configurada"
        checks.append({"name": "chat_completions_probe", "status": "skipped", "detail": f"Omitido ({reason})."})
        checks.append({"name": "structured_output_probe", "status": "skipped", "detail": f"Omitido ({reason})."})
    else:
        probe_timeout = min(float(timeout), 45.0)
        ok_chat, info_chat = _probe_chat(
            base_url=base_url,
            api_key=resolved_key,
            model=model,
            timeout=probe_timeout,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            structured=False,
            http_opener=http_opener,
        )
        if ok_chat:
            checks.append(
                {
                    "name": "chat_completions_probe",
                    "status": "ok",
                    "detail": (
                        f"Conectividad OK ({info_chat['latency_ms']} ms, finish_reason={info_chat['finish_reason']}, "
                        f"model={info_chat['response_model']})."
                    ),
                    **info_chat,
                }
            )
            ok_schema, info_schema = _probe_chat(
                base_url=base_url,
                api_key=resolved_key,
                model=model,
                timeout=probe_timeout,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                structured=True,
                http_opener=http_opener,
            )
            if ok_schema:
                checks.append(
                    {
                        "name": "structured_output_probe",
                        "status": "ok",
                        "detail": f"Soporte json_schema estricto confirmado ({info_schema['latency_ms']} ms).",
                        **info_schema,
                    }
                )
            else:
                msg = (
                    "El modelo/endpoint rechazó json_schema estricto; usa DELTORYX_PLANNER_STRUCTURED_OUTPUT=false "
                    "(o --no-structured-output) para caer a json_object."
                )
                checks.append(
                    {
                        "name": "structured_output_probe",
                        "status": "warning",
                        "detail": f"Falló sonda json_schema ({info_schema.get('http_status') or info_schema.get('error')}).",
                        "recommendation": msg,
                        **info_schema,
                    }
                )
                recommendations.append(msg)
        else:
            msg = f"Error consultando {base_url.rstrip('/')}/chat/completions para '{model}': {info_chat.get('error')}"
            checks.append(
                {
                    "name": "chat_completions_probe",
                    "status": "error",
                    "detail": msg,
                    **info_chat,
                }
            )
            recommendations.append(msg)
            checks.append(
                {
                    "name": "structured_output_probe",
                    "status": "skipped",
                    "detail": "Omitido porque falló la sonda básica de chat.",
                }
            )

    statuses = {c["status"] for c in checks}
    overall = "error" if "error" in statuses else ("warning" if "warning" in statuses else "ok")
    return {
        "status": overall,
        "provider": {
            "base_url": base_url,
            "model": model,
            "api_key_env": api_key_env,
            "offline": offline,
        },
        "checks": checks,
        "recommendations": recommendations,
        "remediation": format_capacity_remediation(cap["advisories"], recommended=cap["recommended"]),
    }
