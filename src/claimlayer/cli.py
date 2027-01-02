"""Command-line entry point for the live six-layer Gate."""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from claimlayer.semantic.models import SourceDocument
from claimlayer.v4 import verify_claim


def _load_cli_sources(args: argparse.Namespace) -> dict[str, Any]:
    docs: dict[str, SourceDocument] = {}
    if getattr(args, "sources_json", None):
        raw = json.loads(Path(args.sources_json).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            docs.update(raw)
        elif isinstance(raw, list):
            for idx, item in enumerate(raw, 1):
                did = str(item.get("document_id") or item.get("id") or f"doc_{idx}") if isinstance(item, dict) else f"doc_{idx}"
                if did in docs:
                    raise ValueError(f"Duplicate document_id: {did}")
                docs[did] = item
        else:
            raise ValueError("sources-json must contain an object or list")

    auto_idx = len(docs) + 1
    for item in getattr(args, "source", None) or ():
        if "=" in item:
            cand_id, body = item.split("=", 1)
            if re.fullmatch(r"[A-Za-z0-9_.:-]+", cand_id):
                docs[cand_id] = SourceDocument(document_id=cand_id, text=body, authority_rank=80, weight=1.0)
                continue
        did = f"doc_{auto_idx}"
        auto_idx += 1
        docs[did] = SourceDocument(document_id=did, text=item, authority_rank=80, weight=1.0)

    for fspec in getattr(args, "source_file", None) or ():
        if "=" in fspec and re.fullmatch(r"[A-Za-z0-9_.:-]+", fspec.split("=", 1)[0]):
            did, fpath_s = fspec.split("=", 1)
            fpath = Path(fpath_s)
        else:
            fpath = Path(fspec)
            did = fpath.stem or f"doc_{auto_idx}"
            auto_idx += 1
        docs[did] = {"document_id": did, "text": fpath.read_text(encoding="utf-8"),
                     "path": str(fpath), "kind": "file", "completeness": "complete_for_declared_scope"}

    return docs


def _cmd_verify_claim(args: argparse.Namespace) -> int:
    docs = _load_cli_sources(args)
    if not docs:
        print(
            json.dumps(
                {
                    "contract_version": "gate-layers-1",
                    "stage": "context", "code": "MISSING_SOURCES",
                    "explanation": "At least one source (--source, --source-file, or --sources-json) is required.",
                },
                indent=2,
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 3

    from .v4 import build_derivation_planner_model
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        print(json.dumps({"contract_version": "gate-layers-1", "stage": "infrastructure",
                          "code": "MISSING_PROVIDER_API_KEY", "message": f"Set {args.api_key_env}"}), file=sys.stderr)
        return 3
    model = build_derivation_planner_model(api_key, base_url=args.base_url, model=args.model,
                                           timeout=float(args.timeout), max_tokens=int(args.max_tokens),
                                           enable_thinking=bool(args.enable_thinking),
                                           reasoning_effort=getattr(args, "reasoning_effort", None))
    repair_model = None
    if getattr(args, "repair_model", None):
        repair_key_env = getattr(args, "repair_api_key_env", None) or args.api_key_env
        repair_api_key = os.environ.get(repair_key_env, "").strip()
        if not repair_api_key:
            print(json.dumps({"contract_version": "gate-layers-1", "stage": "infrastructure",
                              "code": "MISSING_REPAIR_PROVIDER_API_KEY", "message": f"Set {repair_key_env}"}), file=sys.stderr)
            return 3
        repair_model = build_derivation_planner_model(
            repair_api_key,
            base_url=getattr(args, "repair_base_url", None) or args.base_url,
            model=args.repair_model,
            timeout=float(args.timeout), max_tokens=int(args.max_tokens),
            enable_thinking=bool(getattr(args, "repair_enable_thinking", DEFAULT_PLANNER_ENABLE_THINKING)),
            reasoning_effort=getattr(args, "repair_reasoning_effort", None))
    result = verify_claim(docs, args.claim, model=model, repair_model=repair_model, as_of=args.as_of,
                          unit_profile=args.unit_profile, max_retries=int(args.max_retries),
                          structured_output=not bool(getattr(args, "no_structured_output", False)),
                          synthesis_mode=getattr(args, "synthesis_mode", "single"),
                          repair_synthesis_mode=getattr(args, "repair_synthesis_mode", None),
                          allow_fresh_task_on_escalation=bool(getattr(args, "allow_fresh_task_on_escalation", False)),
                          enforce_capacity=not bool(getattr(args, "allow_degraded_capacity", False)),
                          min_confidence_lower=getattr(args, "min_confidence_lower", None),
                          max_uncertainty_width=getattr(args, "max_uncertainty_width", None))
    rendered = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    if getattr(args, "out", None):
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    if result.trace.get("capacity_remediation"):
        print(result.trace["capacity_remediation"], file=sys.stderr)
    print(rendered)
    status = result.decision.payload["disposition"]
    if status in ("PASS", "INFORM"):
        # An objection that stands, or a missing datum, is shown with its calculation. It is not a success for a script.
        return 3 if result.decision.payload.get("claim_assessment") == "review_required" else 0
    if status == "RETRY":
        return 2
    return 3


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .v4.doctor import run_provider_doctor

    report = run_provider_doctor(
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
        corpus_chars=args.corpus_chars,
        max_source_chars=args.max_source_chars,
        offline=bool(args.offline),
    )
    if not args.json:
        print(f"Deltoryx Gate doctor -> status={report['status']} ({report['provider']['model']})", file=sys.stderr)
        for chk in report["checks"]:
            print(f"  [{chk['status'].upper()}] {chk['name']}: {chk['detail']}", file=sys.stderr)
        if report["remediation"]:
            print(report["remediation"], file=sys.stderr)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if report["status"] == "error" else 0


def _cmd_check_capacity(args: argparse.Namespace) -> int:
    from .v4.capacity import assess_capacity_envelope

    total_chars = args.corpus_chars or 0
    doc_count = args.document_count
    if args.source_file:
        doc_count = len(args.source_file)
        total_chars += sum(Path(p).stat().st_size for p in args.source_file if Path(p).is_file())
    out = assess_capacity_envelope(
        corpus_chars=total_chars,
        document_count=max(1, doc_count),
        estimated_claims=args.estimated_claims,
        max_source_chars=args.max_source_chars,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
        concurrency=args.concurrency,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
        model_context_window=args.model_context_window,
        http_timeout_seconds=args.http_timeout,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.strict and out["status"] == "insufficient":
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    from .v4.plan_synthesis import (
        DEFAULT_PLANNER_BASE_URL,
        DEFAULT_PLANNER_ENABLE_THINKING,
        DEFAULT_PLANNER_MAX_RETRIES,
        DEFAULT_PLANNER_MAX_TOKENS,
        DEFAULT_PLANNER_MODEL,
        DEFAULT_PLANNER_TIMEOUT,
    )
    parser = argparse.ArgumentParser(
        prog="deltoryx-gate",
        description="Deltoryx Gate — live six-layer verification",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vc = sub.add_parser("verify-claim", help="Verify a natural-language claim against corpus sources (v4)")
    p_vc.add_argument("--claim", "-c", required=True, help="Natural-language claim to contrast")
    p_vc.add_argument("--source", "-s", action="append", default=[], help="Source text as 'doc_id=text' or plain text")
    p_vc.add_argument("--source-file", "-f", action="append", default=[], help="Source file as 'doc_id=path' or path")
    p_vc.add_argument("--sources-json", type=Path, default=None, help="Path to JSON mapping/list of sources")
    p_vc.add_argument("--base-url", default=DEFAULT_PLANNER_BASE_URL, help="OpenAI-compatible endpoint base URL")
    p_vc.add_argument("--model", default=DEFAULT_PLANNER_MODEL, help="Planner model ID")
    p_vc.add_argument("--api-key-env", default="NVIDIA_API_KEY", help="Environment variable holding provider API key")
    p_vc.add_argument("--timeout", type=float, default=DEFAULT_PLANNER_TIMEOUT, help="Provider request timeout in seconds")
    p_vc.add_argument("--max-retries", type=int, default=DEFAULT_PLANNER_MAX_RETRIES, help="Bounded planner repair retries")
    p_vc.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=DEFAULT_PLANNER_ENABLE_THINKING,
                      help="Enable model thinking if supported (default: enabled)")
    p_vc.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None,
                      help="Optional reasoning effort budget for reasoning models")
    p_vc.add_argument("--as-of", default=None, help="Optional explicit reference date")
    p_vc.add_argument("--unit-profile", choices=("auto", "standard", "es", "physical"), default="auto",
                      help="Unit-label profile: 'auto' picks 'es' for Spanish text else 'standard'; 'physical' adds SI/clinical units")

    p_vc.add_argument("--max-tokens", type=int, default=DEFAULT_PLANNER_MAX_TOKENS, help="Planner output token budget")
    p_vc.add_argument("--repair-model", default=None, help="Optional escalated model ID for repair retries")
    p_vc.add_argument("--repair-base-url", default=None, help="Optional base URL for the escalated repair provider")
    p_vc.add_argument("--repair-api-key-env", default=None, help="Optional API key env var for the escalated repair provider")
    p_vc.add_argument("--repair-enable-thinking", action=argparse.BooleanOptionalAction, default=DEFAULT_PLANNER_ENABLE_THINKING,
                      help="Enable thinking on the escalated repair model (default: enabled)")
    p_vc.add_argument("--repair-reasoning-effort", choices=("low", "medium", "high"), default=None,
                      help="Optional reasoning effort on the escalated repair model")
    p_vc.add_argument("--synthesis-mode", choices=("single", "decomposed"), default="single",
                      help="Layer 4 synthesis mode: 'single' (one-shot) or 'decomposed' (2-stage)")
    p_vc.add_argument("--repair-synthesis-mode", choices=("single", "decomposed"), default=None,
                      help="Optional Layer 4 synthesis mode override on escalated repair retries")
    p_vc.add_argument("--allow-fresh-task-on-escalation", action="store_true",
                      help="Allow escalated repair model to reinterpret task instead of freezing attempt-1 task")
    p_vc.add_argument("--no-structured-output", action="store_true",
                      help="Disable strict json_schema constrained output and use json_object mode")
    p_vc.add_argument("--min-confidence-lower", type=float, default=None,
                      help="Optional [0,1] minimum confidence lower bound below which results escalate")
    p_vc.add_argument("--max-uncertainty-width", type=float, default=None,
                      help="Optional [0,1] maximum interval width (upper-lower) above which results escalate")
    p_vc.add_argument("--allow-degraded-capacity", action="store_true",
                      help="Run verification even when preflight detects insufficient capacity limits")
    p_vc.add_argument("--out", type=Path, default=None, help="Optional path to write JSON verification artifact")

    p_cc = sub.add_parser("check-capacity", help="Check whether model/token/timeout limits fit corpus workload")
    p_cc.add_argument("--corpus-chars", type=int, default=0, help="Total character count of source corpus")
    p_cc.add_argument("--document-count", type=int, default=1, help="Number of documents in corpus")
    p_cc.add_argument("--source-file", "-f", action="append", default=[], help="Source file path(s) to measure size")
    p_cc.add_argument("--estimated-claims", type=int, default=1, help="Planned claims per pass")
    p_cc.add_argument("--max-source-chars", type=int, default=24_000, help="Source excerpt budget per claim")
    p_cc.add_argument("--max-tokens", type=int, default=DEFAULT_PLANNER_MAX_TOKENS)
    p_cc.add_argument("--timeout", type=float, default=DEFAULT_PLANNER_TIMEOUT)
    p_cc.add_argument("--http-timeout", type=float, default=None)
    p_cc.add_argument("--max-retries", type=int, default=DEFAULT_PLANNER_MAX_RETRIES)
    p_cc.add_argument("--concurrency", type=int, default=2)
    p_cc.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=DEFAULT_PLANNER_ENABLE_THINKING)
    p_cc.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    p_cc.add_argument("--model-context-window", type=int, default=None)
    p_cc.add_argument("--strict", action="store_true", help="Exit 2 when status is insufficient")

    p_doc = sub.add_parser("doctor", help="Diagnose BYOK provider connectivity, json_schema support, and capacity limits")
    p_doc.add_argument("--base-url", default=DEFAULT_PLANNER_BASE_URL)
    p_doc.add_argument("--model", default=DEFAULT_PLANNER_MODEL)
    p_doc.add_argument("--api-key-env", default="NVIDIA_API_KEY")
    p_doc.add_argument("--timeout", type=float, default=DEFAULT_PLANNER_TIMEOUT)
    p_doc.add_argument("--max-tokens", type=int, default=DEFAULT_PLANNER_MAX_TOKENS)
    p_doc.add_argument("--max-retries", type=int, default=DEFAULT_PLANNER_MAX_RETRIES)
    p_doc.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=DEFAULT_PLANNER_ENABLE_THINKING)
    p_doc.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    p_doc.add_argument("--corpus-chars", type=int, default=0)
    p_doc.add_argument("--max-source-chars", type=int, default=24_000)
    p_doc.add_argument("--offline", action="store_true", help="Skip live HTTP probes; validate env & capacity locally")
    p_doc.add_argument("--json", action="store_true", help="Suppress stderr summary and emit JSON only on stdout")

    args = parser.parse_args(argv)
    if args.command == "check-capacity":
        return _cmd_check_capacity(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    return _cmd_verify_claim(args)


if __name__ == "__main__":
    raise SystemExit(main())
