"""One live Gate call, with the Claude host supplying model completions."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT
BASE = ROOT / ".build" / "deltoryx-gate-mcp"
CASES = {
    "invoice": ("Invoice A totals 1200 EUR. A credit of 200 EUR must be subtracted from invoice A.",
                "What balance is due on invoice A in EUR?", "The balance due on invoice A is 1000 EUR."),
    "quote": ("Order B includes 12 seats at 50 EUR per seat. A fixed discount of 40 EUR applies once to the whole order.",
              "What is the total for order B after the discount in EUR?", "Order B costs 600 EUR after the discount."),
}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def revision(directory):
    manifest = ROOT / "lab-revisions.json"
    if manifest.exists() and not (ROOT / ".git").exists():
        return json.loads(manifest.read_text())["gate" if directory == GATE else "platform"]
    return subprocess.check_output(["git", "-C", directory, "rev-parse", "--short", "HEAD"], text=True).strip()


class LiveModel:
    timeout = 1200
    identity = {"provider": "Anthropic", "model": "Claude (host-managed)", "adapter": "claude-live-1"}

    def __init__(self, path, transport):
        self.path = path
        self.identity = dict(self.identity, transport=transport)
        self.calls = []
        self.blocked = None

    def complete(self, system_prompt, payload, response_format=None):
        if self.blocked:
            raise ConnectionError(self.blocked)
        token = secrets.token_hex(16)
        n = len(self.calls) + 1
        request = dict(id=token, system_prompt=system_prompt, payload=payload,
                       response_format=response_format)
        filename = f"request-{n}.json"
        save(self.path / filename, request)
        self.calls.append({"request": filename, "id": token})
        item = self.exchange(request, filename)
        if not (self.path / (token + ".json")).exists():
            save(self.path / (token + ".json"), item)
        self.calls[-1]["response"] = token + ".json"
        if item["id"] != token or item.get("error"):
            self.blocked = item.get("error") or "Mismatched exchange"
            raise ConnectionError(self.blocked)
        raw = item["raw"].strip()
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S)
        parsed = json.loads(match[1] if match else raw)
        return dict(output=parsed, response_model=item.get("model"),
                    usage=item.get("usage") or {}, provider_response=item)

    def exchange(self, request, filename):
        token = request["id"]
        save(self.path / "pending.json", {"file": filename, "id": token})
        print(self.path / filename, flush=True)
        reply = self.path / f"{token}.json"
        deadline = time.monotonic() + self.timeout
        try:
            while not reply.exists():
                if time.monotonic() > deadline or (self.path / "stop.txt").exists():
                    self.blocked = "Claude unavailable or exchange stopped"
                    raise ConnectionError(self.blocked)
                time.sleep(0.25)
            item = json.loads(reply.read_text())
            return item
        finally:
            (self.path / "pending.json").unlink(missing_ok=True)


def submit(path, item):
    current = json.loads((path / "pending.json").read_text())
    if item.get("id") != current["id"] or not (item.get("error") or isinstance(item.get("raw"), str)):
        raise ValueError("Expected the current live response with its exact ID")
    dest = path / (current["id"] + ".json")
    tmp = path / secrets.token_hex(12)
    tmp.write_text(json.dumps(item, allow_nan=False))
    try:
        os.link(tmp, dest)
    finally:
        tmp.unlink()


def run(case, transport, factory=LiveModel, *, inputs=None, parent_run=None, source_provenance=None):
    sys.path.insert(0, str(GATE / "src"))
    from claimlayer.v4.planner import verify_claim, DERIVATION_PLANNER_PROMPT_VERSION

    path = BASE / (case + "-" + secrets.token_hex(16 if transport == "conversation" else 5))
    path.mkdir(parents=True, mode=0o700)
    model = factory(path, transport)
    if inputs is None:
        source, question, claim = CASES[case]
        inputs = dict(sources={"invoice_record": source}, claim=claim,
                  objective=dict(question=question, value_type="number"), response_kind="answer")
    config = dict(max_retries=2, structured_output=True, min_confidence_lower=None,
                  max_uncertainty_width=None, enforce_capacity=True)
    record = dict(platform=revision(ROOT), gate=revision(GATE), prompt=DERIVATION_PLANNER_PROMPT_VERSION,
                  provider=model.identity, thinking=None, max_tokens=None, parameters=config,
                  schema_delivery="in prompt, no enforced decoding", inputs=inputs, calls=model.calls)
    if source_provenance is not None:
        record["source_provenance"] = source_provenance
    if parent_run:
        record["parent_run"] = parent_run
    save(path / "run.json", record)
    try:
        result = verify_claim(**inputs, model=model, **config)
        if model.blocked:
            record["infrastructure_block"] = model.blocked
        else:
            record["gate_result"] = result.to_dict()
    except Exception as exc:
        if model.blocked:
            record["infrastructure_block"] = model.blocked
        else:
            record["execution_error"] = str(exc)
            raise
    finally:
        save(path / "receipt.json", record)
        if transport not in ("automatic", "conversation"):
            print(path / "receipt.json", flush=True)
    return path, record


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--transport", choices=["artifact", "mcp"], default="artifact")
    parser.add_argument("--reply", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.reply:
        if not args.run or args.run.resolve().parent != BASE.resolve():
            parser.error("Provide the live run directory")
        submit(args.run, json.loads(args.reply.read_text()))
    else:
        run(args.case, args.transport)
