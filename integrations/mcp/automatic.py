"""Claude Desktop stdio server. Challenges and proposals only travel in memory."""
import json
import os
import queue
import secrets
import threading
import time

from bridge import CASES, LiveModel, run


class Batch:
    def __init__(self, cases, inputs=None, source_provenance=None):
        self.parent_run = None
        self.inputs = inputs
        self.source_provenance = source_provenance
        self.record = None
        self.cases = cases
        self.token = secrets.token_hex(16)
        self.lock = threading.Condition()
        self.pending = None
        self.replies = queue.Queue(maxsize=1)
        self.results = []
        self.finished = False
        self.started = False
        self.deadline = time.monotonic() + 900


    def start(self):
        with self.lock:
            if self.started:
                raise ValueError("Already started")
            self.started = True
            self.deadline = time.monotonic() + 600
            threading.Thread(target=self.worker, daemon=True).start()

    def envelope(self):
        with self.lock:
            if not self.lock.wait_for(lambda: self.finished or self.pending, timeout=20):
                raise TimeoutError("Gate did not prepare a challenge")
            if self.finished:
                data = dict(state="done", results=self.results)
            else:
                data = dict(state="request", request=self.pending)
            return json.dumps(dict(session=self.token, **data), ensure_ascii=False,
                              separators=(",", ":"), allow_nan=False)

    def submit(self, item):
        with self.lock:
            if not self.pending or item.get("id") != self.pending["id"]:
                raise ValueError("No matching live request")
            if not item.get("error") and not isinstance(item.get("raw"), str):
                raise ValueError("Missing raw response")
            self.pending = None
            self.replies.put_nowait(item)

    def worker(self):
        batch = self

        class AutomaticModel(LiveModel):
            def exchange(self, request, filename):
                with batch.lock:
                    batch.pending = request
                    batch.lock.notify_all()
                try:
                    item = batch.replies.get(timeout=max(0, min(300, batch.deadline - time.monotonic())))
                    return item
                except queue.Empty:
                    with batch.lock:
                        batch.pending = None
                    return dict(id=request["id"], error="Artifact response timeout")

        try:
            for case in self.cases:
                if self.inputs is not None:
                    path, record = run(case, "conversation", AutomaticModel, inputs=self.inputs,
                                       parent_run=self.parent_run, source_provenance=self.source_provenance)
                    self.record = record
                    self.run_id = path.name
                    self.path = path
                    break
                path, record = run(case, "automatic", AutomaticModel)
                if "infrastructure_block" in record:
                    self.results.append(dict(case=case, blocked=record["infrastructure_block"]))
                    break
                g = record["gate_result"]
                goals = g["verification"]["payload"]["goals"]
                self.results.append(dict(case=case, run=path.name, calls=len(record["calls"]),
                                         goals=[{k: goal.get(k) for k in ("formal_comparison","conclusion")}
                                                for goal in goals]))
        except Exception as exc:
            self.results.append(dict(blocked=f"{type(exc).__name__}: {exc}"))
        finally:
            with self.lock:
                self.finished = True
                self.lock.notify_all()
                self.deadline = time.monotonic() + (600 if self.inputs else 30)


_current = None
_guard = threading.Lock()


def checked(session):
    with _guard:
        if not _current or not secrets.compare_digest(_current.token, session):
            raise ValueError("Unknown session")
        if time.monotonic() > _current.deadline:
            raise ValueError("Expired session")
        return _current


def deltoryx_start() -> str:
    """Prepare a fresh two-case synthetic Gate test. No input files or credentials."""
    global _current
    with _guard:
        if _current and not _current.finished and time.monotonic() < _current.deadline:
            raise ValueError("A batch is already pending")
        batch = _current = Batch(list(CASES))
        batch.start()
    return batch.envelope()


def deltoryx_next(session: str, poll: int = 0) -> str:
    """Request the current challenge or final results. Never reuse cached replies."""
    return checked(session).envelope()


# FastMCP pre-parses JSON strings for union annotations. Keep raw strictly str.
def deltoryx_submit(session: str, id: str, raw: str = "",
                    model: str | None = None, usage: dict | None = None,
                    error: str | None = None) -> str:
    """Deliver one unmodified native Claude reply for a pending challenge."""
    if len(raw) > 1048576:
        raise ValueError("Oversized response")
    item = dict(id=id, raw=raw, model=model, usage=usage)
    if error:
        item["error"] = error
    batch = checked(session)
    batch.submit(item)
    return batch.envelope()


if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP
    os.umask(0o077)
    server = FastMCP("deltoryx-lab")
    for tool in (deltoryx_start, deltoryx_next, deltoryx_submit):
        server.tool()(tool)
    from conversation import register
    register(server, Batch)
    server.run(transport="stdio")
