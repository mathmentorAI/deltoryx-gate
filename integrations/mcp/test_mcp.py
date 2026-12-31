"""Contract and concurrency unit tests for Deltoryx Gate MCP."""
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from conversation import AuditHistory, MAX_CONCURRENT_SESSIONS, URI, compact_request, register, validate
from install import codex_client, json_client

ENTRY = HERE / "server.py"


class ContractTests(unittest.TestCase):
    def test_require_evidence(self):
        for sources in [{}, {"a": " "}, {"a": "a" * 64001}]:
            with self.assertRaises(ValueError):
                validate("q", "a", sources, "number")

    def test_preserve_sources(self):
        sources = {"doc A": " «€»\n", "doc B": "literal"}
        self.assertEqual(validate("q", "a", sources, "text")["sources"], sources)

    def test_isolated_original_inputs(self):
        history = AuditHistory()
        inputs = validate("q", "a", {"note": "exact\ntext"}, "number")
        inputs.update(unit_profile="physical", response_kind="abstention")
        history.remember("first", inputs)
        alternative, _ = history.alternative("first", "b")
        self.assertEqual(alternative, dict(inputs, response_kind="answer", claim="b"))
        alternative["sources"].clear()
        self.assertEqual(history.alternative("first", "c")[0]["sources"], inputs["sources"])

    def test_compaction_deduplicates_static_fields(self):
        cache = {}
        req1 = {
            "id": "r1",
            "system_prompt": "planner prompt",
            "response_format": {"type": "json_schema", "json_schema": {"name": "gate_layers_derivation_plan"}},
            "payload": {"claim": "c", "sources": [{"document_id": "d1", "text": "t"}], "units": ["mg"]},
        }
        c1, u1 = compact_request(req1, cache)
        self.assertEqual(u1, [])
        req2 = dict(req1, id="r2", payload=dict(req1["payload"], repair_feedback={"issues": []}))
        c2, u2 = compact_request(req2, cache)
        self.assertIn("system_prompt", u2)
        self.assertIn("payload.sources", u2)
        self.assertNotIn("system_prompt", c2)

    def test_interleaved_concurrent_sessions_are_isolated(self):
        class FakeServer:
            def __init__(self):
                self.tools = {}
            def tool(self, **kwargs):
                def dec(fn):
                    self.tools[fn.__name__] = fn
                    return fn
                return dec
            def resource(self, *args, **kwargs):
                return lambda fn: fn

        class FakeBatch:
            def __init__(self, cases, inputs=None, source_provenance=None):
                self.cases = cases
                self.inputs = inputs
                self.parent_run = None
                self.token = secrets.token_hex(16)
                self.deadline = time.monotonic() + 600
                self.finished = False
                self.step = 0
                self.run_id = f"run-{self.token[:8]}"
                self.record = None
            def start(self):
                pass
            def envelope(self):
                if self.finished:
                    return json.dumps({"session": self.token, "state": "done", "results": []})
                req = {
                    "id": f"req-{self.step}",
                    "system_prompt": "planner prompt",
                    "response_format": {"type": "json_schema", "json_schema": {"name": "gate_layers_derivation_plan"}},
                    "payload": {"claim": self.inputs["claim"], "sources": [{"document_id": "d", "text": self.inputs["sources"]["d"]}]},
                }
                return json.dumps({"session": self.token, "state": "request", "request": req})
            def submit(self, item):
                self.step += 1
                if self.step >= 2:
                    self.finished = True
                    self.record = {
                        "inputs": self.inputs,
                        "gate_result": {
                            "verification": {"payload": {"derivation_status": "valid", "issues": [], "goals": []}},
                            "decision": {"payload": {"disposition": "INFORM", "answer_resolution": {"status": "supported"}}},
                        },
                    }

        server = FakeServer()
        register(server, FakeBatch)
        ctx = SimpleNamespace(session=SimpleNamespace(client_params=SimpleNamespace(
            capabilities=SimpleNamespace(sampling=None, extensions={})
        )))
        r1 = json.loads(server.tools["deltoryx_verify"]("q1", "c1", "number", ctx, sources={"d": "src1"}))
        r2 = json.loads(server.tools["deltoryx_verify"]("q2", "c2", "number", ctx, sources={"d": "src2"}))
        self.assertNotEqual(r1["session"], r2["session"])
        p2 = json.loads(server.tools["deltoryx_plan"](r2["session"], "req-0", {"facts": [], "goals": []}, "flash"))
        p1 = json.loads(server.tools["deltoryx_plan"](r1["session"], "req-0", {"facts": [], "goals": []}, "flash"))
        self.assertEqual(p2["request"]["payload"]["claim"], "c2")
        self.assertEqual(p1["request"]["payload"]["claim"], "c1")
        server.tools["deltoryx_plan"](r1["session"], "req-1", {"facts": [], "goals": []}, "flash")
        server.tools["deltoryx_plan"](r2["session"], "req-1", {"facts": [], "goals": []}, "flash")
        self.assertEqual(server.tools["deltoryx_report"](r1["session"], "es").structuredContent["inputs"]["claim"], "c1")
        self.assertEqual(server.tools["deltoryx_report"](r2["session"], "es").structuredContent["inputs"]["claim"], "c2")
        for i in range(MAX_CONCURRENT_SESSIONS):
            server.tools["deltoryx_verify"](f"qx{i}", f"cx{i}", "number", ctx, sources={"d": "s"})
        with self.assertRaisesRegex(ValueError, "Too many concurrent audits"):
            server.tools["deltoryx_verify"]("q_over", "c_over", "number", ctx, sources={"d": "s"})

    def test_installer_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mcp_config.json"
            original = {"mcpServers": {"other": {"command": "x"}, "deltoryx-lab": {"command": "python3", "args": ["${PLUGIN_ROOT}/bin/deltoryx-lab-mcp"]}}}
            p.write_text(json.dumps(original))
            cmd = {"command": "python", "args": ["-B", "server.py", "--host", "antigravity"]}
            with self.assertRaises(ValueError):
                json_client(p, cmd, migrate=False)
            json_client(p, cmd, migrate=True)
            data = json.loads(p.read_text())
            self.assertEqual(data["mcpServers"], {"other": {"command": "x"}, "deltoryx-gate": cmd})

            toml_p = Path(tmp) / "config.toml"
            toml_p.write_text('[features]\nmulti_agent = true\n')
            codex_client(toml_p, "/venv/python", ["-B", "server.py", "--host", "codex"], migrate=True)
            self.assertIn("[mcp_servers.deltoryx-gate]", toml_p.read_text())


class Confirmation(unittest.TestCase):
    """Only the person can settle what the documents do not state."""
    def setUp(self):
        absent = {"link": "reading", "level": "unconfirmed", "reason": "not_mentioned", "concept": "saturday delivery"}
        cited = {"link": "rule", "level": "cited", "reason": "formula_from_cited_rule"}
        guess = {"link": "reading", "level": "inferred", "reason": "inferred", "concept": "elevated risk", "quote": "x"}
        gap = {"link": "completeness", "level": "open", "reason": "rule_missing", "quote": "y", "note": "z"}
        self.items = [cited, absent, guess]
        assurance = {"level": "unconfirmed", "decided_by": [absent], "pending": [absent, guess], "contradicted": False,
                     "items": self.items, "unused": [], "not_examined": ["completeness"]}
        self.gap = gap
        tools = self.tools = {}

        class Server:
            def tool(self, **kwargs):
                return lambda fn: tools.setdefault(fn.__name__, fn)
            def resource(self, *args, **kwargs):
                return lambda fn: fn

        class Batch:
            def __init__(self, cases, inputs=None, source_provenance=None):
                self.token, self.run_id = secrets.token_hex(16), "chat-" + "a" * 32
                self.deadline, self.finished, self.parent_run = time.monotonic() + 600, True, None
                self.path = Path(tempfile.mkdtemp())
                self.record = {"inputs": inputs, "gate_result": {
                    "verification": {"payload": {"derivation_status": "valid", "issues": [], "goals": []}},
                    "decision": {"payload": {"disposition": "INFORM", "assurance": assurance}}}}
                Batch.last = self
            def start(self):
                pass
            def envelope(self):
                return json.dumps({"session": self.token, "state": "done", "results": []})

        self.batch = Batch
        register(Server(), Batch)
        ctx = SimpleNamespace(session=SimpleNamespace(client_params=SimpleNamespace(
            capabilities=SimpleNamespace(sampling=None, extensions=None))))
        self.session = json.loads(tools["deltoryx_verify"]("q", "c", "number", ctx, sources={"d": "s"}))["session"]

    def test_each_item_needs_its_own_code_and_the_model_never_sees_one(self):
        shown = self.tools["deltoryx_report"](self.session, "es")
        codes, run = shown.meta["deltoryx/confirmation"], shown.structuredContent["run"]
        self.assertEqual(shown.structuredContent["resolution"], "unconfirmed")
        self.assertEqual(len(codes), 2)
        for code in codes.values():
            self.assertNotIn(code, shown.content[0].text)
            self.assertNotIn(code, json.dumps(shown.structuredContent))
        with self.assertRaises(ValueError):
            self.tools["deltoryx_confirm"](run, ["0" * 8])
        absent, guess = sorted(codes, key=int)
        first = self.tools["deltoryx_confirm"](run, [codes[absent]])
        self.assertEqual(first.structuredContent["resolution"], "inferred")
        self.assertEqual(list(first.meta["deltoryx/confirmation"]), [guess])
        done = self.tools["deltoryx_confirm"](run, [first.meta["deltoryx/confirmation"][guess]])
        self.assertEqual(done.structuredContent["resolution"], "cited")
        self.assertEqual([i["concept"] for i in done.structuredContent["confirmed_by_person"]],
                         ["saturday delivery", "elevated risk"])
        self.assertIsNone(done.meta)
        saved = json.loads((self.batch.last.path / "confirmation.json").read_text())
        self.assertEqual((saved["run"], saved["resolution"], len(saved["items"])), (run, "cited", 2))

    def test_a_missing_rule_cannot_be_confirmed_away(self):
        self.items.append(self.gap)
        shown = self.tools["deltoryx_report"](self.session, "es")
        codes = shown.meta["deltoryx/confirmation"]
        self.assertEqual(len(codes), 2)
        done = self.tools["deltoryx_confirm"](shown.structuredContent["run"], list(codes.values()))
        self.assertEqual(done.structuredContent["resolution"], "open")
        self.assertEqual([i["reason"] for i in done.structuredContent["assurance"]["pending"]], ["rule_missing"])

    def test_guessing_a_code_is_blocked(self):
        shown = self.tools["deltoryx_report"](self.session, "es")
        for _ in range(3):
            with self.assertRaises(ValueError):
                self.tools["deltoryx_confirm"](shown.structuredContent["run"], ["bad"])
        with self.assertRaises(ValueError):
            self.tools["deltoryx_confirm"](shown.structuredContent["run"], list(shown.meta["deltoryx/confirmation"].values()))


class Card(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_card_script_parses(self):
        page = (HERE / "card.html").read_text(encoding="utf-8")
        start = page.index(">", page.index("<script")) + 1
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "card.js"
            script.write_text(page[start:page.rindex("</script>")], encoding="utf-8")
            done = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-300:])


class StdioClients(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_discovery(self):
        for host in ("codex", "antigravity", "claude"):
            with self.subTest(host=host):
                async with stdio_client(StdioServerParameters(command=sys.executable, args=["-B", str(ENTRY), "--host", host])) as streams:
                    async with ClientSession(*streams) as client:
                        info = await client.initialize()
                        tools = {t.name: t for t in (await client.list_tools()).tools}
                        self.assertEqual(info.serverInfo.name, "deltoryx-gate")
                        self.assertEqual(sorted(tools), ["deltoryx_alternative", "deltoryx_confirm", "deltoryx_plan", "deltoryx_report", "deltoryx_verify"])
                        uri = tools["deltoryx_report"].meta["ui"]["resourceUri"]
                        self.assertEqual(uri, URI)
                        page = (await client.read_resource(uri)).contents[0]
                        self.assertEqual(page.mimeType, "text/html;profile=mcp-app")
                        self.assertIn("ui/initialize", page.text)
                        self.assertNotIn("LOGO_DATA", page.text)


if __name__ == "__main__":
    unittest.main()
