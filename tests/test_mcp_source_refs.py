"""Unit tests for MCP server-side source_refs loading, path sandboxing, and provenance."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import types

import pytest


def _load_conversation():
    injected = []
    if "mcp" not in sys.modules:
        mcp_mod = types.ModuleType("mcp")
        server_mod = types.ModuleType("mcp.server")
        fastmcp_mod = types.ModuleType("mcp.server.fastmcp")
        fastmcp_mod.Context = object
        types_mod = types.ModuleType("mcp.types")
        types_mod.CallToolResult = object
        types_mod.TextContent = object
        types_mod.ToolAnnotations = object
        for name, mod in (
            ("mcp", mcp_mod),
            ("mcp.server", server_mod),
            ("mcp.server.fastmcp", fastmcp_mod),
            ("mcp.types", types_mod),
        ):
            sys.modules[name] = mod
            injected.append(name)
    try:
        path = Path(__file__).resolve().parents[1] / "integrations" / "mcp" / "conversation.py"
        spec = importlib.util.spec_from_file_location("mcp_conversation_test", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)


def test_source_refs_reads_valid_file_and_records_file_provenance(tmp_path):
    conv = _load_conversation()
    sub = tmp_path / "notes"
    sub.mkdir()
    txt = "Invoice A totals 1200 EUR.\n"
    (sub / "inv1.txt").write_text(txt, encoding="utf-8")

    merged, prov = conv.resolve_sources(
        sources=None,
        source_refs={"invoice": "notes/inv1.txt"},
        sources_dir=tmp_path,
    )
    assert merged == {"invoice": txt}
    assert prov == {
        "invoice": {
            "origin": "file",
            "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            "ref": "notes/inv1.txt",
        }
    }


def test_source_refs_disabled_without_sources_dir(tmp_path):
    conv = _load_conversation()
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="disabled"):
        conv.resolve_sources(None, {"doc": "a.txt"}, sources_dir=None)


def test_source_refs_blocks_escape_symlinks_binary_and_oversized(tmp_path):
    conv = _load_conversation()
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")

    # 1. Absolute path
    with pytest.raises(ValueError, match="Absolute"):
        conv.resolve_sources(None, {"doc": str(outside)}, sources_dir=root)

    # 2. Parent traversal ..
    with pytest.raises(ValueError, match="traversal"):
        conv.resolve_sources(None, {"doc": "../secret.txt"}, sources_dir=root)
    with pytest.raises(ValueError, match="traversal"):
        conv.resolve_sources(None, {"doc": "sub/../../secret.txt"}, sources_dir=root)

    # 3. Symlink file inside root pointing outside
    sym_file = root / "link.txt"
    sym_file.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlinks"):
        conv.resolve_sources(None, {"doc": "link.txt"}, sources_dir=root)

    # 4. Symlink directory inside root
    out_dir = tmp_path / "ext_dir"
    out_dir.mkdir()
    (out_dir / "data.txt").write_text("outside data", encoding="utf-8")
    (root / "dir_link").symlink_to(out_dir)
    with pytest.raises(ValueError, match="Symlinks"):
        conv.resolve_sources(None, {"doc": "dir_link/data.txt"}, sources_dir=root)

    # 5. Non-UTF-8 binary file
    (root / "bin.dat").write_bytes(b"\xff\xfe\x00\x01binary")
    with pytest.raises(ValueError, match="UTF-8"):
        conv.resolve_sources(None, {"doc": "bin.dat"}, sources_dir=root)

    # 6. Oversized file (> 64000 bytes)
    (root / "huge.txt").write_text("a" * (conv.MAX_SOURCE_FILE_BYTES + 1), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        conv.resolve_sources(None, {"doc": "huge.txt"}, sources_dir=root)

    # 7. Empty file
    (root / "empty.txt").write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        conv.resolve_sources(None, {"doc": "empty.txt"}, sources_dir=root)


def test_overlap_rejected_and_model_copied_warning_in_report(tmp_path):
    conv = _load_conversation()
    (tmp_path / "doc.txt").write_text("Original text.", encoding="utf-8")

    # Overlap rejected
    with pytest.raises(ValueError, match="Duplicate source name"):
        conv.resolve_sources(
            sources={"doc": "Copied text."},
            source_refs={"doc": "doc.txt"},
            sources_dir=tmp_path,
        )

    # Mixed sources: one file + one model_copied
    merged, prov = conv.resolve_sources(
        sources={"inline_doc": "Copied text."},
        source_refs={"file_doc": "doc.txt"},
        sources_dir=tmp_path,
    )
    assert set(merged) == {"inline_doc", "file_doc"}
    assert prov["file_doc"]["origin"] == "file"
    assert prov["inline_doc"]["origin"] == "model_copied"

    class _FakeBatch:
        run_id = "chat-prov"
        results = None
        record = {
            "inputs": {"claim": "ok"},
            "source_provenance": prov,
            "gate_result": {
                "verification": {"payload": {"derivation_status": "valid", "goals": []}},
                "decision": {"payload": {"disposition": "INFORM", "reasons": []}},
            },
        }

    rep = conv.report(_FakeBatch())
    assert rep["source_provenance"] == prov
    assert rep["source_warnings"] == [
        {
            "source": "inline_doc",
            "origin": "model_copied",
            "message": "El modelo ha copiado esta fuente. Gate no puede comprobar que sea idéntica al original.",
        }
    ]


def test_report_never_presents_assumed_data_as_supported():
    conv = _load_conversation()
    assumed = [{"claim_id": "p1", "concept": "prior stroke", "assumed_value": False}]

    def report(conditioned):
        record = {"inputs": {}, "gate_result": {
            "verification": {"payload": {"derivation_status": "valid", "goals": []}},
            "decision": {"payload": {"disposition": "INFORM", "answer_resolution": {"status": "supported"},
                                     "conditioned_on_assumptions": conditioned,
                                     "unmentioned_assumptions": assumed if conditioned else []}}}}
        return conv.report(types.SimpleNamespace(record=record, run_id="chat-x", results=[]))

    assert report(False)["resolution"] == "supported"
    conditional = report(True)
    assert conditional["resolution"] == "conditional_on_assumptions"
    assert conditional["unmentioned_assumptions"] == assumed
    assert "conditioned_on_assumptions is true" in conv.FINAL


def test_report_names_inferred_readings_and_unmentioned_data_takes_precedence():
    conv = _load_conversation()
    inferred = [{"claim_id": "p2", "concept": "elevated risk", "inferred_value": True, "basis_note": "enters the cavity"}]

    def report(**flags):
        record = {"inputs": {}, "gate_result": {
            "verification": {"payload": {"derivation_status": "valid", "goals": []}},
            "decision": {"payload": {"disposition": "INFORM", "answer_resolution": {"status": "supported"},
                                     "inferred_readings": inferred, **flags}}}}
        return conv.report(types.SimpleNamespace(record=record, run_id="chat-x", results=[]))

    only = report(conditioned_on_interpretation=True)
    assert only["resolution"] == "conditional_on_interpretation"
    assert only["inferred_readings"] == inferred
    both = report(conditioned_on_interpretation=True, conditioned_on_assumptions=True)
    assert both["resolution"] == "conditional_on_assumptions"
    assert "conditioned_on_interpretation is true" in conv.FINAL
