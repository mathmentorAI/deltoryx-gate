"""Install a private Deltoryx Gate MCP snapshot and register a local stdio client."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
BASE = (
    HOME / "Library/Application Support/Deltoryx Gate MCP"
    if sys.platform == "darwin"
    else HOME / ".local/share/deltoryx-gate-mcp"
)
KEY = "deltoryx-gate"
LEGACY_KEYS = ("deltoryx-lab", "opendeltoryx")


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def sources():
    if git(ROOT, "status", "--porcelain", "--", "src"):
        raise ValueError("A clean Gate source tree (src/) is required")
    rev = git(ROOT, "rev-parse", "--short", "HEAD")
    revisions = dict(platform=rev, gate=rev)
    files = [
        Path("integrations/mcp") / name
        for name in ("bridge.py", "automatic.py", "conversation.py", "card.html", "logo.png", "server.py")
    ]
    files.extend(Path(name) for name in git(ROOT, "ls-files", "src").splitlines())
    return revisions, files


def snapshot():
    revisions, files = sources()
    entry = Path("integrations/mcp/server.py")
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path).encode())
        digest.update(hashlib.sha256((ROOT / path).read_bytes()).digest())
    version = BASE / (revisions["gate"] + "-" + digest.hexdigest()[:12])
    version.mkdir(parents=True, exist_ok=True)
    for path in files:
        dst = version / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copyfile(ROOT / path, dst)
        if dst.read_bytes() != (ROOT / path).read_bytes():
            raise ValueError(f"Snapshot mismatch in {path}")
    if sources() != (revisions, files):
        raise ValueError("Gate changed during installation")
    (version / "lab-revisions.json").write_text(json.dumps(revisions))
    python = BASE / "venv/bin/python"
    if not python.exists():
        subprocess.run(["uv", "venv", python.parents[1], "--python", sys.executable], check=True)
    if subprocess.call([python, "-c", "import importlib.metadata as m;assert m.version('mcp')=='1.30.0'"], stderr=subprocess.DEVNULL):
        subprocess.run(["uv", "pip", "install", "--python", python, "mcp==1.30.0"], check=True)
    return str(python), str(version / entry)


def _is_recognized_legacy(previous):
    args = previous.get("args", [])
    cmd = previous.get("command", "")
    known_roots = (
        HOME / "Library/Application Support/Deltoryx Planner Lab",
        HOME / "Library/Application Support/OpenDeltoryx MCP",
        HOME / ".local/share/opendeltoryx-mcp",
    )
    if args == ["${PLUGIN_ROOT}/bin/deltoryx-lab-mcp"] and cmd == "python3":
        return True
    if len(args) >= 2 and args[0] == "-B":
        target = Path(args[1])
        return any(target.is_relative_to(r) for r in known_roots) and target.name in ("automatic.py", "server.py")
    return False


def json_client(path, command, migrate=False):
    if path.is_symlink():
        raise ValueError("Refusing to overwrite a symlink")
    old = path.read_bytes() if path.exists() else None
    data = json.loads(old) if old else {}
    servers = data.setdefault("mcpServers", {})
    migrated = False
    for legacy in LEGACY_KEYS:
        if legacy in servers:
            if not (_is_recognized_legacy(servers[legacy]) and migrate):
                raise ValueError(f"Existing {legacy} registration. Use --migrate-lab to replace a recognized installation.")
            del servers[legacy]
            migrated = True
    if migrated and old is not None:
        backup = path.with_suffix(".before-deltoryx-gate")
        if not backup.exists():
            backup.write_bytes(old)
    existing = servers.get(KEY)
    if existing and existing.get("command") != command["command"] and not migrate:
        raise ValueError("Another Deltoryx Gate registration exists")
    servers[KEY] = command
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False).encode())
    tmp = Path(f.name)
    try:
        if (path.read_bytes() if path.exists() else None) != old:
            raise RuntimeError("Client settings changed")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def codex_client(path, python, args, migrate=False):
    if path.is_symlink():
        raise ValueError("Refusing to overwrite a symlink")
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    parsed = tomllib.loads(old) if old.strip() else {}
    servers = parsed.get("mcp_servers", {})
    section_re = lambda k: re.compile(rf"(?ms)^\[mcp_servers\.{re.escape(k)}\]\n.*?(?=^\[|\Z)")
    text = old
    migrated = False
    for legacy in LEGACY_KEYS:
        if legacy in servers:
            if not (_is_recognized_legacy(servers[legacy]) and migrate):
                raise ValueError(f"Existing Codex {legacy} registration. Use --migrate-lab to replace it.")
            text = section_re(legacy).sub("", text)
            migrated = True
    if migrated and old:
        backup = path.with_suffix(".before-deltoryx-gate")
        if not backup.exists():
            backup.write_text(old, encoding="utf-8")
    block = (
        f"[mcp_servers.{KEY}]\n"
        f"command = {json.dumps(python)}\n"
        f"args = {json.dumps(args)}\n\n"
    )
    if KEY in servers:
        text = section_re(KEY).sub(block, text, count=1)
    else:
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + block
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def sync_skill(host):
    skill_src = ROOT / "skills/deltoryx-batch/SKILL.md"
    if not skill_src.exists():
        return
    targets = {
        "antigravity": HOME / ".gemini/config/plugins/deltoryx-lab/skills/deltoryx-batch/SKILL.md",
        "codex": HOME / ".codex/skills/deltoryx-batch/SKILL.md",
        "claude": HOME / ".claude/skills/deltoryx-batch/SKILL.md",
    }
    dst = targets.get(host)
    if dst:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(skill_src, dst)


def install(host, migrate=False, sources_dir=None):
    os.umask(0o077)
    python, entry = snapshot()
    args = ["-B", entry, "--host", host]
    if sources_dir is not None:
        sd = Path(sources_dir)
        if sd.is_symlink() or not sd.is_dir():
            raise ValueError(f"--sources-dir must be an existing non-symlink directory: {sources_dir}")
        args.extend(["--sources-dir", str(sd.resolve())])
    if host == "codex":
        path = Path(os.environ.get("CODEX_HOME", HOME / ".codex")) / "config.toml"
        codex_client(path, python, args, migrate)
    else:
        plugin = HOME / ".gemini/config/plugins/deltoryx-lab/mcp_config.json"
        if host == "claude":
            path = HOME / "Library/Application Support/Claude/claude_desktop_config.json"
        elif plugin.exists():
            path = plugin
        else:
            path = HOME / ".gemini/antigravity/mcp_config.json"
        json_client(path, dict(command=python, args=args), migrate)
    sync_skill(host)
    print(entry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host", choices=["claude", "antigravity", "codex"])
    parser.add_argument("--migrate-lab", action="store_true", help="Back up and replace a recognized legacy registration")
    parser.add_argument("--sources-dir", type=Path, default=None, help="Optional fixed directory for server-read source_refs")
    args = parser.parse_args()
    install(args.host, args.migrate_lab, args.sources_dir)
