# Deltoryx Gate MCP Server

Local stdio MCP server for **Deltoryx Gate 4.0.0** (`deltoryx-gate`). The connected host model acts as the live planner (`deltoryx_plan`), while the local Deltoryx Gate kernel (`claimlayer`) verifies grounding, dimensional units, arithmetic derivations, and reliability grades (`A`–`E` or `ESCALATE`).

## Features
- **Zero external API keys:** uses the active conversation model in Antigravity, Codex, or Claude Desktop.
- **Concurrent isolated sessions:** supports up to 32 simultaneous audits keyed by `session_id` (recommended: rolling pipeline of 5 concurrent subagents for batch evaluations).
- **Token-saving compaction:** omits unchanged static schema/catalog/source fields on repair and review turns within the same session.
- **Input limit:** up to 64,000 characters across question, claim, and 1–12 named sources.

## Installation

Install an immutable snapshot from this repository and register your host client:

```bash
python3 integrations/mcp/install.py antigravity --migrate-lab
python3 integrations/mcp/install.py codex --migrate-lab
python3 integrations/mcp/install.py claude --migrate-lab
```

Restart the host client (or start a new session) so it loads the registered `deltoryx-gate` MCP server.

## Testing

```bash
python3 -m unittest integrations/mcp/test_mcp.py -v
```
