"""Zero-dependency standard stdio MCP Server for Drama 3 Local Studio.

Speaks Model Context Protocol (JSON-RPC 2.0 over newline-delimited stdio) so any
MCP-compatible AI Agent (Antigravity, Claude Code, Codex, Cursor, Windsurf, etc.)
can inspect hardware, manage reference voices, synthesize 44.1 kHz WAV dialogue,
and release GPU VRAM cleanly without installing any extra packages.

Modes:
  1. Standalone (default): owns a local StudioManager in-process (0 MiB VRAM until
     synthesis; automatically unloads after idle timeout and on stdin EOF).
  2. Proxy (--server http://127.0.0.1:7860): forwards calls to an already-running
     Local Studio Web UI so human and Agent share the same live engine session.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import __version__
from .hardware import evaluate_plan_gib
from .manager import StudioManager
from .paths import DEFAULT_CACHE_DIR

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "drama3_hardware",
        "description": (
            "Read-only hardware probe (0 VRAM). Detects local NVIDIA CUDA GPU, free VRAM, "
            "available RAM, Windows commit headroom, and recommended Drama 3 tier (24/16/12/8 GiB)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {"type": "boolean", "default": False, "description": "Bypass 4s telemetry cache"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "drama3_plan",
        "description": (
            "Pure-CPU deterministic resource check matching study.engine_v2.plan. "
            "Computes slot layout, memory guards, lossless/W8 precision, and CLI flags for any PC."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "free_vram_gib": {"type": "number", "minimum": 0, "maximum": 4096},
                "available_ram_gib": {"type": "number", "minimum": 0, "maximum": 4096},
                "commit_headroom_gib": {"type": "number", "minimum": 0, "maximum": 4096},
                "target": {"type": ["integer", "null"], "enum": [24, 16, 12, 8, None]},
                "mode": {"type": "string", "enum": ["auto", "full", "A", "B2"], "default": "auto"},
                "gpu_slots": {"type": ["integer", "null"]},
                "warm_slots": {"type": ["integer", "null"]},
                "cache_gib": {"type": "integer", "default": 0, "minimum": 0},
            },
            "required": ["free_vram_gib", "available_ram_gib", "commit_headroom_gib"],
            "additionalProperties": False,
        },
    },
    {
        "name": "drama3_engine_status",
        "description": "Inspect current engine state, active tier/plan, loaded reference voice IDs, telemetry, and default output directory.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "drama3_list_voices",
        "description": "List locally imported reference voices available for role-based synthesis and 32-row prefix caching.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "drama3_import_voice",
        "description": (
            "Import an authorized local WAV/FLAC/OGG reference clip (3-15 s recommended) with its exact transcript. "
            "Normalizes to mono 44.1 kHz WAV and encodes via the official isolated same-GPU CUDA subprocess. "
            "Requires the synthesis engine to be unloaded first (pass unload_first=true to unload automatically)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 80},
                "transcript": {"type": "string", "minLength": 1, "maxLength": 500},
                "audio_path": {"type": "string", "description": "Absolute local path to WAV/FLAC/OGG file"},
                "unload_first": {"type": "boolean", "default": False, "description": "Unload loaded engine before encoding"},
            },
            "required": ["name", "transcript", "audio_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "drama3_synthesize",
        "description": (
            "One-shot atomic speech synthesis using study.engine_v2. Automatically loads the engine if idle, "
            "synthesizes all lines serially (max ~8.9 s / 192 frames per line; same-role lines reuse 32-row prefix snapshots), "
            "saves 44.1 kHz WAV + float32 NPY files, and returns exact local wav_path, duration_s, finish ('eos'|'length'), and rtf. "
            "12/16/24 GiB preserve FP8 precision. The 8 GiB tier uses lossy w8g128_all."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 100,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string", "minLength": 1, "maxLength": 500},
                            "role": {"type": ["string", "null"], "description": "Voice ID from drama3_list_voices, or null for default voice"},
                            "seed": {"type": "integer", "default": 1214, "minimum": 0},
                        },
                        "required": ["text"],
                    },
                },
                "target": {"type": ["integer", "null"], "enum": [24, 16, 12, 8, None]},
                "mode": {"type": "string", "enum": ["auto", "full", "A", "B2"], "default": "auto"},
                "output_dir": {"type": ["string", "null"], "description": "Optional absolute folder to save this batch"},
                "reload_if_needed": {"type": "boolean", "default": False},
                "unload_after": {"type": "boolean", "default": False, "description": "Stop this worker after synthesis to release its allocations"},
                "idle_unload_s": {"type": "number", "default": 120.0, "minimum": 0},
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
    {
        "name": "drama3_unload",
        "description": "Stop the engine worker to release its GPU and system allocations.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Studio proxy redirects are disabled")


def _local_studio(value: str) -> str:
    parsed = urlsplit(value)
    port = parsed.port
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not port
            or parsed.netloc != f"127.0.0.1:{port}" or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        raise ValueError("Expected http://127.0.0.1:<port> for a local Studio")
    return f"http://127.0.0.1:{port}"


def _http_json(base_url: str, path: str, method: str = "GET", payload: dict | None = None) -> dict:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        with opener.open(req, timeout=600.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw).get("detail", raw)
        except Exception:
            detail = raw
        raise RuntimeError(f"HTTP {err.code}: {detail}")


class MCPServer:
    """Stateless JSON-RPC 2.0 handler supporting direct StudioManager or HTTP proxy backend."""

    def __init__(self, *, manager: StudioManager | None = None, server_url: str | None = None):
        self.manager = manager
        self.server_url = _local_studio(server_url) if server_url else None
        if self.manager is None and self.server_url is None:
            self.manager = StudioManager()

    def close(self):
        if self.manager is not None:
            self.manager.shutdown()

    def _call_tool(self, name: str, args: dict) -> dict:
        args = dict(args or {})
        if self.server_url:
            return self._call_tool_proxy(name, args)
        assert self.manager is not None
        return self._call_tool_direct(name, args)

    def _call_tool_direct(self, name: str, args: dict) -> dict:
        m = self.manager
        assert m is not None
        if name == "drama3_hardware":
            return m.hardware(refresh=bool(args.get("refresh", False)))
        if name == "drama3_plan":
            return evaluate_plan_gib(
                float(args["free_vram_gib"]),
                float(args["available_ram_gib"]),
                float(args["commit_headroom_gib"]),
                target=args.get("target"),
                mode=args.get("mode", "auto"),
                gpu_slots=args.get("gpu_slots"),
                warm_slots=args.get("warm_slots"),
                cache_gib=int(args.get("cache_gib", 0)),
            )
        if name == "drama3_engine_status":
            return {"status": m.status(), "settings": m.get_settings()}
        if name == "drama3_list_voices":
            return {"voices": m.voices.list_voices(), "voices_dir": str(m.voices.root)}
        if name == "drama3_import_voice":
            if args.get("unload_first") and m.status()["state"] in ("ready", "error"):
                m.unload_engine()
            voice = m.import_voice_from_path(
                name=str(args["name"]),
                transcript=str(args["transcript"]),
                audio_path=str(args["audio_path"]),
            )
            return {"ok": True, "voice": voice}
        if name == "drama3_synthesize":
            return m.agent_synthesize(
                list(args["items"]),
                target=args.get("target"),
                mode=args.get("mode", "auto"),
                output_dir=args.get("output_dir"),
                auto_load=True,
                reload_if_needed=bool(args.get("reload_if_needed", False)),
                unload_after=bool(args.get("unload_after", False)),
                idle_unload_s=float(args.get("idle_unload_s", 120.0)),
            )
        if name == "drama3_unload":
            return {"ok": True, "status": m.unload_engine()}
        raise ValueError(f"Unknown tool: {name}")

    def _call_tool_proxy(self, name: str, args: dict) -> dict:
        base = self.server_url
        assert base is not None
        if name == "drama3_hardware":
            q = "?refresh=1" if args.get("refresh") else ""
            return _http_json(base, f"/api/hardware{q}")
        if name == "drama3_plan":
            return _http_json(base, "/api/plan", "POST", args)
        if name == "drama3_engine_status":
            return {"status": _http_json(base, "/api/engine/status"), "settings": _http_json(base, "/api/settings")}
        if name == "drama3_list_voices":
            return _http_json(base, "/api/voices")
        if name == "drama3_import_voice":
            if args.get("unload_first"):
                st = _http_json(base, "/api/engine/status")
                if st.get("state") in ("ready", "error"):
                    _http_json(base, "/api/engine/unload", "POST")
            src = Path(str(args["audio_path"]).strip().strip('"').strip("'")).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Reference audio file not found: {src}")
            b64 = base64.b64encode(src.read_bytes()).decode("ascii")
            return _http_json(base, "/api/voices", "POST", {
                "name": str(args["name"]),
                "transcript": str(args["transcript"]),
                "filename": src.name,
                "audio_base64": b64,
            })
        if name == "drama3_synthesize":
            return _http_json(base, "/api/agent/synthesize", "POST", {
                "items": list(args["items"]),
                "target": args.get("target"),
                "mode": args.get("mode", "auto"),
                "output_dir": args.get("output_dir"),
                "auto_load": True,
                "reload_if_needed": bool(args.get("reload_if_needed", False)),
                "unload_after": bool(args.get("unload_after", False)),
                "idle_unload_s": float(args.get("idle_unload_s", 120.0)),
            })
        if name == "drama3_unload":
            return _http_json(base, "/api/engine/unload", "POST")
        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, msg: dict) -> dict | None:
        method = msg.get("method")
        req_id = msg.get("id")
        is_notification = "id" not in msg or req_id is None

        if method == "notifications/initialized":
            return None
        if method == "ping":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "drama3-local-studio", "version": __version__},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                result = self._call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                }
            except BaseException as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                        "isError": True,
                    },
                }
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def _open_protocol_stdout():
    raw_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(raw_fd, "w", encoding="utf-8", buffering=1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Drama 3 Hybrid Local Studio — stdio MCP Server")
    parser.add_argument("--server", default=None, help="Optional running Web Studio URL (e.g. http://127.0.0.1:7860)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_DIR, help="Engine cache directory (standalone mode)")
    args = parser.parse_args()

    proto_out = _open_protocol_stdout()
    manager = None if args.server else StudioManager(cache_dir=args.cache)
    server = MCPServer(manager=manager, server_url=args.server)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                proto_out.write(json.dumps(err, ensure_ascii=False) + "\n")
                proto_out.flush()
                continue
            resp = server.handle_request(msg)
            if resp is not None:
                proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                proto_out.flush()
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
