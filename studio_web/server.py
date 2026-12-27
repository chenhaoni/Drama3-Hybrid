"""FastAPI application for Drama 3 Local Studio Web UI."""
import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import queue
import uuid

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .hardware import evaluate_plan_gib
from .manager import BusyError, StudioManager
from .paths import (
    ROOT,
    NOTICE_FILE,
    STATIC_DIR,
    browse_folder_dialog,
    detect_showcase_dir,
    open_in_explorer,
)


class PlanRequest(BaseModel):
    free_vram_gib: float = Field(..., ge=0, le=4096)
    available_ram_gib: float = Field(..., ge=0, le=4096)
    commit_headroom_gib: float = Field(..., ge=0, le=4096)
    target: int | None = None
    mode: str = "auto"
    gpu_slots: int | None = None
    warm_slots: int | None = None
    cache_gib: int = Field(0, ge=0, le=512)


class SettingsUpdateRequest(BaseModel):
    output_dir: str = Field(..., min_length=1, max_length=500)


class OpenFolderRequest(BaseModel):
    batch_id: str | None = None
    target: str = "outputs"  # "outputs" | "voices"


class VoiceImportRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    transcript: str = Field(..., min_length=1, max_length=500)
    filename: str = "upload.wav"
    audio_base64: str = Field(..., min_length=8)


class VoiceUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    transcript: str | None = Field(default=None, min_length=1, max_length=500)


class EngineLoadRequest(BaseModel):
    target: int | None = None
    mode: str = "auto"
    gpu_slots: int | None = None
    warm_slots: int | None = None
    cache_gib: int = Field(0, ge=0, le=512)
    voice_ids: list[str] | None = None
    strict_hits: bool = False


class DialogueLine(BaseModel):
    id: str | None = None
    text: str = Field(..., min_length=1, max_length=500)
    role: str | None = None
    seed: int = Field(1214, ge=0, lt=2**31)


class GenerateRequest(BaseModel):
    items: list[DialogueLine] = Field(..., min_length=1, max_length=100)
    output_dir: str | None = None


class AgentSynthesizeRequest(BaseModel):
    items: list[DialogueLine] = Field(..., min_length=1, max_length=100)
    target: int | None = None
    mode: str = "auto"
    gpu_slots: int | None = None
    warm_slots: int | None = None
    cache_gib: int = Field(0, ge=0, le=512)
    output_dir: str | None = None
    auto_load: bool = True
    reload_if_needed: bool = False
    unload_after: bool = False
    idle_unload_s: float = Field(120.0, ge=0.0, le=3600.0)
    strict_hits: bool = False


def create_app(
    manager: StudioManager | None = None,
    *,
    showcase_dir: Path | None = None,
    browse_fn=None,
    open_folder_fn=None,
) -> FastAPI:
    studio = manager or StudioManager()
    resolved_showcase = showcase_dir if showcase_dir is not None else detect_showcase_dir()
    _browse = browse_fn or browse_folder_dialog
    _open_folder = open_folder_fn or open_in_explorer

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            studio.shutdown()

    app = FastAPI(
        title="Drama 3 Hybrid Local Studio",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.manager = studio

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # The local API controls a worker and writes files with the user's permissions.
        port = request.scope["server"][1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update({"127.0.0.1", "localhost"})
        host = request.headers.get("host", "").lower()
        origin = request.headers.get("origin")
        site = request.headers.get("sec-fetch-site")
        if host not in hosts or (origin and origin.lower() != f"http://{host}"):
            return PlainTextResponse("Use the local Studio address.", status_code=403)
        if site and site not in {"none", "same-origin"} and request.method != "GET":
            return PlainTextResponse("Open Studio directly before making changes.", status_code=403)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if resolved_showcase and resolved_showcase.is_dir():
        app.mount("/guide", StaticFiles(directory=str(resolved_showcase), html=True), name="guide")

    @app.get("/", response_class=HTMLResponse)
    def index():
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=500, detail="Missing studio UI index.html")
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health():
        st = studio.status()
        guide = resolved_showcase if (resolved_showcase and resolved_showcase.is_dir()) else None

        def _guide_if(rel: str) -> str | None:
            return f"/guide/{rel}" if (guide and (guide / rel).is_file()) else None

        return {
            "ok": True,
            "version": __version__,
            "engine_state": st["state"],
            "cache": st["cache"],
            "settings": studio.get_settings(),
            "guide_docs_zh": _guide_if("docs/start.html"),
            "guide_docs_en": _guide_if("en/docs/start.html"),
        }

    @app.get("/api/settings")
    def get_settings():
        return studio.get_settings()

    @app.put("/api/settings")
    def update_settings(req: SettingsUpdateRequest):
        try:
            return {"ok": True, "settings": studio.set_output_dir(req.output_dir)}
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to update output directory: {exc}")

    @app.post("/api/settings/browse")
    def browse_output_dir():
        try:
            current = studio.get_settings()["output_dir"]
            picked = _browse(current)
            if not picked:
                return {"ok": True, "cancelled": True, "settings": studio.get_settings()}
            settings = studio.set_output_dir(picked)
            return {"ok": True, "cancelled": False, "settings": settings}
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Folder picker failed: {exc}")

    @app.post("/api/settings/open-folder")
    def open_folder(req: OpenFolderRequest):
        try:
            if req.target == "voices":
                folder = studio.voices.root
            else:
                folder = studio.get_batch_dir(req.batch_id)
            _open_folder(folder)
            return {"ok": True, "path": str(folder)}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/hardware")
    def hardware(refresh: bool = Query(False)):
        return studio.hardware(refresh=refresh)

    @app.post("/api/plan")
    def plan_endpoint(req: PlanRequest):
        return evaluate_plan_gib(
            req.free_vram_gib,
            req.available_ram_gib,
            req.commit_headroom_gib,
            target=req.target,
            mode=req.mode,
            gpu_slots=req.gpu_slots,
            warm_slots=req.warm_slots,
            cache_gib=req.cache_gib,
        )

    @app.get("/api/notice")
    def notice():
        text = NOTICE_FILE.read_text(encoding="utf-8") if NOTICE_FILE.is_file() else "Built with Fish Audio"
        return {"text": text}

    @app.get("/api/voices")
    def list_voices():
        return {"voices": studio.voices.list_voices(), "voices_dir": str(studio.voices.root)}

    @app.post("/api/voices")
    def import_voice(req: VoiceImportRequest):
        try:
            raw = base64.b64decode(req.audio_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio payload: {exc}")
        try:
            voice = studio.import_voice(
                name=req.name, transcript=req.transcript, raw_bytes=raw, filename=req.filename
            )
            return {"ok": True, "voice": voice}
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Reference import failed: {exc}")

    @app.patch("/api/voices/{voice_id}")
    def update_voice(voice_id: str, req: VoiceUpdateRequest):
        try:
            voice = studio.voices.update_transcript(voice_id, name=req.name, transcript=req.transcript)
            return {"ok": True, "voice": voice}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/voices/{voice_id}")
    def delete_voice(voice_id: str):
        try:
            studio.voices.delete_voice(voice_id)
            return {"ok": True}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/voices/{voice_id}/audio")
    def voice_audio(voice_id: str):
        try:
            wav = studio.voices.audio_path(voice_id)
            return FileResponse(str(wav), media_type="audio/wav", filename=f"{voice_id}.wav")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/engine/status")
    def engine_status():
        return studio.status()

    @app.post("/api/engine/load")
    def engine_load(req: EngineLoadRequest):
        try:
            status = studio.load_engine(
                target=req.target,
                mode=req.mode,
                gpu_slots=req.gpu_slots,
                warm_slots=req.warm_slots,
                cache_gib=req.cache_gib,
                voice_ids=req.voice_ids,
                strict_hits=req.strict_hits,
            )
            return {"ok": True, "status": status}
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/engine/unload")
    def engine_unload():
        try:
            return {"ok": True, "status": studio.unload_engine()}
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/engine/client-bye")
    async def engine_client_bye(request: Request):
        cid = ""
        try:
            raw = (await request.body()).decode("utf-8", errors="ignore").strip()
            if raw:
                data = json.loads(raw)
                cid = str(data.get("client_id") or "")
        except Exception:
            cid = ""
        if cid:
            studio.client_disconnected(cid)
        return {"ok": True}

    @app.get("/llms.txt", response_class=PlainTextResponse)
    def llms_txt():
        settings = studio.get_settings()
        lines = [
            "# Drama 3 Hybrid Local Studio — Agent Integration Guide",
            "",
            "> Built with Fish Audio. Local Windows CUDA speech synthesis workstation wrapping `study.engine_v2`.",
            "> Single-owner serial GPU session: never send concurrent synthesis requests.",
            "",
            "## Quickest One-Shot Synthesis (Recommended for Agents)",
            "",
            "POST /api/agent/synthesize",
            "Body JSON:",
            '  {"items": [{"text": "窗边的雨停了。", "role": null, "seed": 1214}],',
            '   "target": null, "mode": "auto", "output_dir": null,',
            '   "auto_load": true, "reload_if_needed": false,',
            '   "unload_after": false, "idle_unload_s": 120}',
            "",
            "Returns JSON containing `batch.saved_dir` and per-line absolute local paths",
            "`wav_path`, `pcm_path`, `codes_path`, `duration_s`, `finish` (`eos` | `length`), `rtf`, and `kind`.",
            "",
            "## Core REST Endpoints",
            "- GET  /api/hardware                Live read-only DXGI/NVML/Win32 telemetry & recommended VRAM tier (0 VRAM)",
            "- POST /api/plan                    Pure-CPU admission check matching study.engine_v2.plan",
            "- GET  /api/voices                  List local reference voices (id, name, transcript, duration_s)",
            "- POST /api/voices                  Import authorized WAV/FLAC/OGG (base64) via isolated CUDA encoder (requires engine idle)",
            "- GET  /api/settings                Read current output_dir, voices_dir, cache_dir",
            "- PUT  /api/settings                Change persistent output_dir (absolute writable folder)",
            "- GET  /api/engine/status           Current engine state, active plan, loaded_roles, telemetry",
            "- POST /api/engine/load             Explicitly load single-owner engine worker",
            "- POST /api/engine/unload           Stop the worker to release its GPU allocations",
            "- POST /api/generate                Synthesize on an already-loaded session (returns HTTP 409 if idle)",
            "- POST /api/agent/synthesize        One-shot auto-load -> synthesize -> optional unload / idle auto-unload",
            "- GET  /api/agent/guide             Machine-readable JSON capabilities + MCP config snippet",
            "- GET  /openapi.json                Full OpenAPI 3.x schema",
            "",
            "## Stdio MCP Server (Zero Extra Dependencies)",
            "Launch directly as an MCP server for Antigravity / Claude Code / Codex / Cursor:",
            "The launcher locates studio_web.mcp_server even when the host ignores cwd.",
            "  command: " + str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "  cwd: " + str(ROOT),
            "  args: " + json.dumps(["-I", "-B", "-X", "utf8", "-u", str(ROOT / "start_mcp.py")]),
            "Or attach to a running Web Studio via `--server http://127.0.0.1:7860`.",
            "",
            "## Critical Invariants & Quality Boundaries",
            "- Max output length per line: 192 frames (~8.92 s at 44.1 kHz). Split longer dialogue into multiple items.",
            "- Same-role items in a session automatically reuse 32-row prefix snapshots (`kind: build -> hit`).",
            "- 12 / 16 / 24 GiB tiers keep original FP8 precision. Bitwise checks cover recorded cases only.",
            "- 8 GiB tier uses lossy w8g128_all quantization; always inspect `finish == 'eos'` before delivery.",
            f"- Current default output_dir: {settings['output_dir']}",
            f"- Local voices_dir: {settings['voices_dir']}",
            "",
        ]
        return PlainTextResponse("\n".join(lines), media_type="text/plain; charset=utf-8")

    @app.get("/api/agent/guide")
    def agent_guide():
        st = studio.status()
        settings = studio.get_settings()
        return {
            "ok": True,
            "name": "drama3-local-studio",
            "version": __version__,
            "built_with": "Fish Audio",
            "llms_txt_url": "/llms.txt",
            "openapi_url": "/openapi.json",
            "recommended_endpoint": {
                "method": "POST",
                "path": "/api/agent/synthesize",
                "description": "One-shot auto-load, serial synthesis to 44.1 kHz WAV + float32 NPY, returns local wav_path per line, optional unload_after or idle_unload_s.",
            },
            "invariants": {
                "concurrency": "strictly_serial_single_session",
                "sample_rate_hz": 44100,
                "max_frames_per_line": 192,
                "max_seconds_per_line": 8.92,
                "fp8_tiers_gib": [24, 16, 12],
                "lossy_tier_gib": 8,
                "lossy_scheme": "w8g128_all",
                "reference_import_requires_idle_engine": True,
            },
            "mcp_server": {
                "module": "studio_web.mcp_server",
                "transport": "stdio",
                "tools": [
                    "drama3_hardware",
                    "drama3_plan",
                    "drama3_engine_status",
                    "drama3_list_voices",
                    "drama3_import_voice",
                    "drama3_synthesize",
                    "drama3_unload",
                ],
                "standalone_config": {
                    "command": str(Path(__file__).resolve().parent.parent / ".venv" / "Scripts" / "python.exe"),
                    "cwd": str(ROOT),
                    "args": ["-I", "-B", "-X", "utf8", "-u", str(ROOT / "start_mcp.py")],
                },
                "proxy_config": {
                    "command": str(Path(__file__).resolve().parent.parent / ".venv" / "Scripts" / "python.exe"),
                    "cwd": str(ROOT),
                    "args": ["-I", "-B", "-X", "utf8", "-u", str(ROOT / "start_mcp.py"), "--server", "http://127.0.0.1:7860"],
                },
            },
            "engine_state": st["state"],
            "cache_ready": st["cache"]["ready"],
            "voices_count": len(studio.voices.list_voices()),
            "settings": settings,
        }

    @app.post("/api/agent/synthesize")
    def agent_synthesize(req: AgentSynthesizeRequest):
        try:
            return studio.agent_synthesize(
                [item.model_dump() for item in req.items],
                target=req.target,
                mode=req.mode,
                gpu_slots=req.gpu_slots,
                warm_slots=req.warm_slots,
                cache_gib=req.cache_gib,
                output_dir=req.output_dir,
                auto_load=req.auto_load,
                reload_if_needed=req.reload_if_needed,
                unload_after=req.unload_after,
                idle_unload_s=req.idle_unload_s,
                strict_hits=req.strict_hits,
            )
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/generate")
    def generate(req: GenerateRequest):
        try:
            batch = studio.generate([item.model_dump() for item in req.items], output_dir=req.output_dir)
            return {"ok": True, "batch": batch}
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/history")
    def history(limit: int = Query(40, ge=1, le=200)):
        return {"batches": studio.list_history(limit=limit), "output_dir": str(studio.outputs_dir)}

    @app.delete("/api/history/{batch_id}")
    def delete_history(batch_id: str):
        try:
            studio.delete_batch(batch_id)
            return {"ok": True}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/outputs/{batch_id}.zip")
    def download_batch_zip(batch_id: str):
        try:
            data = studio.build_batch_zip(batch_id)
            return Response(
                content=data,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{batch_id}.zip"'},
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/outputs/{batch_id}/{filename}")
    def download_output_file(batch_id: str, filename: str):
        try:
            path = studio.get_output_file(batch_id, filename)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        media = "audio/wav" if path.suffix.lower() == ".wav" else "application/octet-stream"
        if path.suffix.lower() == ".json":
            media = "application/json"
        return FileResponse(str(path), media_type=media, filename=path.name)

    @app.get("/api/events")
    async def events(client_id: str | None = Query(default=None)):
        cid = (client_id or "").strip()[:64] or f"tab_{uuid.uuid4().hex[:10]}"
        studio.client_connected(cid)
        sub = studio.subscribe()

        async def stream():
            try:
                yield f"data: {json.dumps({'event': 'snapshot', 'status': studio.status()}, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        item = await asyncio.to_thread(sub.get, True, 15.0)
                        yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                studio.unsubscribe(sub)
                studio.client_disconnected(cid)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
