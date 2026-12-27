"""Thread-safe serial controller for the single-owner Drama 3 Studio worker subprocess."""
import atexit
from collections import deque
import ctypes as C
import io
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
import weakref
import zipfile

from .hardware import probe_hardware
from .paths import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OUTPUTS_DIR,
    ROOT,
    SETTINGS_FILE,
    cache_status,
    confined_path,
    ensure_studio_dirs,
    load_studio_settings,
    safe_id,
    save_studio_settings,
    validate_output_dir,
)
from .voices import VoiceStore


class BusyError(RuntimeError):
    """Raised when an operation conflicts with the active GPU/worker state (maps to HTTP 409)."""


def _attach_kill_on_close_job(proc: subprocess.Popen):
    """Tie worker lifetime to parent via Win32 Job Object so closing the CMD window frees VRAM."""
    if sys.platform != "win32" or not getattr(proc, "_handle", None):
        return None
    try:
        k32 = C.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [C.c_void_p, C.c_wchar_p]
        k32.CreateJobObjectW.restype = C.c_void_p
        k32.SetInformationJobObject.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_uint32]
        k32.SetInformationJobObject.restype = C.c_int
        k32.AssignProcessToJobObject.argtypes = [C.c_void_p, C.c_void_p]
        k32.AssignProcessToJobObject.restype = C.c_int
        k32.CloseHandle.argtypes = [C.c_void_p]
        k32.CloseHandle.restype = C.c_int

        class _BasicLimit(C.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", C.c_int64),
                ("PerJobUserTimeLimit", C.c_int64),
                ("LimitFlags", C.c_uint32),
                ("MinimumWorkingSetSize", C.c_size_t),
                ("MaximumWorkingSetSize", C.c_size_t),
                ("ActiveProcessLimit", C.c_uint32),
                ("Affinity", C.c_size_t),
                ("PriorityClass", C.c_uint32),
                ("SchedulingClass", C.c_uint32),
            ]

        class _IoCounters(C.Structure):
            _fields_ = [(f"c{i}", C.c_uint64) for i in range(6)]

        class _ExtendedLimit(C.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimit),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", C.c_size_t),
                ("JobMemoryLimit", C.c_size_t),
                ("PeakProcessMemoryUsed", C.c_size_t),
                ("PeakJobMemoryUsed", C.c_size_t),
            ]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, C.byref(info), C.sizeof(info)):
            k32.CloseHandle(job)
            return None
        if not k32.AssignProcessToJobObject(job, C.c_void_p(int(proc._handle))):
            k32.CloseHandle(job)
            return None
        return (k32, job)
    except Exception:
        return None


class SubprocessWorker:
    """Real single-owner subprocess running `python -E -s -B -X utf8 -u -m studio_web.worker`."""

    def __init__(self, cwd: Path = ROOT):
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("NUMBA_NUM_THREADS", "1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-u", "-m", "studio_web.worker"],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            creationflags=flags,
        )
        self._job = _attach_kill_on_close_job(self.proc)
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        hello = self.read_event(timeout_s=30.0)
        if not hello or hello.get("event") != "hello":
            self.kill()
            raise RuntimeError(f"Worker failed to start: {self.stderr_text()}")

    def _release_job(self):
        if self._job is not None:
            k32, handle = self._job
            self._job = None
            try:
                k32.CloseHandle(handle)
            except Exception:
                pass

    def _drain_stderr(self):
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_tail.append(line.rstrip())

    def stderr_text(self) -> str:
        return "\n".join(self._stderr_tail)

    def send(self, payload: dict):
        if self.proc.poll() is not None or self.proc.stdin is None:
            raise RuntimeError("Engine worker process has terminated")
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def read_event(self, timeout_s: float | None = None) -> dict | None:
        assert self.proc.stdout is not None
        if timeout_s is None:
            line = self.proc.stdout.readline()
            return json.loads(line) if line else None
        result: list[str] = []

        def _reader():
            result.append(self.proc.stdout.readline())

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            raise TimeoutError("Timed out waiting for worker response")
        line = result[0] if result else ""
        return json.loads(line) if line else None

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def close(self, timeout_s: float = 15.0):
        try:
            if self.proc.poll() is None:
                try:
                    self.send({"cmd": "shutdown", "req_id": "shutdown"})
                    self.proc.wait(timeout=timeout_s)
                except Exception:
                    self.kill()
        finally:
            self._release_job()

    def kill(self):
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=5.0)
                except Exception:
                    pass
        finally:
            self._release_job()


class StudioManager:
    """Coordinates hardware probing, voice imports, user output directory, single-worker lifecycle, and history."""

    def __init__(
        self,
        *,
        studio_root: Path | None = None,
        cache_dir: Path | None = None,
        voice_store: VoiceStore | None = None,
        settings_file: Path | None = None,
        probe_fn=None,
        worker_factory=None,
        auto_unload_grace_s: float = 4.0,
    ):
        self._default_outputs_dir = (
            (Path(studio_root).resolve() / "outputs") if studio_root is not None else DEFAULT_OUTPUTS_DIR.resolve()
        )
        self._settings_file = (
            Path(settings_file).resolve()
            if settings_file is not None
            else ((Path(studio_root).resolve() / "studio_settings.json") if studio_root is not None else SETTINGS_FILE.resolve())
        )
        saved = load_studio_settings(self._settings_file, self._default_outputs_dir)
        dirs = ensure_studio_dirs(studio_root, Path(saved["output_dir"]))
        self.studio_dir = dirs["studio"]
        self.outputs_dir = dirs["outputs"]
        self.cache_dir = (cache_dir or DEFAULT_CACHE_DIR).resolve()
        self.voices = voice_store or VoiceStore(dirs["voices"])
        self._probe_fn = probe_fn or probe_hardware
        self._worker_factory = worker_factory or (lambda: SubprocessWorker(ROOT))

        self._op_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._worker = None
        self._state = "idle"
        self._phase = "idle"
        self._detail = ""
        self._active_plan: dict | None = None
        self._loaded_roles: list[str] = []
        self._boundaries: dict[str, int] = {}
        self._ready_s: float | None = None
        self._telemetry: dict | None = None
        self._last_error: str | None = None
        self._active_batch: dict | None = None
        self._logs: deque[dict] = deque(maxlen=120)
        self._subscribers: set[queue.Queue] = set()
        self._active_clients: set[str] = set()
        self._auto_unload_grace_s = max(0.05, float(auto_unload_grace_s))
        self._unload_timer: threading.Timer | None = None
        self._unload_after_op = False
        self._hardware_cache: tuple[float, dict] | None = None

        ref = weakref.ref(self)
        atexit.register(lambda: ref() and ref().shutdown())

    def _cancel_unload_timer_locked(self):
        if self._unload_timer is not None:
            self._unload_timer.cancel()
            self._unload_timer = None

    def _schedule_orphan_unload_locked(self, delay_s: float | None = None):
        self._cancel_unload_timer_locked()
        if self._worker is None and self._state not in ("loading", "ready", "generating"):
            return
        wait_s = self._auto_unload_grace_s if delay_s is None else max(0.05, float(delay_s))
        timer = threading.Timer(wait_s, self._on_orphan_timeout)
        timer.daemon = True
        self._unload_timer = timer
        timer.start()

    def _on_orphan_timeout(self):
        with self._state_lock:
            self._unload_timer = None
            if self._active_clients:
                return
            if self._worker is None and self._state == "idle":
                return
            state_now = self._state
            worker_now = self._worker

        if self._op_lock.acquire(blocking=False):
            try:
                with self._state_lock:
                    if self._active_clients:
                        return
                    self._unload_after_op = False
                self._teardown_worker()
                with self._state_lock:
                    self._state = "idle"
                    self._phase = "idle"
                    self._detail = ""
                    self._last_error = None
                self._publish("unloaded", state="idle", reason="page_closed")
            finally:
                self._op_lock.release()
        else:
            # An operation is currently in progress: mark for immediate teardown right after,
            # and if still loading weights for a closed tab, abort the load subprocess promptly.
            with self._state_lock:
                if not self._active_clients:
                    self._unload_after_op = True
                    if state_now == "loading" and worker_now is not None:
                        try:
                            worker_now.kill()
                        except Exception:
                            pass

    def _maybe_finish_deferred_unload(self):
        should_unload = False
        with self._state_lock:
            if self._unload_after_op and not self._active_clients:
                self._unload_after_op = False
                should_unload = True
        if should_unload:
            self._teardown_worker()
            with self._state_lock:
                self._state = "idle"
                self._phase = "idle"
                self._detail = ""
                self._last_error = None
            self._publish("unloaded", state="idle", reason="page_closed")

    def client_connected(self, client_id: str):
        cid = str(client_id or "").strip()[:64]
        if not cid:
            return
        with self._state_lock:
            self._active_clients.add(cid)
            self._unload_after_op = False
            self._cancel_unload_timer_locked()

    def client_disconnected(self, client_id: str):
        cid = str(client_id or "").strip()[:64]
        if not cid:
            return
        with self._state_lock:
            self._active_clients.discard(cid)
            if not self._active_clients:
                self._schedule_orphan_unload_locked()

    def _publish(self, event: str, **payload):
        entry = {
            "event": event,
            "ts": time.strftime("%H:%M:%S"),
            **payload,
        }
        with self._state_lock:
            self._logs.append(entry)
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(entry)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=128)
        with self._state_lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._state_lock:
            self._subscribers.discard(q)

    def get_settings(self) -> dict:
        with self._state_lock:
            out_dir = str(self.outputs_dir)
        return {
            "output_dir": out_dir,
            "default_output_dir": str(self._default_outputs_dir),
            "is_custom_output_dir": Path(out_dir).resolve() != self._default_outputs_dir.resolve(),
            "voices_dir": str(self.voices.root),
            "cache_dir": str(self.cache_dir),
        }

    def set_output_dir(self, new_dir: str | Path) -> dict:
        with self._state_lock:
            if self._state == "generating":
                raise BusyError("Cannot change output directory while synthesis is in progress.")
        resolved = validate_output_dir(new_dir, create=True)
        save_studio_settings(resolved, self._settings_file)
        with self._state_lock:
            self.outputs_dir = resolved
        settings = self.get_settings()
        self._publish("settings_updated", settings=settings)
        return settings

    def status(self) -> dict:
        with self._state_lock:
            worker_alive = bool(self._worker and self._worker.is_alive())
            if self._state in ("ready", "loading", "generating") and not worker_alive:
                self._state = "error"
                self._phase = "crashed"
                self._last_error = self._last_error or "Engine worker exited unexpectedly"
            return {
                "state": self._state,
                "phase": self._phase,
                "detail": self._detail,
                "worker_alive": worker_alive,
                "plan": self._active_plan,
                "loaded_roles": list(self._loaded_roles),
                "boundaries": dict(self._boundaries),
                "ready_s": self._ready_s,
                "telemetry": self._telemetry,
                "active_batch": self._active_batch,
                "last_error": self._last_error,
                "cache": cache_status(self.cache_dir),
                "output_dir": str(self.outputs_dir),
                "logs": list(self._logs)[-25:],
            }

    def hardware(self, *, refresh: bool = False) -> dict:
        now_t = time.monotonic()
        if not refresh and self._hardware_cache and (now_t - self._hardware_cache[0]) < 4.0:
            return self._hardware_cache[1]
        data = self._probe_fn()
        if data.get("ok"):
            self._hardware_cache = (now_t, data)
        return data

    def import_voice(self, *, name: str, transcript: str, raw_bytes: bytes, filename: str = "upload.wav") -> dict:
        if not self._op_lock.acquire(blocking=False):
            raise BusyError("Engine is currently busy; wait for the active operation to complete.")
        try:
            with self._state_lock:
                if self._worker is not None and self._worker.is_alive():
                    raise BusyError(
                        "Engine is currently loaded. Unload the engine first so reference encoding can run in a clean isolated CUDA process."
                    )
                self._state = "encoding"
                self._phase = "encoding_reference"
                self._detail = f"Encoding reference voice: {name}"
                self._last_error = None
            self._publish("status", state="encoding", phase="encoding_reference", detail=f"Encoding {name}")
            record = self.voices.import_voice(
                name=name, transcript=transcript, raw_bytes=raw_bytes, filename=filename
            )
            with self._state_lock:
                self._state = "idle"
                self._phase = "idle"
                self._detail = ""
            self._publish("voice_imported", voice=record)
            return record
        except BaseException as exc:
            with self._state_lock:
                if self._worker is None or not self._worker.is_alive():
                    self._state = "idle"
                    self._phase = "idle"
                    self._detail = ""
                self._last_error = str(exc)
            raise
        finally:
            self._op_lock.release()

    def load_engine(
        self,
        *,
        target: int | None = None,
        mode: str = "auto",
        gpu_slots: int | None = None,
        warm_slots: int | None = None,
        cache_gib: int = 0,
        voice_ids: list[str] | None = None,
        strict_hits: bool = False,
    ) -> dict:
        if not self._op_lock.acquire(blocking=False):
            raise BusyError("Engine is currently busy.")
        try:
            with self._state_lock:
                if self._worker is not None and self._worker.is_alive():
                    raise BusyError("Engine is already loaded. Unload first to switch tier or voice set.")
                self._state = "loading"
                self._phase = "spawning"
                self._detail = "Starting isolated single-owner engine worker"
                self._last_error = None
                self._active_plan = None
                self._loaded_roles = []
                self._boundaries = {}
            self._publish("status", state="loading", phase="spawning", detail="Starting worker subprocess")

            references = self.voices.spec_for_worker(voice_ids)
            worker = self._worker_factory()
            with self._state_lock:
                self._worker = worker

            req_id = f"load_{uuid.uuid4().hex[:8]}"
            worker.send({
                "cmd": "load",
                "req_id": req_id,
                "cache": str(self.cache_dir),
                "policy": {
                    "target": target,
                    "mode": mode,
                    "gpu_slots": gpu_slots,
                    "warm_slots": warm_slots,
                    "cache_gib": cache_gib,
                },
                "references": references,
                "strict_hits": strict_hits,
            })

            while True:
                ev = worker.read_event()
                if ev is None:
                    err = f"Worker exited while loading: {worker.stderr_text()}"
                    raise RuntimeError(err)
                etype = ev.get("event")
                if etype == "phase":
                    with self._state_lock:
                        self._phase = ev.get("phase", "loading")
                        self._detail = ev.get("detail", "")
                        if ev.get("plan"):
                            self._active_plan = ev["plan"]
                    self._publish("phase", phase=self._phase, detail=self._detail, plan=ev.get("plan"))
                elif etype == "loaded":
                    with self._state_lock:
                        self._state = "ready"
                        self._phase = "ready"
                        self._detail = "Engine ready"
                        self._active_plan = ev["plan"]
                        self._loaded_roles = list(ev.get("loaded_roles") or [])
                        self._boundaries = dict(ev.get("boundaries") or {})
                        self._ready_s = ev.get("ready_s")
                        self._telemetry = ev.get("telemetry")
                    self._publish("loaded", status=self.status())
                    return self.status()
                elif etype == "error":
                    raise RuntimeError(ev.get("error") or "Engine load failed")
        except BaseException as exc:
            self._teardown_worker()
            with self._state_lock:
                self._state = "error"
                self._phase = "error"
                self._detail = str(exc)
                self._last_error = str(exc)
            self._publish("error", error=str(exc))
            raise
        finally:
            self._maybe_finish_deferred_unload()
            self._op_lock.release()

    def _teardown_worker(self):
        with self._state_lock:
            worker = self._worker
            self._worker = None
            self._active_plan = None
            self._loaded_roles = []
            self._boundaries = {}
            self._ready_s = None
            self._telemetry = None
            self._active_batch = None
        if worker is not None:
            worker.close()

    def unload_engine(self) -> dict:
        if not self._op_lock.acquire(blocking=False):
            raise BusyError("Cannot unload while generation or encoding is in progress.")
        try:
            with self._state_lock:
                self._state = "unloading"
                self._phase = "unloading"
                self._detail = "Releasing CUDA session and worker process"
            self._publish("status", state="unloading", phase="unloading", detail="Releasing VRAM")
            self._teardown_worker()
            with self._state_lock:
                self._state = "idle"
                self._phase = "idle"
                self._detail = ""
                self._last_error = None
            self._publish("unloaded", state="idle")
            return self.status()
        finally:
            self._op_lock.release()

    def import_voice_from_path(self, *, name: str, transcript: str, audio_path: str | Path) -> dict:
        src = Path(str(audio_path).strip().strip('"').strip("'")).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {src}")
        return self.import_voice(
            name=name,
            transcript=transcript,
            raw_bytes=src.read_bytes(),
            filename=src.name,
        )

    def agent_synthesize(
        self,
        items: list[dict],
        *,
        target: int | None = None,
        mode: str = "auto",
        gpu_slots: int | None = None,
        warm_slots: int | None = None,
        cache_gib: int = 0,
        output_dir: str | Path | None = None,
        auto_load: bool = True,
        reload_if_needed: bool = False,
        unload_after: bool = False,
        idle_unload_s: float = 120.0,
        strict_hits: bool = False,
    ) -> dict:
        """One-shot atomic synthesis entrypoint designed for AI Agents and automation pipelines."""
        if not items:
            raise ValueError("Provide at least one line to synthesize")
        if output_dir is not None:
            validate_output_dir(output_dir, create=True)

        with self._state_lock:
            cur_state = self._state
            cur_plan = dict(self._active_plan) if self._active_plan else None
            cur_roles = set(self._loaded_roles)

        needed_roles = {str(x["role"]) for x in items if x.get("role")}
        loaded_now = False
        reloaded = False

        if cur_state in ("idle", "error"):
            if not auto_load:
                raise BusyError("Engine is not loaded and auto_load is false.")
            with self._state_lock:
                self._cancel_unload_timer_locked()
            self.load_engine(
                target=target,
                mode=mode,
                gpu_slots=gpu_slots,
                warm_slots=warm_slots,
                cache_gib=cache_gib,
                strict_hits=strict_hits,
            )
            loaded_now = True
        elif cur_state == "ready":
            mismatch = False
            if target is not None and cur_plan and cur_plan.get("tier") != target:
                mismatch = True
            if mode != "auto" and cur_plan and cur_plan.get("mode") != mode:
                mismatch = True
            if gpu_slots is not None and cur_plan and cur_plan.get("gpu_slots") != gpu_slots:
                mismatch = True
            if warm_slots is not None and cur_plan and cur_plan.get("warm_slots") != warm_slots:
                mismatch = True
            if needed_roles - cur_roles:
                mismatch = True
            if mismatch:
                if not reload_if_needed:
                    raise BusyError(
                        "Engine is already loaded with a different tier/mode or voice set. "
                        "Pass reload_if_needed=true or call unload first."
                    )
                with self._state_lock:
                    self._cancel_unload_timer_locked()
                self.unload_engine()
                self.load_engine(
                    target=target,
                    mode=mode,
                    gpu_slots=gpu_slots,
                    warm_slots=warm_slots,
                    cache_gib=cache_gib,
                    strict_hits=strict_hits,
                )
                loaded_now = True
                reloaded = True
            else:
                with self._state_lock:
                    self._cancel_unload_timer_locked()
        else:
            raise BusyError(f"Engine is currently busy (state={cur_state}).")

        try:
            batch = self.generate(items, output_dir=output_dir)
        finally:
            if unload_after:
                try:
                    self.unload_engine()
                except Exception:
                    pass
            elif idle_unload_s and idle_unload_s > 0:
                with self._state_lock:
                    if not self._active_clients:
                        self._schedule_orphan_unload_locked(delay_s=idle_unload_s)

        st = self.status()
        return {
            "ok": True,
            "loaded_now": loaded_now,
            "reloaded": reloaded,
            "unloaded_after": bool(unload_after),
            "engine_state": st["state"],
            "plan": batch.get("plan"),
            "batch": batch,
        }

    def generate(self, items: list[dict], *, output_dir: str | Path | None = None) -> dict:
        if not items:
            raise ValueError("Provide at least one line to synthesize")
        if len(items) > 100:
            raise ValueError("Batch size limit is 100 lines per request")

        cleaned = []
        voice_names = {v["id"]: v["name"] for v in self.voices.list_voices()}
        for idx, raw in enumerate(items):
            text = str(raw.get("text", "")).strip()
            if not text:
                raise ValueError(f"Line {idx + 1} text cannot be empty")
            if len(text) > 500:
                raise ValueError(f"Line {idx + 1} exceeds 500 characters; split into shorter dialogue sentences")
            role = raw.get("role") or None
            if role is not None:
                role = safe_id(str(role), "role")
            seed = int(raw.get("seed", 1214))
            if not 0 <= seed < 2**31:
                raise ValueError(f"Line {idx + 1} seed must be in [0, 2^31 - 1]")
            item_id = safe_id(str(raw.get("id") or f"line_{idx + 1:03d}"), "item_id")
            cleaned.append({
                "id": item_id,
                "text": text,
                "role": role,
                "role_name": voice_names.get(role, "") if role else "",
                "seed": seed,
            })

        if not self._op_lock.acquire(blocking=False):
            raise BusyError("Engine is currently busy with another request.")
        try:
            with self._state_lock:
                worker = self._worker
                if worker is None or not worker.is_alive() or self._state != "ready":
                    raise BusyError("Engine is not loaded. Click 'Load Engine' first.")
                missing_roles = sorted({c["role"] for c in cleaned if c["role"] and c["role"] not in self._loaded_roles})
                if missing_roles:
                    raise BusyError(
                        f"Voice(s) {', '.join(missing_roles)} were added after engine load. Unload and reload the engine to use them."
                    )
                batch_id = f"b_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                target_root = validate_output_dir(output_dir, create=True) if output_dir is not None else self.outputs_dir
                target_root.mkdir(parents=True, exist_ok=True)
                out_dir = confined_path(target_root, batch_id)
                self._cancel_unload_timer_locked()
                self._state = "generating"
                self._phase = "generating"
                self._detail = f"Synthesizing {len(cleaned)} line(s)"
                self._last_error = None
                self._active_batch = {
                    "batch_id": batch_id,
                    "total": len(cleaned),
                    "completed": 0,
                    "current_item": None,
                }
            self._publish("batch_start", batch_id=batch_id, total=len(cleaned))

            req_id = f"gen_{uuid.uuid4().hex[:8]}"
            worker.send({
                "cmd": "generate",
                "req_id": req_id,
                "batch_id": batch_id,
                "output_dir": str(out_dir),
                "items": cleaned,
            })

            while True:
                ev = worker.read_event()
                if ev is None:
                    raise RuntimeError(f"Engine worker crashed during generation: {worker.stderr_text()}")
                etype = ev.get("event")
                if etype == "item_start":
                    with self._state_lock:
                        self._phase = f"line {ev['index'] + 1}/{ev['total']}"
                        self._detail = ev.get("text", "")[:60]
                        if self._active_batch:
                            self._active_batch["current_item"] = ev["item_id"]
                    self._publish("item_start", **{k: v for k, v in ev.items() if k != "event"})
                elif etype == "item_done":
                    with self._state_lock:
                        if ev.get("telemetry"):
                            self._telemetry = ev["telemetry"]
                        if self._active_batch:
                            self._active_batch["completed"] += 1
                    self._publish("item_done", **{k: v for k, v in ev.items() if k != "event"})
                elif etype == "batch_done":
                    batch = dict(ev["batch"])
                    batch["saved_dir"] = str(out_dir)
                    for item in batch.get("items") or []:
                        if item.get("ok"):
                            if item.get("wav_file") and not item.get("wav_path"):
                                item["wav_path"] = str(out_dir / item["wav_file"])
                            if item.get("pcm_file") and not item.get("pcm_path"):
                                item["pcm_path"] = str(out_dir / item["pcm_file"])
                            if item.get("codes_file") and not item.get("codes_path"):
                                item["codes_path"] = str(out_dir / item["codes_file"])
                    with self._state_lock:
                        self._state = "ready"
                        self._phase = "ready"
                        self._detail = "Engine ready"
                        self._active_batch = None
                        if ev.get("telemetry"):
                            self._telemetry = ev["telemetry"]
                    self._publish("batch_done", batch=batch)
                    return batch
                elif etype == "error":
                    raise RuntimeError(ev.get("error") or "Generation failed")
        except BaseException as exc:
            with self._state_lock:
                self._active_batch = None
                if self._worker is None or not self._worker.is_alive():
                    self._state = "error"
                    self._phase = "crashed"
                    self._worker = None
                else:
                    self._state = "ready"
                    self._phase = "ready"
                self._last_error = str(exc)
            self._publish("error", error=str(exc))
            raise
        finally:
            self._maybe_finish_deferred_unload()
            self._op_lock.release()

    def list_history(self, limit: int = 40) -> list[dict]:
        items = []
        base = self.outputs_dir
        if not base.is_dir():
            return items
        for folder in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
            meta_file = folder / "batch.json"
            if not folder.is_dir() or not meta_file.is_file():
                continue
            try:
                rec = json.loads(meta_file.read_text(encoding="utf-8"))
                rec["saved_dir"] = str(folder)
                items.append(rec)
                if len(items) >= limit:
                    break
            except Exception:
                continue
        return items

    def get_batch_dir(self, batch_id: str | None = None) -> Path:
        if not batch_id:
            self.outputs_dir.mkdir(parents=True, exist_ok=True)
            return self.outputs_dir
        bid = safe_id(batch_id, "batch_id")
        folder = confined_path(self.outputs_dir, bid)
        if not folder.is_dir():
            raise FileNotFoundError(f"Batch not found: {bid}")
        return folder

    def get_output_file(self, batch_id: str, filename: str) -> Path:
        bid = safe_id(batch_id, "batch_id")
        if "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid filename")
        path = confined_path(self.outputs_dir, bid, filename)
        if not path.is_file():
            raise FileNotFoundError(f"Output file not found: {bid}/{filename}")
        return path

    def build_batch_zip(self, batch_id: str) -> bytes:
        bid = safe_id(batch_id, "batch_id")
        folder = confined_path(self.outputs_dir, bid)
        if not folder.is_dir():
            raise FileNotFoundError(f"Batch not found: {bid}")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(folder.iterdir()):
                if file.is_file() and file.suffix.lower() in (".wav", ".json", ".npy"):
                    zf.write(file, arcname=f"{bid}/{file.name}")
        return buf.getvalue()

    def delete_batch(self, batch_id: str) -> None:
        bid = safe_id(batch_id, "batch_id")
        folder = confined_path(self.outputs_dir, bid)
        if not folder.is_dir():
            raise FileNotFoundError(f"Batch not found: {bid}")
        shutil.rmtree(folder)

    def shutdown(self):
        with self._state_lock:
            self._cancel_unload_timer_locked()
            self._unload_after_op = False
            self._active_clients.clear()
        self._teardown_worker()
        with self._state_lock:
            self._state = "idle"
            self._phase = "idle"
            self._detail = ""
