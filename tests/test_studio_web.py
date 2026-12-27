"""CPU-only unit, multi-GPU detection, custom save path, security, and live-HTTP tests for studio_web."""
import base64
import io
import json
from pathlib import Path
import queue
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile

import numpy as np
import soundfile as sf
import torch
import uvicorn

from lab.plan import GIB
from study.engine_v2.plan import FP8, STOP_NOTE, W8, plan as core_plan
from studio_web.hardware import enrich_hardware_telemetry, evaluate_plan_gib
from studio_web.manager import StudioManager
from studio_web.mcp_server import MCPServer, TOOLS as MCP_TOOLS
from studio_web.paths import (
    DEFAULT_CACHE_DIR,
    ROOT,
    STATIC_DIR,
    cache_status,
    confined_path,
    safe_id,
    validate_output_dir,
)
from studio_web.server import create_app
from studio_web.voices import TARGET_SR, VoiceStore, normalize_audio_bytes


def _make_wav_bytes(sr: int = 48000, channels: int = 2, duration_s: float = 0.4, freq: float = 440.0) -> bytes:
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    data = np.stack([wave, wave * 0.5], axis=1) if channels == 2 else wave
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _fake_cuda_encoder(wav_path: Path, encoded_dir: Path) -> dict:
    encoded_dir.mkdir(parents=True, exist_ok=False)
    codes = np.zeros((10, 12), dtype=np.int64)
    np.save(encoded_dir / "codes.npy", codes, allow_pickle=False)
    meta = {
        "encoder": "cuda:0",
        "device": {"luid": "deadbeef00000001", "node": 0, "pci": "00000000:01:00.0"},
        "frames": 12,
        "encode_s": 0.123,
    }
    (encoded_dir / "reference.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


class FakeWorker:
    """In-memory mock of SubprocessWorker speaking the exact studio_web.worker protocol."""

    def __init__(self):
        self._alive = True
        self._events: queue.Queue = queue.Queue()
        self.commands: list[dict] = []
        self._plan: dict | None = None

    def is_alive(self) -> bool:
        return self._alive

    def stderr_text(self) -> str:
        return ""

    def send(self, payload: dict):
        self.commands.append(payload)
        cmd = payload["cmd"]
        req_id = payload.get("req_id")
        if cmd == "load":
            tier = payload["policy"].get("target") or 24
            mode = payload["policy"].get("mode") or "auto"
            ram = 64 if tier >= 16 and mode != "A" else 32
            p = core_plan(tier * GIB, ram * GIB, ram * GIB, target=tier, mode=mode)
            self._plan = p.to_dict()
            roles = sorted((payload.get("references") or {}).keys())
            self._events.put({"event": "phase", "req_id": req_id, "phase": "loading_model", "detail": "mock"})
            self._events.put({
                "event": "loaded",
                "req_id": req_id,
                "ready_s": 0.42,
                "plan": self._plan,
                "boundaries": {r: 32 for r in roles},
                "loaded_roles": roles,
                "telemetry": {"phase": "ready", "local_gib": 6.0, "commit_gib": 11.1},
            })
        elif cmd == "generate":
            batch_id = payload["batch_id"]
            out_dir = Path(payload["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=False)
            results = []
            seen_roles = set()
            for idx, item in enumerate(payload["items"]):
                self._events.put({
                    "event": "item_start", "req_id": req_id, "batch_id": batch_id,
                    "index": idx, "total": len(payload["items"]), "item_id": item["id"],
                    "text": item["text"], "role": item.get("role"),
                })
                pcm = np.zeros(TARGET_SR // 2, dtype=np.float32)
                pcm[::20] = 0.25
                wav_name = f"{item['id']}.wav"
                pcm_name = f"{item['id']}_pcm.npy"
                codes_name = f"{item['id']}_codes.npy"
                sf.write(str(out_dir / wav_name), np.round(pcm * 32767).astype(np.int16), TARGET_SR, subtype="PCM_16")
                np.save(out_dir / pcm_name, pcm, allow_pickle=False)
                np.save(out_dir / codes_name, np.zeros((11, 11), dtype=np.int64), allow_pickle=False)
                role = item.get("role")
                kind = "stock" if not role else ("hit" if role in seen_roles else "build")
                if role:
                    seen_roles.add(role)
                row = {
                    "id": item["id"], "index": idx, "ok": True, "text": item["text"],
                    "role": role, "role_name": item.get("role_name", ""), "seed": item["seed"],
                    "kind": kind, "finish": "eos", "frames": 11, "duration_s": 0.5,
                    "request_s": 0.25, "ar_s": 0.2, "wave_s": 0.05, "rtf": 0.5,
                    "prefix_rows": 32 if kind == "hit" else 0, "prompt_rows": 64,
                    "wav_file": wav_name, "pcm_file": pcm_name, "codes_file": codes_name,
                    "audio_url": f"/api/outputs/{batch_id}/{wav_name}",
                    "peaks": [0.25] * 64,
                }
                results.append(row)
                self._events.put({"event": "item_done", "req_id": req_id, "batch_id": batch_id, "item": row})
            summary = {
                "batch_id": batch_id, "created_at": "2026-12-27T00:00:00Z", "plan": self._plan,
                "total_items": len(results), "succeeded": len(results), "failed": 0,
                "total_audio_s": 0.5 * len(results), "total_wait_s": 0.25 * len(results),
                "wall_s": 0.3, "pooled_rtf": 0.5, "zip_url": f"/api/outputs/{batch_id}.zip",
                "items": results,
            }
            (out_dir / "batch.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            self._events.put({"event": "batch_done", "req_id": req_id, "batch": summary})
        elif cmd == "shutdown":
            self._alive = False
            self._events.put({"event": "shutdown_ok", "req_id": req_id})

    def read_event(self, timeout_s: float | None = None):
        return self._events.get(timeout=timeout_s or 5.0)

    def close(self, timeout_s: float = 5.0):
        self._alive = False

    def kill(self):
        self._alive = False


def _fake_probe() -> dict:
    return enrich_hardware_telemetry({
        "ok": True,
        "cuda_ready": True,
        "gpu": "Mock RTX 4070 Ti",
        "device": {"luid": "deadbeef00000001", "node": 0, "pci": "00000000:01:00.0", "driver": "570.00"},
        "cuda_devices": [{"index": 0, "name": "Mock RTX 4070 Ti", "total_bytes": 12 * GIB}],
        "dxgi_adapters": [
            {"name": "AMD Radeon Graphics", "vendor_id": "0x1002", "is_nvidia": False, "vram_bytes": 512 * 1024 * 1024, "luid": "01"},
            {"name": "Mock RTX 4070 Ti", "vendor_id": "0x10de", "is_nvidia": True, "vram_bytes": 12 * GIB, "luid": "02"},
        ],
        "physical_vram": 12 * GIB,
        "adapter_vram": 12 * GIB,
        "local_used": 0,
        "local_budget": int(11.9 * GIB),
        "nonlocal_used": 0,
        "vram_free_physical": int(11.9 * GIB),
        "vram_used_physical": int(0.1 * GIB),
        "vram_free_effective": int(11.9 * GIB),
        "ram_total": 32 * GIB,
        "ram_available": 24 * GIB,
        "sys_commit": 12 * GIB,
        "sys_limit": 36 * GIB,
        "commit_headroom": 24 * GIB,
    })


def _http(base_url: str, path: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read()


class PathsAndAudioTests(unittest.TestCase):
    def test_safe_id_and_confinement(self):
        self.assertEqual(safe_id("voice_01-a"), "voice_01-a")
        for bad in ("", "../etc", "a/b", "a\\b", "bad space", ".hidden", "x" * 65):
            with self.assertRaises(ValueError):
                safe_id(bad)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = confined_path(root, "sub", "file.wav")
            self.assertTrue(p.is_relative_to(root.resolve()))
            with self.assertRaises(ValueError):
                confined_path(root, "..", "escape.txt")

    def test_validate_output_dir_guards(self):
        for bad in ("", "relative/path", "D:\\", str(ROOT / "study"), str(ROOT / "studio_web"), str(ROOT / "runs" / "cache")):
            with self.assertRaises(ValueError, msg=bad):
                validate_output_dir(bad, create=False)
        with TemporaryDirectory(dir=ROOT / "runs") as tmp:
            custom = Path(tmp) / "my_voices_out"
            resolved = validate_output_dir(custom, create=True)
            self.assertEqual(resolved, custom.resolve())
            self.assertTrue(resolved.is_dir())

    def test_cache_status_detects_real_d_cache(self):
        info = cache_status(DEFAULT_CACHE_DIR)
        self.assertTrue(info["exists"])
        self.assertTrue(info["fp8_ready"])
        self.assertTrue(info["w8_ready"])
        self.assertEqual(info["w8_shards"], 328)
        self.assertTrue(info["ready"])

    def test_audio_normalization_stereo_48k_to_mono_44k1(self):
        raw = _make_wav_bytes(sr=48000, channels=2, duration_s=0.5)
        mono, info = normalize_audio_bytes(raw)
        self.assertEqual(mono.ndim, 1)
        self.assertEqual(mono.dtype, np.float32)
        self.assertTrue(info["resampled"])
        self.assertTrue(info["downmixed"])
        self.assertEqual(info["sample_rate"], TARGET_SR)
        self.assertEqual(len(info["peaks"]), 64)
        self.assertAlmostEqual(info["duration_s"], 0.5, delta=0.02)

    def test_voice_store_crud_and_rollback(self):
        with TemporaryDirectory() as tmp:
            store = VoiceStore(Path(tmp), encoder_fn=_fake_cuda_encoder)
            v = store.import_voice(
                name="RoleA", transcript="测试文本。", raw_bytes=_make_wav_bytes(44100, 1, 0.4), filename="a.wav"
            )
            self.assertTrue(v["encoded_ready"])
            self.assertEqual(len(store.list_voices()), 1)
            self.assertTrue(store.audio_path(v["id"]).is_file())
            updated = store.update_transcript(v["id"], name="RoleA_V2", transcript="更新文本。")
            self.assertEqual(updated["name"], "RoleA_V2")
            store.delete_voice(v["id"])
            self.assertEqual(store.list_voices(), [])


class MultiHardwareDetectionTests(unittest.TestCase):
    def test_plan_parity_with_core_engine(self):
        cases = [
            (24, 64, 64, None, "auto", 24, FP8, "full", 2141, 0),
            (16, 64, 64, None, "auto", 16, FP8, "full", 1458, 0),
            (12, 32, 32, None, "auto", 12, FP8, "A", 776, 1792),
            (12, 24, 22, 12, "auto", 12, FP8, "A", 776, 1536),
            (8, 32, 32, None, "auto", 8, W8, "A", 0, 3072),
            (7.5, 24, 24, None, "auto", 8, W8, "A", 0, 3072),
        ]
        for v, r, c, tgt, mode, exp_t, exp_p, exp_m, exp_g, exp_w in cases:
            res = evaluate_plan_gib(v, r, c, target=tgt, mode=mode)
            self.assertTrue(res["ok"], res)
            p = res["plan"]
            self.assertEqual((p["tier"], p["precision"], p["mode"], p["gpu_slots"], p["warm_slots"]),
                             (exp_t, exp_p, exp_m, exp_g, exp_w))
            if exp_t == 8:
                self.assertEqual(p["stop_note"], STOP_NOTE)
            else:
                self.assertIsNone(p["stop_note"])
        self.assertFalse(evaluate_plan_gib(4, 8, 8)["ok"])

    def test_diverse_gpu_and_non_nvidia_enrichment(self):
        # 1. Tight 8 GB GPU (RTX 4060 8 GB with 6.92 GiB free VRAM < 7.00 auto margin, >= 6.875 vram_guard)
        rtx4060 = enrich_hardware_telemetry({
            "ok": True, "cuda_ready": True, "gpu": "NVIDIA GeForce RTX 4060",
            "physical_vram": 8 * GIB, "vram_free_effective": int(6.92 * GIB),
            "ram_total": 32 * GIB, "ram_available": 22 * GIB, "commit_headroom": 24 * GIB,
        })
        self.assertFalse(rtx4060["recommended"]["ok"])
        self.assertTrue(rtx4060["requires_explicit_target"])
        self.assertEqual(rtx4060["best_explicit"]["tier"], 8)
        self.assertEqual(rtx4060["best_explicit"]["mode"], "A")

        # 2. Midrange 12 GB GPU + 32 GB RAM (RTX 3060 / 4070 with 11.1 GiB free VRAM, 22 GiB commit)
        rtx3060 = enrich_hardware_telemetry({
            "ok": True, "cuda_ready": True, "gpu": "NVIDIA GeForce RTX 3060",
            "physical_vram": 12 * GIB, "vram_free_effective": int(11.8 * GIB),
            "ram_total": 32 * GIB, "ram_available": 24 * GIB, "commit_headroom": 22 * GIB,
        })
        self.assertTrue(rtx3060["recommended"]["ok"])
        self.assertEqual(rtx3060["recommended"]["plan"]["tier"], 12)
        self.assertEqual(rtx3060["recommended"]["plan"]["warm_slots"], 1536)

        # 3. 16 GB GPU + 64 GB RAM (RTX 4080)
        rtx4080 = enrich_hardware_telemetry({
            "ok": True, "cuda_ready": True, "gpu": "NVIDIA GeForce RTX 4080",
            "physical_vram": 16 * GIB, "vram_free_effective": int(15.2 * GIB),
            "ram_total": 64 * GIB, "ram_available": 48 * GIB, "commit_headroom": 64 * GIB,
        })
        self.assertTrue(rtx4080["recommended"]["ok"])
        self.assertEqual(rtx4080["recommended"]["plan"]["tier"], 16)
        self.assertEqual(rtx4080["recommended"]["plan"]["mode"], "full")

        # 4. Non-NVIDIA / AMD-only laptop fallback
        amd_only = enrich_hardware_telemetry({
            "ok": True, "cuda_ready": False, "cuda_error": "No NVIDIA CUDA device",
            "gpu": "AMD Radeon 780M",
            "physical_vram": 512 * 1024 * 1024, "vram_free_effective": 0,
            "ram_total": 32 * GIB, "ram_available": 20 * GIB, "commit_headroom": 28 * GIB,
        })
        self.assertTrue(amd_only["ok"])
        self.assertFalse(amd_only["cuda_ready"])
        self.assertFalse(amd_only["recommended"]["ok"])
        self.assertAlmostEqual(amd_only["gib"]["ram_available"], 20.0, places=2)


class ManagerAndLiveHttpTests(unittest.TestCase):
    def test_end_to_end_http_custom_save_dir_and_mutual_exclusion(self):
        with TemporaryDirectory(dir=ROOT / "runs") as tmp:
            tmp_path = Path(tmp)
            studio_root = tmp_path / "studio"
            custom_out = tmp_path / "user_custom_outputs"
            browsed_out = tmp_path / "browsed_outputs"
            opened_paths: list[str] = []

            store = VoiceStore(studio_root / "voices", encoder_fn=_fake_cuda_encoder)
            mgr = StudioManager(
                studio_root=studio_root,
                cache_dir=DEFAULT_CACHE_DIR,
                voice_store=store,
                probe_fn=_fake_probe,
                worker_factory=FakeWorker,
            )
            app = create_app(
                manager=mgr,
                browse_fn=lambda _cur: str(browsed_out),
                open_folder_fn=lambda p: opened_paths.append(str(p)),
            )

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()

            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()

            base = f"http://127.0.0.1:{port}"
            for _ in range(50):
                try:
                    code, _, _ = _http(base, "/api/health")
                    if code == 200:
                        break
                except Exception:
                    time.sleep(0.05)

            try:
                # 1. Benchmarks endpoint must NOT exist in local app
                code, _, _ = _http(base, "/api/benchmarks")
                self.assertEqual(code, 404)

                # 2. Static page & hardware probe
                code, _, html_raw = _http(base, "/")
                self.assertEqual(code, 200)
                self.assertIn("Built with Fish Audio", html_raw.decode("utf-8"))

                code, _, body = _http(base, "/api/hardware")
                self.assertEqual(code, 200)
                hw = json.loads(body)
                self.assertEqual(hw["gpu"], "Mock RTX 4070 Ti")
                self.assertEqual(hw["recommended"]["plan"]["tier"], 12)

                # 3. Settings: custom save directory + browse + open-folder + persistence
                code, _, body = _http(base, "/api/settings", "PUT", {"output_dir": str(custom_out)})
                self.assertEqual(code, 200, body)
                self.assertEqual(Path(json.loads(body)["settings"]["output_dir"]), custom_out.resolve())

                # Reject protected engine dir
                code, _, _ = _http(base, "/api/settings", "PUT", {"output_dir": str(ROOT / "study")})
                self.assertEqual(code, 400)

                # Browse dialog updates setting
                code, _, body = _http(base, "/api/settings/browse", "POST")
                self.assertEqual(code, 200, body)
                self.assertEqual(Path(json.loads(body)["settings"]["output_dir"]), browsed_out.resolve())

                # Switch back to custom_out for generation test
                code, _, _ = _http(base, "/api/settings", "PUT", {"output_dir": str(custom_out)})
                self.assertEqual(code, 200)

                # 4. Import voice, load engine, verify 409 mutual exclusion, generate into custom_out
                wav_b64 = base64.b64encode(_make_wav_bytes(48000, 2, 0.4)).decode("ascii")
                code, _, body = _http(base, "/api/voices", "POST", {
                    "name": "SpeakerA", "transcript": "参考文本。", "filename": "a.wav", "audio_base64": wav_b64
                })
                self.assertEqual(code, 200, body)
                voice_id = json.loads(body)["voice"]["id"]

                code, _, body = _http(base, "/api/engine/load", "POST", {"target": 12, "mode": "A"})
                self.assertEqual(code, 200, body)

                # Voice import while loaded -> 409
                code, _, _ = _http(base, "/api/voices", "POST", {
                    "name": "Blocked", "transcript": "blocked", "filename": "b.wav", "audio_base64": wav_b64
                })
                self.assertEqual(code, 409)

                # Generate into custom_out
                code, _, body = _http(base, "/api/generate", "POST", {
                    "items": [
                        {"text": "第一句。", "role": voice_id, "seed": 1214},
                        {"text": "第二句。", "role": voice_id, "seed": 1215},
                    ]
                })
                self.assertEqual(code, 200, body)
                batch = json.loads(body)["batch"]
                saved_dir = Path(batch["saved_dir"])
                self.assertTrue(saved_dir.is_relative_to(custom_out.resolve()))
                self.assertTrue((saved_dir / "line_001.wav").is_file())

                # Open folder action hits exact batch folder
                code, _, _ = _http(base, "/api/settings/open-folder", "POST", {"target": "outputs", "batch_id": batch["batch_id"]})
                self.assertEqual(code, 200)
                self.assertEqual(Path(opened_paths[-1]), saved_dir)

                # Download ZIP from custom_out
                code, _, zip_raw = _http(base, batch["zip_url"])
                self.assertEqual(code, 200)
                with zipfile.ZipFile(io.BytesIO(zip_raw)) as zf:
                    self.assertTrue(any(n.endswith("line_001.wav") for n in zf.namelist()))

                # Fresh StudioManager remembers persisted custom_out
                mgr2 = StudioManager(studio_root=studio_root, cache_dir=DEFAULT_CACHE_DIR, probe_fn=_fake_probe)
                self.assertEqual(mgr2.outputs_dir, custom_out.resolve())

                # Unload cleanly
                code, _, _ = _http(base, "/api/engine/unload", "POST")
                self.assertEqual(code, 200)
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                mgr.shutdown()

    def test_auto_unload_on_page_close_and_refresh_grace(self):
        with TemporaryDirectory(dir=ROOT / "runs") as tmp:
            studio_root = Path(tmp) / "studio"
            mgr = StudioManager(
                studio_root=studio_root,
                cache_dir=DEFAULT_CACHE_DIR,
                probe_fn=_fake_probe,
                worker_factory=FakeWorker,
                auto_unload_grace_s=0.15,
            )
            try:
                # 1. Two tabs connected -> closing 1 keeps engine ready
                mgr.client_connected("tab_a")
                mgr.client_connected("tab_b")
                mgr.load_engine(target=12, mode="A")
                self.assertEqual(mgr.status()["state"], "ready")

                mgr.client_disconnected("tab_a")
                time.sleep(0.25)
                self.assertEqual(mgr.status()["state"], "ready")

                # 2. Refresh simulation: disconnect last tab then reconnect within grace -> stays ready!
                mgr.client_disconnected("tab_b")
                time.sleep(0.04)
                mgr.client_connected("tab_b_reloaded")
                time.sleep(0.25)
                self.assertEqual(mgr.status()["state"], "ready")

                # 3. Closing the last tab for good -> auto-unloads worker & releases VRAM!
                mgr.client_disconnected("tab_b_reloaded")
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and mgr.status()["state"] != "idle":
                    time.sleep(0.03)
                st = mgr.status()
                self.assertEqual(st["state"], "idle")
                self.assertFalse(st["worker_alive"])
            finally:
                mgr.shutdown()

    def test_agent_one_shot_api_llms_txt_and_mcp_server(self):
        with TemporaryDirectory(dir=ROOT / "runs") as tmp:
            tmp_path = Path(tmp)
            studio_root = tmp_path / "studio"
            agent_out = tmp_path / "agent_wav_out"
            ref_wav = tmp_path / "sample_ref.wav"
            ref_wav.write_bytes(_make_wav_bytes(48000, 2, 0.4))

            store = VoiceStore(studio_root / "voices", encoder_fn=_fake_cuda_encoder)
            mgr = StudioManager(
                studio_root=studio_root,
                cache_dir=DEFAULT_CACHE_DIR,
                voice_store=store,
                probe_fn=_fake_probe,
                worker_factory=FakeWorker,
                auto_unload_grace_s=0.15,
            )
            app = create_app(manager=mgr)

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()

            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            for _ in range(50):
                try:
                    code, _, _ = _http(base, "/api/health")
                    if code == 200:
                        break
                except Exception:
                    time.sleep(0.05)

            try:
                # 1. /llms.txt and /api/agent/guide
                code, ctype, raw_llms = _http(base, "/llms.txt")
                self.assertEqual(code, 200)
                self.assertIn("text/plain", ctype)
                llms_text = raw_llms.decode("utf-8")
                self.assertIn("/api/agent/synthesize", llms_text)
                self.assertIn("studio_web.mcp_server", llms_text)

                code, _, raw_guide = _http(base, "/api/agent/guide")
                self.assertEqual(code, 200)
                guide = json.loads(raw_guide)
                self.assertEqual(guide["mcp_server"]["module"], "studio_web.mcp_server")
                self.assertIn("drama3_synthesize", guide["mcp_server"]["tools"])

                # 2. One-shot POST /api/agent/synthesize (auto-load -> write to custom agent_out -> idle auto-unload)
                code, _, raw_syn = _http(base, "/api/agent/synthesize", "POST", {
                    "items": [{"text": "代理自动配音测试。", "seed": 1214}],
                    "target": 12,
                    "mode": "A",
                    "output_dir": str(agent_out),
                    "auto_load": True,
                    "unload_after": False,
                    "idle_unload_s": 0.2,
                })
                self.assertEqual(code, 200, raw_syn)
                syn = json.loads(raw_syn)
                self.assertTrue(syn["loaded_now"])
                item0 = syn["batch"]["items"][0]
                self.assertTrue(Path(item0["wav_path"]).is_file())
                self.assertTrue(Path(item0["wav_path"]).is_relative_to(agent_out.resolve()))
                # Global studio output_dir was NOT mutated by per-call agent output_dir
                self.assertNotEqual(mgr.outputs_dir, agent_out.resolve())

                # Mismatched tier while still loaded -> 409 unless reload_if_needed=True
                code, _, _ = _http(base, "/api/agent/synthesize", "POST", {
                    "items": [{"text": "换档测试。", "seed": 1215}],
                    "target": 24,
                    "reload_if_needed": False,
                })
                self.assertEqual(code, 409)

                # Wait for idle auto-unload to free VRAM cleanly
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and mgr.status()["state"] != "idle":
                    time.sleep(0.03)
                self.assertEqual(mgr.status()["state"], "idle")

                # 3. MCPServer in HTTP proxy mode (initialize -> tools/list -> import_voice -> synthesize+unload_after)
                mcp_proxy = MCPServer(server_url=base)
                init_resp = mcp_proxy.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(init_resp["result"]["serverInfo"]["name"], "drama3-local-studio")
                self.assertIsNone(mcp_proxy.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

                list_resp = mcp_proxy.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                self.assertEqual(len(list_resp["result"]["tools"]), len(MCP_TOOLS))

                imp_resp = mcp_proxy.handle_request({
                    "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {
                        "name": "drama3_import_voice",
                        "arguments": {"name": "MCPVoice", "transcript": "测试参考音。", "audio_path": str(ref_wav)},
                    },
                })
                self.assertFalse(imp_resp["result"]["isError"], imp_resp)
                imp_data = json.loads(imp_resp["result"]["content"][0]["text"])
                vid = imp_data["voice"]["id"]

                syn_resp = mcp_proxy.handle_request({
                    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {
                        "name": "drama3_synthesize",
                        "arguments": {
                            "items": [
                                {"text": "MCP 第一句。", "role": vid, "seed": 1214},
                                {"text": "MCP 第二句。", "role": vid, "seed": 1215},
                            ],
                            "target": 12,
                            "mode": "A",
                            "output_dir": str(agent_out),
                            "unload_after": True,
                        },
                    },
                })
                self.assertFalse(syn_resp["result"]["isError"], syn_resp)
                syn_data = json.loads(syn_resp["result"]["content"][0]["text"])
                self.assertEqual(syn_data["engine_state"], "idle")
                self.assertEqual(syn_data["batch"]["items"][0]["kind"], "build")
                self.assertEqual(syn_data["batch"]["items"][1]["kind"], "hit")
                self.assertTrue(Path(syn_data["batch"]["items"][1]["wav_path"]).is_file())

                # 4. Real stdio subprocess test for `python -m studio_web.mcp_server` (pure CPU plan tool)
                stdio_in = "\n".join([
                    json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
                    json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {
                        "name": "drama3_plan",
                        "arguments": {"free_vram_gib": 12, "available_ram_gib": 32, "commit_headroom_gib": 32},
                    }}),
                ]) + "\n"
                proc = subprocess.run(
                    [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-u", "-m", "studio_web.mcp_server"],
                    cwd=str(ROOT),
                    input=stdio_in,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15.0,
                    check=True,
                )
                lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
                self.assertEqual(len(lines), 2)
                plan_res = json.loads(lines[1]["result"]["content"][0]["text"])
                self.assertTrue(plan_res["ok"])
                self.assertEqual(plan_res["plan"]["tier"], 12)
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                mgr.shutdown()


class StaticAssetIntegrityTests(unittest.TestCase):
    def test_no_benchmarks_tab_no_quick_samples_and_i18n_complete(self):
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = (STATIC_DIR / "studio.js").read_text(encoding="utf-8")
        css = (STATIC_DIR / "studio.css").read_text(encoding="utf-8")

        for content in (html, js, css):
            self.assertNotIn(":\\Users\\", content)
            self.assertNotRegex(content, r"(?i)\b[a-z]:[\\/]")

        # Ensure benchmarks tab and quick sample buttons are completely removed
        self.assertNotIn("panel-benchmarks", html)
        self.assertNotIn("tab_benchmarks", html)
        self.assertNotIn("data-sample=", html)
        self.assertNotIn("quick-samples", html)

        # Ensure required features are present
        for must_have in ("btnSplitToScript", "outputDirInput", "btnBrowseOutputDir", "btnOpenOutputDir", "Built with Fish Audio"):
            self.assertIn(must_have, html)

        zh_block = js.split("zh: {", 1)[1].split("en: {", 1)[0]
        en_block = js.split("en: {", 1)[1].split("const state =", 1)[0]
        zh_keys = set(re.findall(r"^\s+([a-z0-9_]+):", zh_block, flags=re.M))
        en_keys = set(re.findall(r"^\s+([a-z0-9_]+):", en_block, flags=re.M))
        self.assertEqual(zh_keys, en_keys, f"Mismatched i18n keys: {zh_keys ^ en_keys}")

        html_keys = set(re.findall(r'data-i18n(?:-placeholder)?="([a-z0-9_]+)"', html))
        missing = html_keys - zh_keys
        self.assertEqual(missing, set(), f"Missing i18n keys referenced in HTML: {missing}")

    def test_no_cuda_initialized(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
