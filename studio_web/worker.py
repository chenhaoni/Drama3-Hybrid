"""Dedicated single-owner synthesis subprocess wrapping study.engine_v2.Session.

Protocol: newline-delimited JSON on stdin (commands) and original fd 1 (events).
All Python stdout prints from upstream libraries are redirected to stderr so
they can never corrupt the structured IPC channel.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import soundfile as sf

from lab.plan import GIB
from .paths import confined_path, safe_id
from .voices import TARGET_SR, compute_waveform_peaks


def _open_protocol_stdout():
    raw_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(raw_fd, "w", encoding="utf-8", buffering=1)


def _emit(out, event: str, **payload):
    out.write(json.dumps({"event": event, **payload}, ensure_ascii=False, allow_nan=False) + "\n")
    out.flush()


def _telemetry_gib(sample: dict | None) -> dict | None:
    if not sample:
        return None
    return {
        "phase": sample.get("phase"),
        "local_gib": round(sample["local"] / GIB, 3),
        "budget_gib": round(sample["budget"] / GIB, 3),
        "nonlocal_gib": round(sample["nonlocal"] / GIB, 3),
        "free_vram_gib": round(sample["free"] / GIB, 3),
        "rss_gib": round(sample["rss"] / GIB, 3),
        "commit_gib": round(sample["commit"] / GIB, 3),
        "available_ram_gib": round(sample["available"] / GIB, 3),
        "commit_headroom_gib": round(max(0, sample["sys_limit"] - sample["sys_commit"]) / GIB, 3),
    }


def _pcm_to_wav_i16(pcm: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0)
    return np.round(clipped * 32767.0).astype(np.int16)


def main() -> int:
    proto = _open_protocol_stdout()
    stack: ExitStack | None = None
    meter = None
    session = None
    loaded_roles: set[str] = set()

    def close_session():
        nonlocal stack, meter, session, loaded_roles
        if stack is not None:
            try:
                stack.close()
            finally:
                stack = None
                meter = None
                session = None
                loaded_roles = set()

    _emit(proto, "hello", pid=os.getpid())

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                _emit(proto, "error", cmd="parse", error=str(exc))
                continue

            cmd = msg.get("cmd")
            req_id = msg.get("req_id")

            if cmd == "shutdown":
                close_session()
                _emit(proto, "shutdown_ok", req_id=req_id)
                return 0

            if cmd == "telemetry":
                snap = _telemetry_gib(meter.take()) if meter is not None else None
                _emit(proto, "telemetry", req_id=req_id, telemetry=snap)
                continue

            if cmd == "load":
                if session is not None:
                    _emit(proto, "error", req_id=req_id, cmd="load", error="Session already loaded")
                    continue
                t0 = time.perf_counter()
                try:
                    _emit(proto, "phase", req_id=req_id, phase="importing", detail="Importing study.engine_v2")
                    from study.engine_v2.meter import Meter
                    from study.engine_v2.reference import load_reference
                    from study.engine_v2.session import Session, choose

                    cache_path = Path(msg["cache"]).resolve()
                    policy = dict(msg.get("policy") or {})
                    if policy.get("cache_gib"):
                        policy["cache_budget"] = int(policy.pop("cache_gib")) * GIB
                    else:
                        policy.pop("cache_gib", None)
                        policy.setdefault("cache_budget", 0)
                    strict_hits = bool(msg.get("strict_hits", False))
                    ref_specs = dict(msg.get("references") or {})

                    _emit(proto, "phase", req_id=req_id, phase="references", detail=f"Loading {len(ref_specs)} voice references")
                    refs = {
                        role: load_reference(Path(info["directory"]), info["transcript"])
                        for role, info in ref_specs.items()
                    }

                    stack = ExitStack()
                    meter = stack.enter_context(Meter())
                    _emit(proto, "phase", req_id=req_id, phase="planning", detail="Checking live VRAM/RAM/commit admission")
                    plan = choose(
                        meter,
                        target=policy.get("target"),
                        mode=policy.get("mode", "auto"),
                        gpu_slots=policy.get("gpu_slots"),
                        warm_slots=policy.get("warm_slots"),
                        cache_budget=int(policy.get("cache_budget", 0)),
                    )
                    _emit(proto, "phase", req_id=req_id, phase="loading_model",
                          detail=f"Loading {plan.tier} GiB ({plan.mode}, {plan.precision})",
                          plan=plan.to_dict())
                    session = stack.enter_context(
                        Session(plan, cache_path, refs, meter=meter, strict_hits=strict_hits)
                    )
                    loaded_roles = set(refs.keys())

                    # Pre-compute true role-only 32-aligned prefix boundaries across two distinct probe texts
                    # so every future request for a loaded role hits its immutable prefix snapshot safely.
                    boundaries = {}
                    if loaded_roles:
                        probe_cases = []
                        for role in sorted(loaded_roles):
                            probe_cases.append({"role": role, "text": "。"})
                            probe_cases.append({"role": role, "text": "！"})
                        boundaries = session.plan_prefixes(probe_cases)

                    ready_s = round(time.perf_counter() - t0, 3)
                    _emit(
                        proto,
                        "loaded",
                        req_id=req_id,
                        ready_s=ready_s,
                        plan=plan.to_dict(),
                        boundaries=boundaries,
                        loaded_roles=sorted(loaded_roles),
                        telemetry=_telemetry_gib(meter.take()),
                    )
                except BaseException as exc:
                    close_session()
                    _emit(
                        proto,
                        "error",
                        req_id=req_id,
                        cmd="load",
                        error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc(limit=6),
                    )
                continue

            if cmd == "generate":
                if session is None:
                    _emit(proto, "error", req_id=req_id, cmd="generate", error="Engine is not loaded")
                    continue
                batch_id = safe_id(str(msg["batch_id"]), "batch_id")
                out_dir = Path(msg["output_dir"]).resolve()
                items = list(msg.get("items") or [])
                out_dir.mkdir(parents=True, exist_ok=False)

                batch_start = time.perf_counter()
                results = []
                total_audio_s = 0.0
                total_wait_s = 0.0

                for idx, item in enumerate(items):
                    item_id = safe_id(str(item.get("id") or f"line_{idx+1:03d}"), "item_id")
                    text = str(item.get("text", "")).strip()
                    role = item.get("role") or None
                    seed = int(item.get("seed", 1214))

                    _emit(
                        proto,
                        "item_start",
                        req_id=req_id,
                        batch_id=batch_id,
                        index=idx,
                        total=len(items),
                        item_id=item_id,
                        role=role,
                        text=text,
                    )

                    if role is not None and role not in loaded_roles:
                        err_row = {
                            "id": item_id,
                            "index": idx,
                            "text": text,
                            "role": role,
                            "seed": seed,
                            "ok": False,
                            "error": f"Voice '{role}' is not loaded in the active engine session. Unload and reload engine to include it.",
                        }
                        results.append(err_row)
                        _emit(proto, "item_done", req_id=req_id, batch_id=batch_id, item=err_row)
                        continue

                    try:
                        case = {"text": text, "seed": seed}
                        if role is not None:
                            case["role"] = role
                        rec, codes, pcm = session.generate(case, label=item_id)
                        wav_name = f"{item_id}.wav"
                        pcm_name = f"{item_id}_pcm.npy"
                        codes_name = f"{item_id}_codes.npy"
                        wav_file_path = confined_path(out_dir, wav_name)
                        pcm_file_path = confined_path(out_dir, pcm_name)
                        codes_file_path = confined_path(out_dir, codes_name)
                        sf.write(str(wav_file_path), _pcm_to_wav_i16(pcm), TARGET_SR, subtype="PCM_16")
                        with pcm_file_path.open("xb") as f:
                            np.save(f, pcm, allow_pickle=False)
                        with codes_file_path.open("xb") as f:
                            np.save(f, codes, allow_pickle=False)

                        duration_s = round(len(pcm) / TARGET_SR, 3)
                        request_s = round(rec["request_ms"] / 1000.0, 3)
                        rtf = round(request_s / duration_s, 3) if duration_s > 0 else None
                        total_audio_s += duration_s
                        total_wait_s += request_s

                        row = {
                            "id": item_id,
                            "index": idx,
                            "ok": True,
                            "text": text,
                            "role": role,
                            "role_name": item.get("role_name") or "",
                            "seed": seed,
                            "kind": rec["kind"],
                            "finish": rec["finish"],
                            "frames": int(len(codes)),
                            "duration_s": duration_s,
                            "request_s": request_s,
                            "ar_s": round(rec["ar_ms"] / 1000.0, 3),
                            "wave_s": round(rec["wave_ms"] / 1000.0, 3),
                            "rtf": rtf,
                            "prefix_rows": int(rec["n"]),
                            "prompt_rows": int(rec["prompt_rows"]),
                            "wav_file": wav_name,
                            "pcm_file": pcm_name,
                            "codes_file": codes_name,
                            "wav_path": str(wav_file_path),
                            "pcm_path": str(pcm_file_path),
                            "codes_path": str(codes_file_path),
                            "audio_url": f"/api/outputs/{batch_id}/{wav_name}",
                            "peaks": compute_waveform_peaks(pcm, 64),
                        }
                        results.append(row)
                        _emit(
                            proto,
                            "item_done",
                            req_id=req_id,
                            batch_id=batch_id,
                            item=row,
                            telemetry=_telemetry_gib(meter.take()),
                        )
                    except BaseException as exc:
                        err_row = {
                            "id": item_id,
                            "index": idx,
                            "ok": False,
                            "text": text,
                            "role": role,
                            "role_name": item.get("role_name") or "",
                            "seed": seed,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        results.append(err_row)
                        _emit(proto, "item_done", req_id=req_id, batch_id=batch_id, item=err_row)

                wall_s = round(time.perf_counter() - batch_start, 3)
                pooled_rtf = round(total_wait_s / total_audio_s, 3) if total_audio_s > 0 else None
                summary = {
                    "batch_id": batch_id,
                    "saved_dir": str(out_dir),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "plan": session.plan.to_dict(),
                    "total_items": len(items),
                    "succeeded": sum(1 for r in results if r.get("ok")),
                    "failed": sum(1 for r in results if not r.get("ok")),
                    "total_audio_s": round(total_audio_s, 3),
                    "total_wait_s": round(total_wait_s, 3),
                    "wall_s": wall_s,
                    "pooled_rtf": pooled_rtf,
                    "zip_url": f"/api/outputs/{batch_id}.zip",
                    "items": results,
                }
                (out_dir / "batch.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                _emit(
                    proto,
                    "batch_done",
                    req_id=req_id,
                    batch=summary,
                    telemetry=_telemetry_gib(meter.take()),
                )
                continue

            _emit(proto, "error", req_id=req_id, cmd=str(cmd), error=f"Unknown command: {cmd}")
    finally:
        close_session()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
