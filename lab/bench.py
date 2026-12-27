"""Measure the local FP8 path. Use --trace for diagnostic runs, never as clean timing."""

# ruff: noqa: E402
# The cold start measurement includes imports of the model, framework and codec.
import time

START = time.perf_counter()
from .env import BASE, CKPT, ROOT, verify
from .device import devices
from .plan import plan
import argparse
import gc
import hashlib
import json
import os
import re
import sys
import subprocess
import platform
import numpy as np
import psutil
import soundfile as sf
import torch
from fp8_offload import load_offloaded_model
from fish_speech.models.text2semantic.fish_omni import generate
from fish_speech.models.dac.inference import load_model as load_codec

now = time.perf_counter
GIB = 2**30
POOL_FIELDS = ("calls", "bytes_transferred", "experts_transferred")
PROCESS = psutil.Process()
SAMPLING = dict(max_new_tokens=192, temperature=0.7, top_p=0.7, top_k=30, prefill_chunk_size=32)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pool_stats(pool):
    return {k: int(getattr(pool, k)) for k in POOL_FIELDS}


def peaks():
    mi = PROCESS.memory_info()
    return dict(
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        peak_working_set=mi.peak_wset,
        peak_commit=mi.peak_pagefile,
        current_rss=mi.rss,
        available_ram=psutil.virtual_memory().available,
    )


def reset():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def safe_name(s):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", s):
        raise ValueError(s)
    return s


def run_dir(name):
    return ROOT / "runs" / safe_name(name)


def start_info(args):
    verify()
    slots = None if args.expert_slots in (None, "auto") else int(args.expert_slots)
    forecast = plan(args.budget, args.variant, slots)
    gpu_floor, ram_floor = forecast.minimum_free(bool(args.profile), args.split_storage)
    # On Windows the CUDA driver can report more available bytes than nvidia-smi.
    # Check physical headroom before this process creates its CUDA context.
    _, physical_free, _ = devices()
    torch.set_num_threads(8)
    torch.cuda.init()
    cuda_free, total = torch.cuda.mem_get_info()
    free = min(cuda_free, int(physical_free * GIB))
    avail = psutil.virtual_memory().available
    if free < gpu_floor * GIB or avail < ram_floor * GIB:
        raise RuntimeError(
            f"Insufficient margin now: free / requested VRAM {free / GIB:.1f} / {gpu_floor:.1f}, "
            f"RAM {avail / GIB:.1f} / {ram_floor:.1f} GiB"
        )
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,power.limit,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv",
        ],
        text=True,
    )
    print(gpu)
    return dict(
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        revision=BASE["revision"],
        fish=BASE["fish"],
        offload=BASE["offload"],
        ref_hash=digest(json.dumps(BASE["files"], sort_keys=True).encode()),
        version=platform.platform(),
        gpu=gpu,
        device_total=total,
        device_free=free,
        smi_free_before=int(physical_free * GIB),
        cuda_free_after=cuda_free,
        available_ram=avail,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=sys.version,
        threads=torch.get_num_threads(),
        graph=os.environ["FISH_DRAMA3_CUDA_GRAPH"],
        args=vars(args),
        sampling=SAMPLING.copy(),
    )


def make_prompt(model, case, refs):
    r = case.get("role")
    texts, codes = ([], []) if not r else ([refs[r][0]], [refs[r][1]])
    return generate.build_drama3_prompt(case["text"], model.tokenizer, model.config, texts, codes)


def get_refs(name, required=None):
    if name is None:
        return {}
    d = run_dir(name)
    report = json.loads((d / "report.json").read_text("utf8"))
    assert report["revision"] == BASE["revision"]
    refs = {}
    for case in report["cases"]:
        key = safe_name(case["id"])
        if required is not None and key not in required:
            continue
        frames = np.load(d / f"{key}.npy", allow_pickle=False)
        assert case["finish"] == "eos" and digest(frames) == case["frame_hash"]
        refs[key] = (case["text"], torch.from_numpy(frames[:, 1:].copy()).T.long())
    return refs


def codec_load():
    return load_codec("modded_dac_vq", str(CKPT / "codec.pth"), device="cpu").cuda()


def decode(codec, frames):
    codes = frames[:, 1:].T.contiguous().long().unsqueeze(0).cuda()
    audio = codec.from_indices(codes)[0, 0].float().cpu().numpy()
    if not (len(audio) and np.isfinite(audio).all()):
        raise RuntimeError("Invalid PCM")
    return audio


@torch.inference_mode()
def run(args):
    report = start_info(args)
    cases = json.loads(
        (ROOT / "workloads" / (safe_name(args.workload) + ".json")).read_text("utf8")
    )
    if args.split:
        cases = [c for c in cases if c.get("split") == args.split]
        if not cases:
            raise ValueError(f"No {args.split} cases in {args.workload}")
    assert 0 < len(cases) == len({safe_name(c["id"]) for c in cases})
    refs = get_refs(args.refs, {c["role"] for c in cases if "role" in c})
    report["references"] = {k: digest(v[1].numpy()) for k, v in refs.items()}
    out = run_dir(args.name)
    out.mkdir(exist_ok=False)
    generate.tqdm = lambda a: a
    torch.cuda.reset_peak_memory_stats()
    load_start = now()
    if (
        args.variant == "base"
        and args.expert_slots is None
        and not args.profile
        and not args.split_storage
    ):
        model = load_offloaded_model(CKPT, gpu_budget_gib=args.budget)
    else:
        from .compact import load_variant

        ranking = None
        if args.profile:
            profile = json.loads(
                (ROOT / "results" / (safe_name(args.profile) + ".json")).read_text("utf8")
            )
            if profile["revision"] != BASE["revision"]:
                raise ValueError("Wrong profile revision")
            ranking = profile["ranking"]
            report["profile_hash"] = digest(json.dumps(ranking).encode())
        slots = plan(
            args.budget,
            args.variant,
            None if args.expert_slots in (None, "auto") else int(args.expert_slots),
        ).slots
        model = load_variant(args.budget, args.variant, slots, ranking, split=args.split_storage)
        report["slot_plan"] = model.slot_plan
    torch.cuda.synchronize()
    report.update(
        setup_s=load_start - START,
        load_s=now() - load_start,
        load_peaks=peaks(),
        cases=[],
        resident_layers=sum(
            layer.mlp.experts.w13_weight.is_cuda for layer in model.backbone.model.layers
        ),
    )
    torch.cuda.reset_peak_memory_stats()
    outputs = []
    pool = model.offload_pool
    for case in cases:
        k = case["id"]
        torch.manual_seed(case["seed"])
        torch.cuda.manual_seed_all(case["seed"])
        before = pool_stats(pool)
        if args.trace:
            from .trace import Recorder

            trace = Recorder(model)
        torch.cuda.synchronize()
        request = now()
        prompt = make_prompt(model, case, refs)
        ar_start = now()
        if hasattr(model.backbone, "prepare_prompt"):
            model.backbone.prepare_prompt(prompt)
        frames, finish = generate.generate_drama3(model, prompt, **SAMPLING)
        torch.cuda.synchronize()
        end = now()
        delta = {key: v - before[key] for key, v in pool_stats(pool).items()}
        rec = dict(
            **case,
            prompt_rows=len(prompt),
            prompt_hash=digest(prompt.numpy()),
            frames=len(frames),
            finish=finish,
            frame_hash=digest(frames.numpy()),
            ar_s=end - ar_start,
            prompt_s=ar_start - request,
            staging=delta,
            peaks=peaks(),
        )
        if args.trace:
            rec["trace"] = trace.finish(
                out / k, prompt, frames, finish, ar_start, end, before, delta
            )
            del trace
        outputs.append(frames)
        report["cases"].append(rec)
        print(
            k, finish, len(frames), round(rec["ar_s"], 3), "s", rec["frame_hash"][:12], flush=True
        )
        if not len(frames):
            raise RuntimeError("No audio frames")
    report.update(ar_peaks=peaks(), pool=pool.stats())
    t = now()
    del model, pool
    reset()
    report["unload_s"] = now() - t
    torch.cuda.reset_peak_memory_stats()
    t = now()
    codec = codec_load()
    torch.cuda.synchronize()
    report["codec_load_s"] = now() - t
    rate = int(codec.sample_rate)
    report["sample_rate"] = rate
    for frames, rec in zip(outputs, report["cases"]):
        t = now()
        audio = decode(codec, frames)
        ready = now()
        if "first_pcm_s" not in report:
            report["first_pcm_s"] = ready - START
        k = rec["id"]
        sf.write(out / (k + ".wav"), audio, rate, subtype="FLOAT")
        written = now()
        if "first_wav_s" not in report:
            report["first_wav_s"] = written - START
        np.save(out / (k + ".npy"), frames.numpy(), allow_pickle=False)
        rec.update(
            codec_s=ready - t,
            wav_write_s=written - ready,
            pcm_hash=digest(audio),
            audio_s=len(audio) / rate,
            peak=float(abs(audio).max()),
            rms=float(np.square(audio, dtype=np.float64).mean() ** 0.5),
        )
        rec["ar_rtf"] = rec["ar_s"] / rec["audio_s"]
    report["total_to_last_wav_s"] = written - START
    report["offline_rtf"] = report["total_to_last_wav_s"] / sum(
        c["audio_s"] for c in report["cases"]
    )
    report["codec_peaks"] = peaks()
    save_json(out / "report.json", report)
    print(
        "first PCM / total through WAV / RTF",
        report["first_pcm_s"],
        report["total_to_last_wav_s"],
        report["offline_rtf"],
    )
    print(
        "GPU peak allocated GiB",
        max(report[k]["allocated"] for k in ("ar_peaks", "codec_peaks", "load_peaks")) / GIB,
    )


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--workload", default="smoke")
    p.add_argument(
        "--split",
        choices=["train", "test"],
        help="restrict a labelled benchmark to one fixed split",
    )
    p.add_argument("--refs")
    p.add_argument(
        "--budget",
        type=float,
        default=10.0,
        help="weights + staging pool ceiling in GiB, not a physical VRAM cap",
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--expert-slots", help="exact global GPU expert count 0..10240 or auto")
    p.add_argument(
        "--split-storage",
        action="store_true",
        help="place each routed expert only once, on CPU or GPU",
    )
    p.add_argument("--profile", help="name of a local expert ranking in results/")
    p.add_argument("--variant", choices=["base", "head", "compact", "embed"], default="base")
    return p.parse_args()


if __name__ == "__main__":
    run(cli())
