"""CLI for the isolated v2 engine. Output is always a new directory."""
import argparse
import json
from pathlib import Path

from lab.plan import GIB
from .plan import TIERS, plan


def options(p):
    p.add_argument("--target", type=int, choices=TIERS, help="simulate an explicit VRAM tier in GiB")
    p.add_argument("--mode", choices=["auto","full","A","B2"], default="auto")
    p.add_argument("--gpu-slots", type=int)
    p.add_argument("--warm-slots", type=int)
    p.add_argument("--cache-gib", type=int, default=0, help="B2 warm + LRU budget")


def policy(a):
    return dict(target=a.target, mode=a.mode, gpu_slots=a.gpu_slots,
                warm_slots=a.warm_slots, cache_budget=a.cache_gib * GIB)


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def batch(a):
    from .cache import ROOT, read, require
    from .meter import Meter
    from .reference import load_reference
    from .session import Session, choose, np

    out = a.output.resolve()
    require(out.is_relative_to((ROOT / "runs").resolve()), "Use a new folder under runs/")
    spec = read(a.input)
    require(isinstance(spec["requests"], list) and spec["requests"], "Missing requests")
    refs = {role: load_reference(a.input.parent / v["directory"], v["transcript"])
            for role, v in spec.get("references", {}).items()}
    out.mkdir(exist_ok=False)
    results = []
    with Meter() as meter:
        p = choose(meter, **policy(a))
        with Session(p, a.cache, refs, meter=meter, strict_hits=a.strict_hits) as engine:
            engine.plan_prefixes(spec["requests"])
            for i, case in enumerate(spec["requests"]):
                name = f"request_{i:04d}"
                row, codes, pcm = engine.generate(case, label=name)
                for key, array in (("codes", codes), ("pcm", pcm)):
                    with (out / f"{name}_{key}.npy").open("xb") as file:
                        np.save(file, array, allow_pickle=False)
                results.append(dict(row, name=name, frames=len(codes), sample_rate=44100))
    meter.save(out / "meter.json")
    dump(out / "report.json", dict(session=engine.log, outputs=results, meter=meter.summary()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan", help="deterministic policy only, no CUDA")
    options(p)
    for name in ("free-vram", "available-ram", "commit-headroom"):
        p.add_argument("--" + name, type=int, required=True, help="available GiB")
    p = sub.add_parser("prepare", help="build or verify immutable expert and W8 caches")
    p.add_argument("cache", type=Path)
    p = sub.add_parser("encode", help="new reference from mono 44.1 kHz WAV in a separate CUDA process")
    p.add_argument("wav", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("batch", help="generate codes and mono float32 arrays")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--strict-hits", action="store_true")
    options(p)
    a = parser.parse_args()
    if a.action == "plan":
        result = plan(a.free_vram*GIB, a.available_ram*GIB, a.commit_headroom*GIB, **policy(a)).to_dict()
    elif a.action == "prepare":
        from .cache import ensure_cold, COLD_HASH
        from .quant import Weights
        result = dict(path=str(ensure_cold(a.cache)), sha256=COLD_HASH, w8=Weights(a.cache).verify())
    elif a.action == "encode":
        from .reference import save_reference
        result = save_reference(a.wav, a.output)
    else:
        return batch(a)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
