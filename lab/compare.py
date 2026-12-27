"""Compare matched requests across layouts. Report mismatches without time-aligning audio."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import soundfile as sf
from .plan import BANK, EXPERT, LAYERS

ROOT = Path(__file__).resolve().parents[1]


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def verified(path, c):
    frames = np.load(path / (c["id"] + ".npy"), allow_pickle=False)
    wav, rate = sf.read(path / (c["id"] + ".wav"), dtype="float32")
    assert len(frames) == c["frames"] and digest(frames) == c["frame_hash"]
    assert np.isfinite(wav).all() and digest(wav) == c["pcm_hash"]
    return frames, wav.astype(np.float64), rate


def audio_diff(x, y):
    if x.shape != y.shape:
        return {"length_equal": False}
    rms = np.square(x - y).mean() ** 0.5
    power = np.square(x).mean() ** 0.5
    return dict(
        length_equal=True,
        max_abs=float(abs(x - y).max()),
        rmse=float(rms),
        snr_db=float(20 * np.log10(power / rms)) if power and rms else None,
    )


def read_report(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(name)
    path = ROOT / "runs" / name
    rep = json.loads((path / "report.json").read_text("utf8"))
    return path, rep


def compare(base, other):
    first, a = read_report(base)
    second, b = read_report(other)
    for k in ("revision", "fish", "offload", "sampling", "ref_hash", "sample_rate"):
        if a[k] != b[k]:
            raise ValueError(f"{k} differs")
    records = []
    original = {c["id"]: c for c in a["cases"]}
    if not b["cases"]:
        raise ValueError("Empty candidate")
    ordering = list(range(LAYERS * BANK))
    if name := b["args"].get("profile"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(name)
        rank = json.loads((ROOT / "results" / (name + ".json")).read_text("utf8"))
        ordering = rank["ranking"]
        assert hashlib.sha256(json.dumps(ordering).encode()).hexdigest() == b["profile_hash"]
    slots = b.get("slot_plan", {}).get("slots", b["resident_layers"] * BANK)
    cold = np.ones(LAYERS * BANK, dtype=bool)
    cold[ordering[:slots]] = False
    cold = cold.reshape(LAYERS, BANK)
    for c in b["cases"]:
        k = c["id"]
        ref = original[k]
        for field in ("prompt_hash", "prompt_rows", "text", "seed"):
            if ref[field] != c[field]:
                raise ValueError(f"Different {field} for {k}")
        gold, x, s1 = verified(first, ref)
        actual, y, s2 = verified(second, c)
        assert s1 == s2
        n = min(len(actual), len(gold))
        changes = np.flatnonzero((actual[:n] != gold[:n]).any(axis=1))
        rec = dict(
            id=k,
            finish=c["finish"],
            finish_equal=ref["finish"] == c["finish"],
            frames=len(actual),
            reference_frames=len(gold),
            frame_hash_equal=ref["frame_hash"] == c["frame_hash"],
            first_different_frame=int(changes[0])
            if len(changes)
            else (n if len(actual) != len(gold) else None),
            pcm_equal=c["pcm_hash"] == ref["pcm_hash"],
            pcm=audio_diff(x, y),
        )
        if "trace" in c and "trace" in ref:
            with (
                np.load(first / (k + ".npz"), allow_pickle=False) as t,
                np.load(second / (k + ".npz"), allow_pickle=False) as v,
            ):
                rec["equal_arrays"] = {
                    item: bool(np.array_equal(t[item], v[item]))
                    for item in (
                        "prompt",
                        "ids",
                        "weights",
                        "pre_chunks",
                        "hidden_bf16",
                        "layer39_bf16",
                        *(
                            k
                            for k in ("layer2_bf16", "layer19_bf16")
                            if k in t.files and k in v.files
                        ),
                    )
                }
                ids = t["ids"]
                n = ref["prompt_rows"]
                misses = int(cold[np.arange(LAYERS)[None, :, None], ids[n:]].sum())
                pre = at = 0
                for m in t["pre_chunks"].tolist():
                    pre += sum(
                        int(cold[layer, np.unique(ids[at : at + m, layer])].sum())
                        for layer in range(LAYERS)
                    )
                    at += m
                assert at == n
                rec.update(
                    requests=ids[n:].size,
                    estimated_decode=misses * EXPERT,
                    estimated_prefill=pre * EXPERT,
                    measured_decode=c["trace"]["decode_staging"]["bytes_transferred"],
                    measured_prefill=c["trace"]["prefill_staging"]["bytes_transferred"],
                )
        records.append(rec)
    totals = {
        key: sum(c[key] for c in records)
        for key in (
            "requests",
            "estimated_decode",
            "measured_decode",
            "estimated_prefill",
            "measured_prefill",
        )
        if all(key in c for c in records)
    }
    if totals.get("requests"):
        totals["predicted_hits"] = 1 - totals["estimated_decode"] / EXPERT / totals["requests"]
    return dict(
        reference=base,
        candidate=other,
        revision=a["revision"],
        slots=slots,
        cases=len(records),
        frame_hash_equal=sum(c["frame_hash_equal"] for c in records),
        finish_equal=sum(c["finish_equal"] for c in records),
        pcm_equal=sum(c["pcm_equal"] for c in records),
        trace_pairs=sum("equal_arrays" in c for c in records),
        trace_equal=sum(
            bool(c.get("equal_arrays")) and all(c["equal_arrays"].values()) for c in records
        )
        if any("equal_arrays" in c for c in records)
        else None,
        traffic=totals,
        measurements=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("candidate")
    args = p.parse_args()
    result = compare(args.reference, args.candidate)
    path = ROOT / "results" / (args.reference + "-vs-" + args.candidate + ".json")
    path.write_text(json.dumps(result, indent=2) + "\n", "utf8")
    print({k: v for k, v in result.items() if k != "measurements"})
