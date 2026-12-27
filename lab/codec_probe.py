"""Compare full and decode-only Codec in *separate* cold processes with saved VQ codes.

The processing graph is the original from_indices. This is intentionally a
separate component and must never be reused as a reference encoder.
"""

from .bench import (
    CKPT,
    ROOT,
    BASE,
    now,
    verify,
    torch,
    load_codec,
    decode,
    digest,
    peaks,
    save_json,
    np,
)
from .device import devices
from .compare import read_report, verified, audio_diff
from .plan import GIB
import argparse
import json


def model_bytes(model):
    return sum(t.nbytes for t in (*model.parameters(), *model.buffers()))


def decoder_only(model):
    from fish_speech.models.dac.modded_dac import WindowLimitedTransformer

    expected = {
        "encoder.block.4.block.5": 512,
        "quantizer.pre_module": 128,
        "quantizer.post_module": 128,
    }
    found = {name: m for name, m in model.named_modules() if hasattr(m, "causal_mask")}
    if set(found) != set(expected) or model.training:
        raise ValueError("This experiment is restricted to the verified eager evaluation graph")
    for name, layer in found.items():
        mask = layer.causal_mask
        if (
            type(layer) is not WindowLimitedTransformer
            or not layer.causal
            or layer.window_size != expected[name]
            or layer.use_kv_cache
            or "causal_mask" not in layer._non_persistent_buffers_set
            or mask.device.type != "cpu"
            or mask.shape != (32768, 32768)
            or mask.dtype != torch.bool
        ):
            raise ValueError(f"Unexpected attention module at {name}")
    # WindowLimitedTransformer.forward always passes the per-sequence mask
    # explicitly. None makes an unforeseen attempt to use the fallback fail.
    for layer in found.values():
        layer.causal_mask = None
    masks = len(found) * GIB
    remaining = model_bytes(model)
    # DownsampleResidualVectorQuantize.decode uses both codebooks, the post
    # module and upsample, then DAC.from_indices runs the waveform decoder.
    model.encoder = None
    model.quantizer.downsample = None
    model.quantizer.pre_module = None
    for_encoding = remaining - model_bytes(model)
    return dict(masks=masks, encoder_only=for_encoding)


def load_for_decode(lean=True):
    model = load_codec("modded_dac_vq", str(CKPT / "codec.pth"), device="cpu")
    full = model_bytes(model)
    removed = decoder_only(model) if lean else {}
    used = model_bytes(model)
    assert used + sum(removed.values()) == full
    return model.cuda(), dict(full=full, removed=removed, loaded=used)


def test_sequences():
    for source in ("eval1360", "base10", "pilot"):
        path, report = read_report(source)
        assert report["revision"] == BASE["revision"]
        for case in report["cases"]:
            if source == "base10" and case["id"] != "edit":
                continue
            if source == "pilot" and case["id"] != "S2C":
                continue
            frames, wav, rate = verified(path, case)
            assert rate == 44100
            yield case["id"], frames, wav
            if source == "base10":
                for count in (8, 1):
                    yield f"prefix_{count}", frames[:count], None


@torch.inference_mode()
def run(lean):
    verify()
    torch.set_num_threads(8)
    torch.manual_seed(1214)
    if devices()[1] < 8:
        raise RuntimeError("Need room to measure the full Codec independently")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    begin = now()
    codec, layout = load_for_decode(lean)
    torch.cuda.synchronize()
    stats = dict(
        layout=layout,
        load_s=now() - begin,
        allocated_after_load=torch.cuda.memory_allocated() - initial,
        cases=[],
    )
    for name, frames, ref in test_sequences():
        codes = torch.from_numpy(frames.copy())
        start = now()
        samples = decode(codec, codes)
        elapsed = now() - start
        assert len(samples) == len(frames) * 2048 and codec.sample_rate == 44100
        out = dict(
            id=name,
            frames=len(frames),
            frame_hash=digest(frames),
            samples=len(samples),
            pcm_hash=digest(samples),
            elapsed_s=elapsed,
        )
        if ref is not None:
            out["vs_original_order"] = audio_diff(ref, samples.astype(np.float64))
        stats["cases"].append(out)
    stats["peaks"] = peaks()
    return stats


def evaluate():
    folder = ROOT / "results"
    full, slim = [
        json.loads((folder / f"codec-{k}.json").read_text("utf8")) for k in ("full", "decode")
    ]
    for a, b in zip(full["cases"], slim["cases"], strict=True):
        assert all(a[k] == b[k] for k in ("id", "frames", "frame_hash", "samples"))
    for data in (full, slim):
        print(
            data["layout"],
            "load",
            data["allocated_after_load"] / GIB,
            "peak",
            data["peaks"]["allocated"] / GIB,
        )
    changed = [
        x["id"]
        for x, y in zip(full["cases"], slim["cases"], strict=True)
        if x["pcm_hash"] != y["pcm_hash"]
    ]
    result = dict(
        revision=BASE["revision"],
        cases=len(full["cases"]),
        mismatches=changed,
        load_delta_bytes=full["allocated_after_load"] - slim["allocated_after_load"],
        peak_delta_bytes=full["peaks"]["allocated"] - slim["peaks"]["allocated"],
    )
    print(result)
    save_json(folder / "codec-diff.json", result)
    if changed:
        raise RuntimeError("Decode-only output diverged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("full", "decode", "compare"))
    mode = parser.parse_args().mode
    if mode == "compare":
        evaluate()
    else:
        save_json(ROOT / "results" / f"codec-{mode}.json", run(mode == "decode"))
