"""Short-lived CUDA reference import. Never mix a CPU encoder with CUDA synthesis."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .cache import CKPT, REV, ROOT, sha, read, require
from .meter import Meter, cuda_identity


@dataclass(frozen=True, slots=True)
class Reference:
    """Immutable role tokens. A CUDA import or verified AR generation is required."""
    transcript: str
    payload: bytes
    frames: int
    source: str
    device: tuple

    def tensors(self, identity):
        import numpy as np
        import torch
        if not self.source in ("generated", "cuda:0"):
            raise ValueError("Unsupported reference source")
        if self.source == "cuda:0" and self.device != _device_key(identity):
            raise ValueError("Reference must use the synthesis device")
        array = np.frombuffer(self.payload, dtype=np.int64).reshape(10, self.frames)
        require(0 < self.frames and 0 <= array.min() <= array.max() < 4096, "Invalid role codes")
        return self.transcript, torch.from_numpy(array.copy())


def _device_key(device):
    return device["luid"], device["node"], device["pci"]


def role_tensors(refs, identity):
    if any(not isinstance(value, Reference) for value in refs.values()):
        raise TypeError("Use load_reference or generated_references, raw encoder tuples are not accepted")
    return {role: value.tensors(identity) for role, value in refs.items()}


def generated_references(run, roles):
    """Reuse the acoustic columns of verified autoregressive outputs only."""
    from lab.bench import get_refs, run_dir
    report = read(run_dir(run) / "report.json")
    require(report["revision"] == REV and report["args"]["name"] == run, "Generated reference revision")
    refs = get_refs(run, set(roles))
    require(set(refs) == set(roles), "Missing generated roles")
    for row in report["cases"]:
        if row["id"] in refs:
            require(row.get("ar_s", 0) > 0 and row["finish"] == "eos" and row["prompt_hash"],
                    "Expected autoregressive reference")
    return {k: Reference(text, tokens.contiguous().numpy().tobytes(), tokens.shape[1], "generated", ())
            for k, (text, tokens) in refs.items()}


def save_reference(wav, target):
    """Call before opening a Session. The child owns and releases its complete codec."""
    path = Path(target).resolve()
    if not path.is_relative_to((ROOT / "runs").resolve()) or path.exists():
        raise ValueError("Choose a new output directory under runs/")
    device = cuda_identity()
    subprocess.run([sys.executable, "-E", "-s", "-B", "-X", "utf8", "-u", "-m", __name__,
                    str(Path(wav).resolve()), str(path)],
                   cwd=ROOT, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    result = read(path / "reference.json")
    require(result["pid"] != os.getpid() and result["device"] == device and
            sha(wav) == result["wav_sha256"], "Reference worker identity")
    return result


def load_reference(directory, transcript):
    import numpy as np

    path = Path(directory)
    meta = read(path / "reference.json")
    require(meta["device"] == cuda_identity() and meta["revision"] == REV and
            meta["encoder"] == "cuda:0" and meta["codec_sha256"] == sha(CKPT / "codec.pth")
            and meta["codes_sha256"] == sha(path / "codes.npy"), "Reference identity or digest")
    codes = np.load(path / "codes.npy", allow_pickle=False)
    require(codes.dtype == np.int64 and codes.shape == (10, meta["frames"]) and
            0 <= codes.min() <= codes.max() < 4096 and isinstance(transcript, str)
            and transcript.strip(), "Invalid reference")
    return Reference(transcript, codes.tobytes(), meta["frames"], "cuda:0", _device_key(meta["device"]))


def _encode(wav, path):
    import soundfile as sf
    from lab.bench import torch, load_codec, np
    from lab.codec_probe import model_bytes
    from .codec import FULL

    require(path.is_relative_to((ROOT / "runs").resolve()), "Use a fresh output folder under runs/")
    path.mkdir(exist_ok=False)
    torch.set_num_threads(8)
    torch.manual_seed(1214)
    audio, rate = sf.read(wav, dtype="float32")
    require(rate == 44100 and audio.ndim == 1 and len(audio) >= 2048 and
            np.isfinite(audio).all(), "Expected mono 44100 Hz finite WAV")
    with torch.inference_mode(), Meter() as meter:
        meter.phase = "encode"
        torch.cuda.init()
        model = load_codec("modded_dac_vq", str(CKPT / "codec.pth"), device="cpu")
        assert model.sample_rate == rate and not model.training and model_bytes(model) == FULL
        model.cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        signal = torch.from_numpy(audio.copy()).view(1,1,-1).cuda()
        lengths = torch.tensor([len(audio)], dtype=torch.long, device="cuda")
        ids, counts = model.encode(signal, lengths)
        assert ids.is_cuda and counts.numel() == 1
        codes = ids[0, :, :int(counts.item())].contiguous().long().cpu()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        assert codes.ndim == 2 and codes.shape[0] == 10 and 0 <= int(codes.min()) <= int(codes.max()) < 4096
        with (path / "codes.npy").open("xb") as f:
            np.save(f, codes.numpy(), allow_pickle=False)
    meta = dict(encoder="cuda:0", device=cuda_identity(), revision=REV, pid=os.getpid(),
                codec_sha256=sha(CKPT / "codec.pth"), wav_sha256=sha(wav),
                codes_sha256=sha(path / "codes.npy"), frames=codes.shape[1], encode_s=seconds,
                meter=meter.summary())
    with (path / "reference.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    _encode(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
