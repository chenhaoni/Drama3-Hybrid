"""Symmetric per-128-column INT8, with a pinned digest over all codes and FP16 scales."""
import hashlib
import json
import re
import tempfile

from .cache import CKPT, SHARDS, REV, directory, inventory, publish, read, require, sha, sources

GROUP = 128
MATRICES = 328
PAYLOAD = 2_396_160_000
SAVING = 2_322_432_000
Q_HASH = "5b1858a58c40dac11172ca066391ebcaf729417934596030ab18eb7e7a6a9f02"


def classify(name):
    if re.fullmatch(r"model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj|mlp\.shared_expert\.(down|gate|up)_proj)\.weight",name):
        return "backbone"
    if re.fullmatch(r"audio_decoder_mtp(_shared)?\.layers\.\d+\.(eh_proj|transformer_layer\.(attention\.(wqkv|wo)|feed_forward\.w[123]))\.weight",name):
        return "shared" if "mtp_shared" in name else "residual"
    return "preserve"


def encode8(x):
    import torch

    if x.dtype != torch.float32 or x.device.type != "cpu" or x.ndim != 2 or x.shape[1] % GROUP:
        raise ValueError("Expected FP32 matrix in complete 128-column groups")
    g = x.reshape(-1, GROUP)
    require(torch.isfinite(g).all(), "Nonfinite weights")
    mx = g.abs().amax(dim=1, keepdim=True)
    s = torch.where(mx == 0., 1., (mx / 127.).clamp_min(2**-24)).to(torch.float16)
    require(torch.isfinite(s).all() and (s > 0).all(), "Invalid FP16 scale")
    q = torch.round(g / s.float()).clamp_(-127, 127).to(torch.int8).reshape_as(x)
    return q.numpy().copy(), s.reshape(len(x), -1).numpy().copy()


def selected():
    names = sorted(n for n in inventory() if classify(n) != "preserve")
    require(len(names) == MATRICES, "W8 matrix set")
    return names


def _digest(rows):
    items = sorted((n, r["code"], r["scale"]) for n, r in rows.items())
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def _prepare(folder):
    import numpy as np
    from safetensors import safe_open

    source = sources(True)
    rows = {}
    locations = inventory()
    names = selected()
    size = 0
    for shard in SHARDS:
        with safe_open(str(CKPT / shard), framework="pt", device="cpu", backend="pread") as reader:
            for i, name in enumerate(names):
                file, _, _, shape, dtype = locations[name]
                if file != shard:
                    continue
                require(dtype == "BF16" and len(shape) == 2, name)
                q, s = encode8(reader.get_tensor(name).float())
                path = folder / f"{i:03d}.npz"
                with path.open("xb") as f:
                    np.savez(f, q=q, s=s)
                rows[name] = dict(file=path.name, code=hashlib.sha256(q).hexdigest(),
                                  scale=hashlib.sha256(s).hexdigest(), sha256=sha(path))
                size += q.nbytes + s.nbytes
                del q, s
    require(_digest(rows) == Q_HASH and size == PAYLOAD, "W8 calibration mismatch")
    return dict(revision=REV, sources=source, payload=size, rows=rows, group=GROUP)


class Weights:
    """Check all manifest identities up front and each tensor before upload."""

    def __init__(self, parent):
        self.path = directory(parent, "w8g128_all", PAYLOAD)
        if not self.path.exists():
            stage = tempfile.mkdtemp(dir=self.path.parent, prefix=".w8-")
            folder = self.path.parent / stage
            publish(folder, self.path, _prepare(folder))
        doc = read(self.path / "manifest.json")
        self.rows = doc["rows"]
        require(doc["revision"] == REV and doc["group"] == GROUP and doc["payload"] == PAYLOAD
                and doc["sources"] == sources(False) and sorted(self.rows) == selected()
                and _digest(self.rows) == Q_HASH, "Invalid INT8 cache")
        for i, name in enumerate(sorted(self.rows)):
            require(self.rows[name]["file"] == f"{i:03d}.npz", name)

    def get(self, name):
        import numpy as np

        row = self.rows[name]
        path = self.path / row["file"]
        require(path.resolve() == path and sha(path) == row["sha256"], name)
        with np.load(path, allow_pickle=False) as data:
            q, s = data["q"], data["s"]
        shape = inventory()[name][3]
        require(q.dtype == np.int8 and q.shape == shape and s.dtype == np.float16
                and s.shape == (shape[0], shape[1] // GROUP)
                and hashlib.sha256(q).hexdigest() == row["code"]
                and hashlib.sha256(s).hexdigest() == row["scale"], name)
        return q, s

    def verify(self):
        for name in self.rows:
            self.get(name)
        return Q_HASH
