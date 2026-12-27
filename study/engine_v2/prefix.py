"""Aligned snapshots with immutable host payloads and in-place CUDA restore."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import warnings

from .cache import BASE, CKPT, ROOT, RANK_HASH, REV, sha
from .quant import Q_HASH
from .prefill import CHUNK
from lab.bench import torch, SAMPLING, generate, digest, now
from lab.prefix import collect, buffers, restore, prefill
from safetensors.torch import load as unpack, save as pack

LIMIT = 512
HERE = Path(__file__).parent
assert CHUNK == SAMPLING["prefill_chunk_size"] == 32


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def aligned_rows(common):
    """Keep row n available, because the tower at n-1 uses label n."""
    if type(common) is not int or common < 0:
        raise ValueError("Invalid shared prefix length")
    return CHUNK * ((common - 1) // CHUNK) if common else 0


def common_rows(prompts):
    if not prompts:
        return 0
    base = prompts[0]
    shared = len(base)
    for prompt in prompts[1:]:
        shared = min(shared, len(prompt))
        mismatch = torch.nonzero(torch.any(base[:shared] != prompt[:shared], dim=1))
        if len(mismatch):
            shared = int(mismatch[0].item())
    return shared


def identity(m, plan, refs, device):
    engine = list(HERE.glob("*.py")) + list(HERE.parent.glob("*.py"))
    engine.extend(ROOT / "lab" / n for n in ("compact.py", "prefix.py", "bench.py"))
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in engine}
    return dict(schema="drama3-v2", revision=REV, profile=RANK_HASH,
                reference_source=hashlib.sha256(canonical(BASE["files"])).hexdigest(),
                engine=hashlib.sha256(canonical(sources)).hexdigest(), plan=plan.to_dict(),
                quantized_weights=Q_HASH if plan.quantized else None,
                tokenizer=sha(CKPT / "tokenizer.json"), config=sha(CKPT / "config.json"),
                dtype=str(m.backbone.dtype), sampling=dict(SAMPLING), limit=LIMIT, attention="prefix",
                torch=str(torch.__version__), cuda=torch.version.cuda, device=device,
                capability=list(torch.cuda.get_device_capability(0)),
                reference_keys={k: dict(transcript_sha256=hashlib.sha256(s.encode("utf8")).hexdigest(),
                                        codes_sha256=digest(c.numpy())) for k, (s, c) in refs.items()})


def key_for(ctx, role, prompt, n):
    if (type(n) is not int or n <= 0 or n % CHUNK or role not in ctx["reference_keys"]
            or prompt.ndim != 2 or not n < len(prompt) <= LIMIT - SAMPLING["max_new_tokens"]
            or prompt.shape[1] != 11 or prompt.device.type != "cpu" or prompt.dtype != torch.int64):
        raise ValueError("Invalid role or prefix boundary")
    data = {name: v for name, v in ctx.items() if name != "reference_keys"}
    data.update(ctx["reference_keys"][role])
    return dict(**data, role=role, n=n, prompt_dtype=str(prompt.dtype), prompt_cols=prompt.shape[1],
                prompt_n_plus_1_sha256=digest(prompt[:n+1].numpy()))


def signature(m):
    # Retain this tuple in memory only. Never persist addresses across processes.
    s=tuple((name,t.data_ptr(),tuple(t.shape),tuple(t.stride()),t.dtype,t.device)
            for name,t in buffers(m,LIMIT,LIMIT))
    if (m.cache_capacity!=LIMIT or len(s)!=106 or len({z[1] for z in s})!=106
            or sum(name.endswith("_cache") for name,*_ in s)!=46
            or sum(name.endswith("_state") for name,*_ in s)!=60
            or any(not ptr for _,ptr,*_ in s)):
        raise RuntimeError("Unexpected graph state structure")
    return s

def same_addresses(m,expected):
    if signature(m)!=expected:
        raise RuntimeError("Captured buffer moved or resized; recapture required")

def check_shapes(m,n,state):
    live=dict(buffers(m,n,n))
    if set(state)!=set(live) or len(live)!=106:
        raise ValueError("Wrong snapshot tensor set")
    for name,v in state.items():
        w=live[name]
        if (v.device.type!="cpu" or v.dtype!=w.dtype or v.shape!=w.shape or
                not v.is_contiguous()):
            raise ValueError("Incompatible tensor "+name)


def _seal(encoded, rows):
    h = hashlib.sha256(encoded)
    for name, dtype, shape, raw in rows:
        h.update(canonical([name, str(dtype), list(shape)]))
        h.update(raw)
    return h.hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class Snapshot:
    """No caller-owned tensor is retained. Only the restore helper sees transient views."""
    encoded: bytes
    _rows: tuple
    hash: str

    def __init__(self, m, key, state, expected_hash=None):
        check_shapes(m, key["n"], state)
        encoded = canonical(key)
        rows = tuple((name, t.dtype, tuple(t.shape), t.view(torch.uint8).numpy().tobytes())
                     for name, t in sorted(state.items()))
        seal = _seal(encoded, rows)
        if expected_hash is not None and seal != expected_hash:
            raise ValueError("Snapshot checksum mismatch")
        object.__setattr__(self, "encoded", encoded)
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "hash", seal)

    def bytes(self):
        return sum(len(row[-1]) for row in self._rows)

    def matches(self, key):
        return key is not None and self.encoded == canonical(key)

    def verify(self, key, strict=False):
        if not self.matches(key):
            raise ValueError("Snapshot key mismatch")
        if strict and self.hash != _seal(self.encoded, self._rows):
            raise ValueError("Snapshot checksum mismatch")

    def copy_into(self, m, n):
        # torch.frombuffer has no read-only tensor flag. Keep the transient
        # views entirely inside this scope, exclusively as copy_ sources.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable.*", category=UserWarning)
            state = {k: torch.frombuffer(raw, dtype=dt).view(shape) for k, dt, shape, raw in self._rows}
        restore(m, n, state)

    def persist(self, path):
        path = Path(path)
        if path.suffix != ".safetensors":
            raise ValueError("Expected .safetensors")
        state = {k: torch.frombuffer(bytearray(raw), dtype=dt).view(shape) for k, dt, shape, raw in self._rows}
        state["__key__"] = torch.tensor(list(self.encoded), dtype=torch.uint8)
        blob = pack(state)
        with path.open("xb") as file:
            file.write(blob)
        return dict(file=path.name, file_bytes=len(blob), file_sha256=hashlib.sha256(blob).hexdigest(),
                    state_sha256=self.hash, key=json.loads(self.encoded), payload_bytes=self.bytes())


def read_snapshot(m, path, record, expected):
    path = Path(path)
    if expected is None or canonical(record["key"]) != canonical(expected):
        raise ValueError("Unmatched expected key")
    n = expected["n"]
    if type(n) is not int or not 0 < n < LIMIT or n % CHUNK:
        raise ValueError("Unexpected prefix size")
    size = sum(t.nbytes for _, t in buffers(m, n, n))
    if (path.suffix != ".safetensors" or path.name != record["file"] or size != record["payload_bytes"]
            or path.stat().st_size != record["file_bytes"] or not size < record["file_bytes"] <= size + 2**20):
        raise ValueError("Unexpected archive length or name")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != record["file_sha256"]:
        raise ValueError("Archive checksum mismatch")
    d = unpack(payload)
    key = d.pop("__key__")
    if key.dtype != torch.uint8 or key.ndim != 1 or key.numpy().tobytes() != canonical(expected):
        raise ValueError("Embedded key mismatch")
    return Snapshot(m, expected, d, record["state_sha256"])


def capture_at_boundary(m,expected,key):
    n=key["n"]
    if m.backbone.offset!=n:
        raise RuntimeError("Capture not at a complete chunk boundary")
    same_addresses(m,expected)
    torch.cuda.synchronize()
    start=now()
    state=collect(m,n)
    copied=now()
    snap=Snapshot(m,key,state)
    checked=now()
    same_addresses(m,expected)
    return snap,dict(copy_ms=(copied-start)*1000,seal_ms=(checked-copied)*1000,
        captured_offset=n,payload_bytes=snap.bytes(),state_sha256=snap.hash,
        count=len(state),stable=True)

def apply_snapshot(m,expected,snapshot,key,strict=False):
    begin=now()
    snapshot.verify(key,strict)
    same_addresses(m,expected)
    n=key["n"]
    if m.backbone.offset!=0 or len(m.backbone.prompt_features)<=n:
        raise RuntimeError("prepare_prompt must precede resume")
    ready=now()
    snapshot.copy_into(m,n)
    m.backbone.offset=n
    copied=now()
    same_addresses(m,expected)
    if m.backbone.offset!=n:
        raise RuntimeError("Wrong prompt cursor")
    return dict(strict=bool(strict),verify_ms=(ready-begin)*1000,copy_ms=(copied-ready)*1000,
        restore_ms=(now()-begin)*1000,offset=n,kv_unchanged=46,linears_unchanged=60)

def resume_graph(m,g,prompt,n):
    """Continue original 32-row chunks; sample with full target history and absolute positions."""
    end=len(prompt)
    cap=end+SAMPLING["max_new_tokens"]
    if not (0<n<end and n%CHUNK==0 and cap<=g.limit and m.backbone.offset==n):
        raise ValueError("Invalid resume range")
    if generate.Drama3DecodeGraphs.for_model(m,cap) is not g:
        raise RuntimeError("Unexpected graph")
    # Same pairing as stock. In particular row n-1 was cached using label n.
    frames=torch.zeros((cap,prompt.shape[1]),dtype=torch.long,device=m.device)
    frames[:end]=prompt.to(m.device)
    hidden=prefill(m,prompt,start=n)
    if m.backbone.offset!=end:
        raise RuntimeError("Prompt not consumed")
    g.start(hidden,end-1,frames[:end],SAMPLING["temperature"],SAMPLING["top_k"],SAMPLING["top_p"])
    produced=0
    reason="length"
    for step in range(SAMPLING["max_new_tokens"]):
        pos=end-1+step
        sample,main=g.step(pos)
        if main==m.config.eos_token_id:
            reason="eos"
            break
        frames[pos+1]=sample[0]
        produced+=1
    return frames[end:end+produced].cpu(),reason
