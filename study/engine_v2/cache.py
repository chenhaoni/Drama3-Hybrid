"""Immutable rank-ordered bank and checkpoint inventory for the pinned revision.

No dependency on experiment folders. The full digest is checked when publishing
and on every untrusted open. Prepared runs may opt into stamp-only reopens to
avoid touching every cold page before benchmarking. Windows rename fails closed
if a concurrent publisher won the race.
"""
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile

from lab.env import BASE, CKPT, REF, ROOT, verify
from lab.plan import BANK, EXPERT, GIB, MIB, SLOTS, placement
from .layout import PACK_SIZE, PIECES, SHAPES, STRIDE, WIDTHS

REV = "dd64a85cd82e9521f7202610ede97b367fc83946"
RANK_HASH = "67944b86ebbf01f141958a2b3d54e2ec3757542622c8e933c7a95897c5d98609"
COLD_HASH = "37594320abcad418b344787ca91de4d7df70e490cfa376d2ebf787112ab947d7"
SHARDS = tuple(f"model-{i:05d}-of-00008.safetensors" for i in range(1, 9))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def stamp(path):
    z = path.stat()
    return [z.st_size, z.st_mtime_ns, z.st_ino]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _identity():
    if not __debug__:
        raise RuntimeError("Run without -O to keep the numerical guards enabled")
    verify()
    require(BASE["revision"] == REV, "Checkpoint revision")
    ranking = ROOT / "results" / "pilot-hot.json"
    require(sha(ranking) == "105030c32a06cf7021c2451bc2b6050fcee72281de7de5805651298cfc3f0f3c",
            "Unexpected ranking")
    profile = read(ranking)
    rank = tuple(profile["ranking"])
    placement(0, rank)
    require(profile["revision"] == REV and
            hashlib.sha256(json.dumps(rank).encode()).hexdigest() == RANK_HASH, "Profile")
    source = REF / "SHA256SUMS"
    require(sha(source) == "99708499be6e365150b8356129b862b3f2f0299d78e242d0b32c87d36ca61226",
            "Unexpected weight manifest")
    expect = {s.split("  ", 1)[1]: s.split("  ", 1)[0] for s in source.read_text("utf8").splitlines()}
    return rank, expect


RANK, EXPECT = _identity()
ORDINAL = {gid: rank for rank, gid in enumerate(RANK)}


def key(num, j):
    layer, e = divmod(num, BANK)
    p, k = PIECES[j]
    return f"model.language_model.layers.{layer}.mlp.experts.{e}.{p}.{k}"


@lru_cache(maxsize=1)
def inventory():
    index = CKPT / "model.safetensors.index.json"
    require(sha(index) == EXPECT[index.name], "Index")
    idx = read(index)["weight_map"]
    places = {}
    for file in SHARDS:
        path = CKPT / file
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            require(0 < length < 8 * MIB, file)
            header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        pos = 0
        for name, val in sorted(header.items(), key=lambda z: z[1]["data_offsets"][0]):
            a, z = val["data_offsets"]
            shape, dt = tuple(val["shape"]), val["dtype"]
            require(idx[name] == file and name not in places and pos == a < z, name)
            require(math.prod(shape) * {"BF16": 2, "F8_E4M3": 1, "F32": 4}[dt] == z - a, name)
            pos = z
            places[name] = file, 8 + length + a, z - a, shape, dt
        require(pos + 8 + length == path.stat().st_size, file)
    require(len(places) == len(idx) == SLOTS * 6 + 805, "Unexpected weight count")
    for num in range(SLOTS):
        for j in range(6):
            name = key(num, j)
            _, _, n, shape, dt = places[name]
            require(n == WIDTHS[j] and shape == SHAPES[j] and
                    dt == ("F32" if n == 256 else "F8_E4M3"), name)
    return places


def sources(strict):
    before = {n: stamp(CKPT / n) for n in SHARDS}
    if strict:
        for n in SHARDS:
            require(sha(CKPT / n) == EXPECT[n], n)
        require(before == sources(False), "Shards changed during verification")
    return before


def directory(parent, name, size):
    parent = Path(parent).resolve()
    require(parent.is_relative_to((ROOT / "runs").resolve()), "Use a run-local cache")
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / name
    require(path.resolve() == path, "Indirect cache path")
    if not path.exists():
        require(shutil.disk_usage(parent).free >= size + 8 * GIB, "Insufficient disk space")
    return path


def publish(folder, dest, meta):
    require(meta["sources"] == sources(False), "Source changed while packing")
    with (folder / "manifest.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, sort_keys=True, indent=2)
    for file in folder.iterdir():
        file.chmod(stat.S_IREAD)
    folder.rename(dest)


def _pack(folder, source):
    loc = inventory()
    mv = memoryview(bytearray(STRIDE))
    total = hashlib.sha256()
    path = folder / "experts.fp8"
    with ExitStack() as stack:
        inputs = {n: stack.enter_context((CKPT / n).open("rb", buffering=0)) for n in SHARDS}
        out = stack.enter_context(path.open("xb", buffering=0))
        for i, num in enumerate(RANK):
            off = 0
            for j in range(6):
                file, pos, n, _, _ = loc[key(num, j)]
                fp = inputs[file]
                fp.seek(pos)
                require(fp.readinto(mv[off:off+n]) == n, "Short read")
                off += n
            require(off == EXPERT and out.tell() == i * STRIDE, "Row alignment")
            total.update(mv)
            require(out.write(mv) == STRIDE, "Short write")
        out.flush()
        os.fsync(out.fileno())
    require(total.hexdigest() == COLD_HASH == sha(path), "Packed expert bytes")
    return dict(revision=REV, profile=RANK_HASH, sha256=COLD_HASH,
                stride=STRIDE, rows=SLOTS, sources=source, stamp=stamp(path))


def ensure_cold(parent, *, strict=True):
    dest = directory(parent, "fp8", PACK_SIZE)
    created = not dest.exists()
    if created:
        source = sources(True)
        stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".fp8-"))
        publish(stage, dest, _pack(stage, source))
    path = dest / "experts.fp8"
    require(path.resolve() == path and path.stat().st_size == PACK_SIZE and
            path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY, "Bank must be read only")
    expected = dict(revision=REV, profile=RANK_HASH, sha256=COLD_HASH, stride=STRIDE,
                    rows=SLOTS, sources=sources(False), stamp=stamp(path))
    require(read(dest / "manifest.json") == expected, "Invalid cold manifest")
    if strict and not created:
        require(sha(path) == COLD_HASH and stamp(path) == expected["stamp"], "Cold digest")
    return path
