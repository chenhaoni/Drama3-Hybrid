"""Audit metadata against the local index, without materializing any tensors."""

from .env import BASE, CKPT, REF, verify
from collections import Counter
import argparse
import json
import math
import hashlib
import re


def audit(rehash=False):
    verify()
    cfg = json.loads((CKPT / "config.json").read_text())
    text = cfg["text_config"]
    idx = json.loads((CKPT / "model.safetensors.index.json").read_text())
    mapping = idx["weight_map"]
    sizes, by_dtype, experts, seen = Counter(), Counter(), Counter(), set()
    for shard in sorted(set(mapping.values())):
        path = CKPT / shard
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        cursor = 0
        for key, info in sorted(header.items(), key=lambda p: p[1]["data_offsets"][0]):
            assert key not in seen and mapping[key] == shard
            seen.add(key)
            start, end = info["data_offsets"]
            dtype = info["dtype"]
            n = math.prod(info["shape"]) * {"F8_E4M3": 1, "BF16": 2, "F32": 4}[dtype]
            assert start == cursor and n == end - start
            cursor = end
            match = re.search(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.", key)
            if match:
                group = "routed"
                experts[match.groups()] += n
            elif ".mlp.shared_expert." in key:
                group = "shared"
            elif key.startswith("audio_decoder"):
                group = "tower"
            elif key == "lm_head.weight":
                group = "lm_head"
            elif ".embed_tokens." in key:
                group = "embedding"
            else:
                group = "other"
            sizes[group] += n
            by_dtype[group + "/" + dtype] += n
        assert cursor + length + 8 == path.stat().st_size
    assert len(mapping) == len(seen) and sum(sizes.values()) == idx["metadata"]["total_size"]
    assert (
        len(experts) == text["num_experts"] * text["num_hidden_layers"]
        and len(set(experts.values())) == 1
    )
    expert = next(iter(experts.values()))
    ids = sorted(
        [
            cfg["eos_token_id"],
            *range(cfg["semantic_start_token_id"], cfg["semantic_end_token_id"] + 1),
        ]
    )
    assert len(set(ids)) == len(ids) == cfg["audio_decoder_config"]["vocab_size"] + 1
    row_size = 2 * text["hidden_size"]
    dense = sum(sizes.values()) - sizes["routed"]
    hashes = {}
    if rehash:
        for line in (REF / "SHA256SUMS").read_text().splitlines():
            expected, path = line.split("  ", 1)
            with (CKPT / path).open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != expected:
                raise RuntimeError(f"Hash mismatch: {path}")
            hashes[path] = actual
    return dict(
        revision=BASE["revision"],
        tensor_count=len(seen),
        tensor_bytes=sum(sizes.values()),
        layers=dict(Counter(text["layer_types"])),
        component_bytes=sizes,
        dtype_bytes=by_dtype,
        codec_disk_bytes=(CKPT / "codec.pth").stat().st_size,
        expert_bytes=expert,
        expert_count=len(experts),
        expert_bytes_per_step=expert * text["num_experts_per_tok"] * text["num_hidden_layers"],
        nonrouted_bytes=dense,
        head_bytes_saved=sizes["lm_head"] - len(ids) * row_size,
        embed_bytes_saved=sizes["embedding"] - (len(ids) - 1) * row_size,
        compact_nonrouted_bytes=dense
        - sizes["lm_head"]
        - sizes["embedding"]
        + (len(ids) * 2 - 1) * row_size,
        hashes=hashes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehash", action="store_true")
    print(json.dumps(audit(parser.parse_args().rehash), indent=2))
