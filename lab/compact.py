"""Fixed-slot, single-request experiments. Adapters only, no upstream edits."""

from .env import CKPT
from .plan import BANK, EXPERT, SLOTS, plan, placement, bank_locations
import json
import torch
from torch import nn
from tokenizers import Tokenizer
from fp8_offload import (
    ExpertStagingPool,
    OffloadedFP8Experts,
    FIELDS,
    FishOmniBackbone,
    FishOmniAudioDecoder,
    FishOmniModel,
    FishOmniConfig,
    CHECKPOINT_LM_HEAD_KEY,
    CHECKPOINT_BACKBONE_PREFIX,
    AUDIO_DECODER_PREFIXES,
    fp8_gemm_supported,
    fp8_moe_forward,
    load_audio_decoder_weights,
    load_backbone_weights,
    iter_checkpoint_tensors,
    module_bytes,
)


def candidate_ids(config):
    ids = sorted(
        [
            config.eos_token_id,
            *range(config.semantic_start_token_id, config.semantic_end_token_id + 1),
        ]
    )
    if len(set(ids)) != 4097 or not 0 <= ids[0] <= ids[-1] < config.text.vocab_size:
        raise ValueError("This adapter expects exactly 4096 semantic IDs and one EOS")
    return torch.tensor(ids, dtype=torch.long, device="cpu")


def storage_view(x):
    return x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x


class SpeechBackbone(FishOmniBackbone):
    """Eager TTS only. The tower still performs both draws in the original ID space."""

    def compute_logits(self, hidden):
        logits = super().compute_logits(hidden)
        if self.output_ids is None:
            return logits
        # A small ephemeral scatter preserves the pinned sampler's exact indexing.
        # Non-candidates must never be sampled or treated as general-purpose logits.
        target = logits.new_full((len(logits), self.config.vocab_size), -torch.inf)
        return target.index_copy_(1, self.output_ids, logits)

    def prepare_prompt(self, prompt):
        if self.semantic_table is not None:
            self.prompt_features = self.model.embed_tokens(prompt[:, 0]).to(
                self.semantic_table.device
            )
            self.offset = 0

    def embed(self, input_ids):
        if self.semantic_table is None:
            return super().embed(input_ids)
        if self.offset < len(self.prompt_features):
            end = self.offset + len(input_ids)
            if end > len(self.prompt_features):
                raise ValueError("prompt alignment")
            segment = self.prompt_features[self.offset : end]
            self.offset = end
            return segment
        # EOS exits the eager loop before embed(). Non-semantic IDs are invalid here.
        return nn.functional.embedding(input_ids - self.semantic_start, self.semantic_table)


class SplitTable:
    """Expose the original expert indices to the pinned loader, without a second bank.

    The loader calls table[i] or table[i, gate_or_up_slice] and validates every
    destination's shape, dtype and uniqueness. Only used while copying weights.
    """

    def __init__(self, host, gpu, rows):
        self.banks = (host, gpu)
        self.rows = rows
        self.shape = (len(rows), *host.shape[1:])

    def __getitem__(self, key):
        expert, *parts = key if isinstance(key, tuple) else (key,)
        if type(expert) is not int or not 0 <= expert < len(self.rows):
            raise IndexError(expert)
        device, row = self.rows[expert]
        return self.banks[device][(row, *parts)]


class LoadTargets:
    """Narrow view of the three methods used by load_backbone_weights at 1ff3c3ed."""

    def __init__(self, model):
        self.get_submodule = model.get_submodule
        self.named_parameters = model.named_parameters
        self.buffers = dict(model.named_buffers())
        for i, block in enumerate(model.model.layers):
            bank = block.mlp.experts
            if isinstance(bank, MixedExperts):
                for key in FIELDS:
                    name = f"model.layers.{i}.mlp.experts.{key}"
                    self.buffers[name] = SplitTable(self.buffers[name], bank.hot[key], bank.rows)

    def named_buffers(self):
        return self.buffers.items()


class MixedExperts(OffloadedFP8Experts):
    """Packed subset on CUDA, with either compact or complete CPU backing.

    Hits are gathered on-device. Only misses use the host to device link.
    Like the baseline, the routed-ID read is a sync that protects the single pinned buffer.
    """

    def cache(self, hot, device):
        self.hot = {}
        self.slot = torch.full((self.num_experts,), -1, dtype=torch.long, device="cpu")
        self.slot[hot] = torch.arange(len(hot), device="cpu")
        ix = torch.tensor(hot, dtype=torch.long, device="cpu")
        for key in FIELDS:
            x = getattr(self, key)
            self.hot[key] = storage_view(x).index_select(0, ix).to(device).view(x.dtype)
        self.hot_ids = tuple(hot)

    def allocate_split(self, hot, device):
        self.hot_ids = tuple(hot)
        self.rows = bank_locations(hot, self.num_experts)
        self.slot = torch.tensor(
            [j if gpu else -1 for gpu, j in self.rows], dtype=torch.long, device="cpu"
        )
        self.cold_index = torch.tensor(
            [j if not gpu else -1 for gpu, j in self.rows], dtype=torch.long, device="cpu"
        )
        self.hot = {}
        for key in FIELDS:
            meta = getattr(self, key)
            self.hot[key] = torch.empty(
                (len(hot), *meta.shape[1:]), dtype=meta.dtype, device=device
            )
            host = torch.empty(
                (self.num_experts - len(hot), *meta.shape[1:]), dtype=meta.dtype, device="cpu"
            )
            setattr(self, key, host)

    def forward(self, x, topk_ids, topk_weights):
        pool = self.staging_pool
        unique, inv = torch.unique(topk_ids.detach().cpu(), sorted=True, return_inverse=True)
        slots = self.slot[unique]
        hitmask = slots >= 0
        hot_cpu = slots[hitmask]
        cold = unique[~hitmask]
        if hasattr(self, "cold_index"):
            # Local CPU rows are ordered by original ID. The inverse remains valid.
            cold = self.cold_index[cold]
        n, m = cold.numel(), hot_cpu.numel()
        if m == 0:
            _, staged = pool.stage(self, cold)
            return fp8_moe_forward(x, inv.to(pool.device, non_blocking=True), topk_weights, *staged)
        if n == 0:
            remap = slots[inv].to(pool.device, non_blocking=True)
            return fp8_moe_forward(x, remap, topk_weights, *(self.hot[k] for k in FIELDS))
        # Allocate with the same power-of-two rule as the baseline.
        if n + m > pool.capacity:
            pool.capacity = max(8, 1 << (n + m - 1).bit_length())
            pool.host.clear()
            pool.gpu.clear()
            for key in FIELDS:
                src = getattr(self, key)
                shape = (pool.capacity, *src.shape[1:])
                pool.host[key] = torch.empty(shape, dtype=src.dtype, device="cpu", pin_memory=True)
                pool.gpu[key] = torch.empty(shape, dtype=src.dtype, device=pool.device)
        layout = torch.empty_like(unique)
        layout[~hitmask] = torch.arange(n, device="cpu")
        layout[hitmask] = torch.arange(n, n + m, device="cpu")
        remap = layout[inv].to(pool.device, non_blocking=True)
        hot = hot_cpu.to(pool.device, non_blocking=True)
        staged = []
        for key in FIELDS:
            host, gpu = pool.host[key][:n], pool.gpu[key][: n + m]
            torch.index_select(storage_view(getattr(self, key)), 0, cold, out=storage_view(host))
            gpu[:n].copy_(host, non_blocking=True)
            torch.index_select(storage_view(self.hot[key]), 0, hot, out=storage_view(gpu[n:]))
            staged.append(gpu)
        pool.calls += 1
        pool.bytes_transferred += n * EXPERT
        pool.experts_transferred += n
        return fp8_moe_forward(x, remap, topk_weights, *staged)


@torch.inference_mode()
def load_variant(budget, variant, slots=None, ranking=None, device="cuda:0", *, split=False):
    from .audit import audit

    a = audit()
    cfg = FishOmniConfig.from_dict(json.loads((CKPT / "config.json").read_text()))
    if a["expert_bytes"] != EXPERT or not cfg.fp8_experts or not fp8_gemm_supported([device]):
        raise RuntimeError("Need the pinned original FP8 weights and SM89+ Triton")
    ids = candidate_ids(cfg)
    head = variant in ("head", "compact")
    embed = variant in ("embed", "compact")
    p = plan(budget, variant, slots)
    assigned = placement(p.slots, ranking)
    pool = ExpertStagingPool(device)
    with torch.device("meta"):
        bb = SpeechBackbone(cfg.text, fp8_experts=True, dtype=torch.bfloat16)
        tower = FishOmniAudioDecoder(cfg, dtype=torch.bfloat16)
        if head:
            bb.lm_head = nn.Linear(cfg.text.hidden_size, len(ids), bias=False, dtype=torch.bfloat16)
    layers = bb.model.layers
    if len(layers) != len(assigned):
        raise ValueError("Layer count changed")
    dense = (
        module_bytes(bb)
        + module_bytes(tower)
        - sum(module_bytes(layer.mlp.experts) for layer in layers)
    )
    if embed:
        dense -= a["embed_bytes_saved"]
    if dense != p.dense:
        raise RuntimeError("Weight plan drift")
    print("Placement", p.to_dict(), flush=True)
    bb.model.embed_tokens.to_empty(device="cpu" if embed else device)
    bb.lm_head.to_empty(device=device)
    bb.model.norm.to_empty(device=device)
    for layer, hot in zip(layers, assigned):
        # Materialize dense leaf modules directly to avoid first allocating the entire bank.
        bank = layer.mlp.experts
        for mod in layer.modules():
            if mod is bank and split and 0 < len(hot) < BANK:
                # The four meta buffers will be replaced by exactly 256 physical rows.
                continue
            mod.to_empty(device="cpu" if mod is bank and len(hot) < BANK else device, recurse=False)
        if len(hot) < BANK:
            bank.__class__ = MixedExperts if hot else OffloadedFP8Experts
            bank.staging_pool = pool
            if split and hot:
                bank.allocate_split(hot, device)
    tower.to_empty(device=device)

    def backbone_weights():
        for key, w in iter_checkpoint_tensors(CKPT, skip_prefixes=AUDIO_DECODER_PREFIXES):
            if key == CHECKPOINT_LM_HEAD_KEY and head:
                w = torch.index_select(w, 0, ids)
            yield key, w

    load_backbone_weights(LoadTargets(bb) if split else bb, backbone_weights())
    load_audio_decoder_weights(
        tower,
        iter_checkpoint_tensors(
            CKPT, skip_prefixes=(CHECKPOINT_BACKBONE_PREFIX, CHECKPOINT_LM_HEAD_KEY)
        ),
    )
    bb.output_ids = ids.to(device) if head else None
    bb.semantic_start = cfg.semantic_start_token_id
    bb.semantic_table = (
        bb.model.embed_tokens.weight[bb.semantic_start : cfg.semantic_end_token_id + 1].to(device)
        if embed
        else None
    )
    for layer, hot in zip(layers, assigned):
        if not split and 0 < len(hot) < BANK:
            layer.mlp.experts.cache(hot, device)
    actual = 0
    host = 0
    for layer in layers:
        e = layer.mlp.experts
        host += sum(
            t.numel() * t.element_size()
            for t in (getattr(e, k) for k in FIELDS)
            if t.device.type == "cpu"
        )
        actual += sum(
            t.numel() * t.element_size() for t in (getattr(e, k) for k in FIELDS) if t.is_cuda
        )
        actual += sum(
            t.numel() * t.element_size() for t in getattr(e, "hot", {}).values() if t.is_cuda
        )
    if actual != p.expert_bytes:
        raise RuntimeError(f"Unexpected expert allocation {actual}")
    expected_host = (
        SLOTS - p.slots if split else sum(BANK for h in assigned if len(h) != BANK)
    ) * EXPERT
    if host != expected_host:
        raise RuntimeError(f"Unexpected host expert allocation {host}, expected {expected_host}")
    model = FishOmniModel(cfg, bb, tower, Tokenizer.from_file(str(CKPT / "tokenizer.json"))).eval()
    model.offload_pool = pool
    model.slot_plan = dict(
        p.to_dict(),
        actual_gpu_expert_bytes=actual,
        actual_cpu_expert_bytes=host,
        split_storage=split,
        by_layer=list(map(len, assigned)),
    )
    return model
