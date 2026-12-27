"""Mount compact Drama 3 once, materializing only the selected precision."""
from types import SimpleNamespace
from time import perf_counter

from .cache import CKPT, SHARDS, RANK, inventory, read, require
from .layout import FKEYS, SIZES, OFFSETS, STRIDE
from . import quant
from .linear import PackedLinear

import torch
from safetensors import safe_open
from lab import compact as comp
from lab.plan import BANK, EXPERT, SLOTS, DENSE, SAVING, bank_locations, placement
from fish_speech.models.text2semantic.fish_omni import backbone, tower

DEVICE = "cuda:0"
COMPACT = DENSE - SAVING["compact"]
assert tuple(comp.FIELDS) == FKEYS


def module_key(key):
    for prefix, name in tower.TOWER_CHECKPOINT_PREFIXES.items():
        if key.startswith(prefix):
            return "tower", name + key[len(prefix):]
    return "bb", backbone.backbone_name(key)


def load_dense(bb, tow, cfg, ids, weights):
    roots = {"bb": bb, "tower": tow}
    meta = {n: v for n, v in inventory().items() if ".mlp.experts." not in n}
    locations = {n: module_key(n) for n in meta}
    expected = {(side, k) for side, m in roots.items()
                for k, _ in [*m.named_parameters(), *m.named_buffers()] if ".mlp.experts." not in k}
    assert len(expected) == 805 and set(locations.values()) == expected

    selected = weights.rows if weights is not None else {}
    compressed = saving = 0
    for name in selected:
        _, _, original, shape, dtype = meta[name]
        side, field = locations[name]
        path, attr = field.rsplit(".", 1)
        owner, child = path.rsplit(".", 1)
        parent = roots[side].get_submodule(owner)
        before = getattr(parent, child)
        assert isinstance(before, torch.nn.Linear) and attr == "weight" and before.bias is None
        assert before.weight.is_meta and tuple(before.weight.shape) == shape and dtype == "BF16"
        after = PackedLinear(*shape, 8, DEVICE)
        setattr(parent, child, after)
        compressed += after.nbytes()
        saving += original - after.nbytes()
    if weights is not None:
        assert (len(selected), compressed, saving) == (quant.MATRICES, quant.PAYLOAD, quant.SAVING)
    for mod in roots.values():
        for path, leaf in mod.named_modules():
            if path.endswith(".mlp.experts") or isinstance(leaf, PackedLinear):
                continue
            if list(leaf.parameters(recurse=False)) or list(leaf.buffers(recurse=False)):
                leaf.to_empty(device="cpu" if leaf is bb.model.embed_tokens else DEVICE, recurse=False)
    params = {(side, k): t for side, mod in roots.items() for k, t in mod.named_parameters()}
    assert len(params) == len(meta) - len(selected)
    seen = set()
    raw = 0
    for shard in SHARDS:
        with safe_open(str(CKPT / shard), framework="pt", device="cpu", backend="pread") as reader:
            for name in reader.keys():
                if ".mlp.experts." in name:
                    continue
                side, col = locations[name]
                assert name not in seen
                seen.add(name)
                if name in selected:
                    roots[side].get_submodule(col.rsplit(".", 1)[0]).install(*weights.get(name))
                    continue
                t = reader.get_tensor(name)
                assert t.dtype == torch.bfloat16 and t.nbytes == meta[name][2] and t.shape == meta[name][3]
                raw += t.nbytes
                if name == comp.CHECKPOINT_LM_HEAD_KEY:
                    t = torch.index_select(t, 0, ids)
                if name != "model.language_model.embed_tokens.weight":
                    require(torch.isfinite(t).all(), name)
                dest = params.pop((side, col))
                assert dest.dtype == t.dtype and dest.shape == t.shape
                dest.copy_(t)
                del t, dest
    assert not params and seen == set(meta) and raw + compressed + saving == DENSE
    bb.output_ids = ids.to(DEVICE)
    bb.semantic_start = cfg.semantic_start_token_id
    bb.semantic_table = bb.model.embed_tokens.weight[bb.semantic_start:cfg.semantic_end_token_id+1].to(DEVICE)
    physical = sum(t.nbytes for mod in roots.values()
                   for t in [*mod.parameters(), *mod.buffers()] if t.is_cuda)
    assert physical + bb.semantic_table.nbytes == COMPACT - saving
    assert bb.model.embed_tokens.weight.device.type == "cpu"
    return dict(matrices=len(selected), compressed=compressed, saving=saving,
                dense=COMPACT - saving, original_reads=raw)


def expert_weights():
    for shard in SHARDS:
        with safe_open(str(CKPT / shard), framework="pt", device="cpu", backend="pread") as reader:
            for name in reader.keys():
                if ".mlp.experts." in name:
                    yield name, reader.get_tensor(name)


def _unavailable(*args, **kwargs):
    raise RuntimeError("The live cold-file router is required for every layer")


def _file_bank(bank, hot, pool):
    bank.__class__ = comp.MixedExperts if hot else comp.OffloadedFP8Experts
    bank.staging_pool = pool
    bank.forward = _unavailable
    if hot:
        bank.hot_ids = tuple(hot)
        bank.rows = (bank_locations(hot) if len(hot) < BANK else [(True, i) for i in range(BANK)])
        bank.slot = torch.tensor([j if gpu else -1 for gpu, j in bank.rows], dtype=torch.long, device="cpu")
        bank.cold_index = torch.tensor([j if not gpu else -1 for gpu, j in bank.rows],
                                       dtype=torch.long, device="cpu")
        bank.hot = {}
    for k, size in zip(FKEYS, SIZES, strict=True):
        t = getattr(bank, k)
        assert t.is_meta and len(t) == BANK and t[0].nbytes == size
        if hot:
            bank.hot[k] = torch.empty((len(hot), *t.shape[1:]), dtype=t.dtype, device=DEVICE)
            setattr(bank, k, torch.empty((BANK - len(hot), *t.shape[1:]), dtype=t.dtype, device="meta"))


def install_experts(bb, hot, pool, path):
    banks = [l.mlp.experts for l in bb.model.layers]
    for e, ids in zip(banks, hot, strict=True):
        if path is not None:
            _file_bank(e, ids, pool)
        elif len(ids) == BANK:
            e.to_empty(device=DEVICE, recurse=False)
        elif ids:
            e.__class__ = comp.MixedExperts
            e.staging_pool = pool
            e.allocate_split(ids, DEVICE)
        else:
            e.__class__ = comp.OffloadedFP8Experts
            e.staging_pool = pool
            e.to_empty(device="cpu", recurse=False)
    if path is None:
        fields = [(k, v) for k, v in comp.LoadTargets(bb).named_buffers() if ".mlp.experts." in k]
        assert len(fields) == len(banks) * len(FKEYS)
        view = SimpleNamespace(get_submodule=bb.get_submodule, named_parameters=lambda: (),
                               named_buffers=lambda: fields)
        comp.load_backbone_weights(view, expert_weights())
    else:
        # The file stores the rank prefix as well. Upload it once, never register it.
        buf = bytearray(STRIDE)
        raw = torch.frombuffer(buf, dtype=torch.uint8)
        with path.open("rb", buffering=0) as src:
            for gid in RANK[:sum(map(len, hot))]:
                layer, expert = divmod(gid, BANK)
                bank = banks[layer]
                slot = int(bank.slot[expert])
                require(slot >= 0 and src.readinto(buf) == STRIDE, "GPU row load")
                for key, offset, length in zip(FKEYS, OFFSETS, SIZES, strict=True):
                    bank.hot[key][slot].view(torch.uint8).reshape(-1).copy_(raw[offset:offset+length])
    host = sum(t.nbytes for e in banks for t in (getattr(e, k) for k in FKEYS)
               if t.device.type == "cpu")
    device = sum(t.nbytes for e in banks for t in getattr(e, "hot", {}).values())
    device += sum(t.nbytes for e in banks for t in (getattr(e, k) for k in FKEYS) if t.is_cuda)
    assert device == sum(map(len, hot)) * EXPERT
    assert host == (SLOTS * EXPERT - device if path is None else 0)
    return host


@torch.inference_mode()
def mount(plan, cache, path):
    assert plan.full == (path is None)
    cfg = comp.FishOmniConfig.from_dict(read(CKPT / "config.json"))
    require(cfg.fp8_experts and comp.fp8_gemm_supported([DEVICE]), "FP8 execution unavailable")
    ids = comp.candidate_ids(cfg)
    assert ids[0] == cfg.eos_token_id and ids[1] == cfg.semantic_start_token_id
    with torch.device("meta"):
        bb = comp.SpeechBackbone(cfg.text, fp8_experts=True, dtype=torch.bfloat16)
        tow = comp.FishOmniAudioDecoder(cfg, dtype=torch.bfloat16)
        bb.lm_head = torch.nn.Linear(cfg.text.hidden_size, len(ids), bias=False, dtype=torch.bfloat16)
    assert len(bb.model.layers) == 40 and len(tow.shared_layers) == 4 and len(tow.residual_layers) == 9
    pool = comp.ExpertStagingPool(DEVICE)
    start = perf_counter()
    note = load_dense(bb, tow, cfg, ids, quant.Weights(cache) if plan.quantized else None)
    torch.cuda.synchronize()
    note["dense_s"] = perf_counter() - start
    start = perf_counter()
    hot = placement(plan.gpu_slots, RANK)
    note["private_bank_bytes"] = install_experts(bb, hot, pool, path)
    note["expert_s"] = perf_counter() - start
    model = comp.FishOmniModel(cfg, bb, tow, comp.Tokenizer.from_file(str(CKPT / "tokenizer.json"))).eval()
    model.offload_pool = pool
    device = plan.gpu_slots * EXPERT
    model.slot_plan = dict(slots=plan.gpu_slots, dense=note["dense"], split_storage=True,
                           by_layer=list(map(len, hot)), actual_cpu_expert_bytes=note["private_bank_bytes"],
                           logical_cpu_payload=SLOTS * EXPERT - device, actual_gpu_expert_bytes=device,
                           expert_bytes=device, pool=BANK * EXPERT if plan.gpu_slots < SLOTS else 0,
                           variant="compact")
    assert all(not t.is_meta for t in model.parameters())
    assert all(not t.is_meta or (not plan.full and ".mlp.experts." in k) for k, t in model.named_buffers())
    assert sum(isinstance(m, PackedLinear) and m.filled for m in model.modules()) == note["matrices"]
    return model, note
