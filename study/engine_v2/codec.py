"""Decode-only codec. Create no encoder weights or 32768 x 32768 masks on the GPU."""
import json
import hashlib
from unittest.mock import patch

from .cache import CKPT, require
from lab.bench import torch, load_codec, digest
from lab.codec_probe import model_bytes
from fish_speech.models.dac import inference, modded_dac as md

DECODER = "89bda8c513d82f28c47e66803879a2d6ad14341de57d13302bbbd8cd68e44787"
GIB=2**30
FULL=4912776712
LEAN=779891720
SAVED={"masks":3*GIB,"encoder_only":911659520}
CANDIDATES={"encoder.block.4.block.5":512,"quantizer.pre_module":128,"quantizer.post_module":128}
SKIP=("encoder.","quantizer.downsample.","quantizer.pre_module.")
EXTRA={a+"."+f for a in CANDIDATES for f in ("causal_mask","freqs_cis")}
assert FULL-LEAN==sum(SAVED.values()) and __debug__


def check_masks(m,device):
    found={k:t for k,t in m.named_modules() if hasattr(t,"causal_mask")}
    assert set(found)==set(CANDIDATES) and not m.training
    for name,l in found.items():
        p=l.causal_mask
        assert type(l) is md.WindowLimitedTransformer and l.causal and not l.use_kv_cache
        assert l.window_size==CANDIDATES[name] and p.device.type==device and p.dtype==torch.bool
        assert p.shape==(32768,32768) and {"causal_mask","freqs_cis"}<=l._non_persistent_buffers_set
    return found

def meta_codec(note):
    """Build on meta, discard encoding before assignment, recreate only the nonpersistent RoPE used on decode."""
    original=inference.instantiate
    assert inference.load_model is load_codec
    def construct(cfg):
        with torch.device("meta"):
            m=original(cfg).eval()
        assert model_bytes(m)==FULL and all(t.is_meta for t in (*m.parameters(),*m.buffers()))
        modules=check_masks(m,"meta")
        needed=set(m.state_dict())
        assert len(needed)==535 and not needed.intersection(EXTRA)
        for t in modules.values(): t.causal_mask=None
        assert model_bytes(m)==FULL-SAVED["masks"]
        m.encoder=None
        m.quantizer.downsample=None
        m.quantizer.pre_module=None
        assert model_bytes(m)==LEAN
        post=m.quantizer.post_module
        freq=post.freqs_cis
        assert freq.is_meta and freq.shape==(327680,32,2) and freq.dtype==torch.bfloat16
        post.freqs_cis=md.precompute_freqs_cis(freq.shape[0],post.config.head_dim,post.config.rope_base)
        assert not post.freqs_cis.is_meta and post.freqs_cis.shape==freq.shape and post.freqs_cis.dtype==freq.dtype
        specs={k:(v.shape,v.dtype) for k,v in m.state_dict().items()}
        assert set(specs)=={k for k in needed if not k.startswith(SKIP)}
        note.update(skeleton_bytes=FULL,materialized_mask_bytes=0,kept_keys=len(specs),skipped_keys=len(needed)-len(specs),
                    rope_bytes=post.freqs_cis.nbytes,rope_hash=digest(post.freqs_cis.view(torch.uint8).numpy()))
        def restrict(module,state,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
            if prefix or set(state)!=needed|EXTRA: raise RuntimeError("Checkpoint key drift")
            for k in list(state):
                if k not in specs: del state[k]
                else:
                    value=state[k]
                    if (value.shape,value.dtype)!=specs[k] or value.device.type!="cpu":
                        raise RuntimeError("Invalid source "+k)
            note["assigned_bytes"]=sum(a.nbytes for a in state.values())
            assert note["assigned_bytes"]+note["rope_bytes"]==LEAN
        def confirm(module,result):
            if result.missing_keys or result.unexpected_keys: raise RuntimeError("Incomplete decode-only state")
            note["complete"]=True
        m.register_load_state_dict_pre_hook(restrict)
        m.register_load_state_dict_post_hook(confirm)
        return m
    with patch.object(inference,"instantiate",construct):
        model=load_codec("modded_dac_vq",str(CKPT/"codec.pth"),device="cpu")
    assert note["complete"] and all(z.device.type=="cpu" for z in (*model.parameters(),*model.buffers()))
    return model

def retained_hash(model):
    h=hashlib.sha256()
    size=0
    for k,t in sorted(list(model.named_parameters())+list(model.named_buffers())):
        if k.startswith(SKIP) or k.endswith("causal_mask"): continue
        h.update(json.dumps([k,str(t.dtype),list(t.shape)],separators=(",",":")).encode())
        h.update(t.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
        size+=t.nbytes
    assert size==LEAN
    return h.hexdigest()


def decoder():
    torch.manual_seed(1214)
    note = {}
    model = meta_codec(note)
    require(model.sample_rate == 44100 and not model.training and model_bytes(model) == LEAN, "Codec layout")
    note["decoder_sha256"] = retained_hash(model)
    require(note["decoder_sha256"] == DECODER, "Decoder mismatch")
    model.cuda()
    torch.cuda.synchronize()
    require(all(t.is_cuda for t in (*model.parameters(), *model.buffers())), "Incomplete CUDA transfer")
    note["resident_bytes"] = model_bytes(model)
    assert note["resident_bytes"] == LEAN
    return model, note
