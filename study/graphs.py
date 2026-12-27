"""Two single-stream CUDA graphs. Use only with a GPU-addressable routing adapter.

Tower uses the stock two-draw sampler. All ten finite checks are batched
with the EOS decision. Backbone advances on the previous frame, never EOS.
"""
from .common import SAMPLING, generate, torch
from lab.route_layout import single_row
from fish_speech.models.text2semantic.fish_omni import fp8_moe, layers as layer_ops, tower as tower_ops
from contextlib import contextmanager, ExitStack
from unittest.mock import patch


def add_attention_option(parser):
    parser.add_argument(
        "--attention", choices=("prefix", "static"), default="prefix",
        help="Use device prefix lengths (default) or reproduce padded SDPA for diagnostics. "
             "Static may diverge from the original eager reference.",
    )


def prefix_operator():
    """Fail closed on an incompatible private operator. Never switch modes silently."""
    try:
        op = torch.ops.aten._efficient_attention_forward.default
        schema = op._schema
    except AttributeError as exc:
        raise RuntimeError("ATen efficient attention unavailable for prefix mode") from exc
    names = (
        "query", "key", "value", "bias", "cu_seqlens_q", "cu_seqlens_k",
        "max_seqlen_q", "max_seqlen_k", "dropout_p", "custom_mask_type",
        "compute_log_sumexp", "scale",
    )
    if (tuple(arg.name for arg in schema.arguments[:len(names)]) != names
            or not schema.returns or schema.returns[0].name != "output"):
        raise RuntimeError(f"Unverified ATen attention schema in torch {torch.__version__}: {schema}")
    return op


@contextmanager
def direct_layout(device):
    with patch.object(fp8_moe,"moe_align",single_row(fp8_moe.moe_align,device)):
        yield


class Decode:
    def __init__(self,m,limit,router,*,observe=False,attention="prefix"):
        if not (2 <= limit <= m.config.text.max_position_embeddings):
            raise ValueError("Invalid cache capacity")
        if m.backbone.semantic_table is None or m.backbone.output_ids is None:
            raise ValueError("Compact TTS variant only")
        if router.model is not m or not router.tables:
            raise ValueError("Need a live, mapped router for this model")
        if attention not in ("prefix", "static"):
            raise ValueError(f"Unknown decode attention mode {attention!r}")
        self.prefix_op = prefix_operator() if attention == "prefix" else None
        self.m=m
        self.router=router
        self.limit=limit
        self.trace=observe
        self.device=m.audio_decoder.device
        # Captured kernels retain raw pointers to pairs and padded. Keep the
        # closure (and therefore both tensors) alive through the last replay.
        self.aligner=single_row(fp8_moe.moe_align,self.device)
        self.body_graph=None
        self.head_graph=None
        self.on_tick=None
        self.on_head = None
        self.invalid = False
        self.next_position = None
        self.position=torch.zeros(1,device=self.device,dtype=torch.long)
        # Both captured graphs use these device addresses. One folded query
        # has eight rows per KV head in this Drama 3 checkpoint.
        self.q_offsets = torch.tensor([0, 8], device=self.device, dtype=torch.int32)
        self.k_offsets = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
        self.hidden=torch.zeros((1,m.config.text.hidden_size),device=self.device,dtype=m.backbone.dtype)
        self.sampled=torch.zeros((1,1+m.config.audio_decoder.num_codebooks),device=self.device,dtype=torch.long)
        self.frame=torch.zeros_like(self.sampled)
        self.history=torch.full((generate.RAS_WINDOW_FRAMES,),-1,device=self.device,dtype=torch.long)
        self.status=torch.zeros(2,dtype=torch.long,device=self.device)
        if observe:
            layers=len(m.backbone.model.layers)
            self.obs_ids=torch.empty((limit,layers,8),dtype=torch.int32,device=self.device)
            self.obs_w=torch.empty((limit,layers,8),dtype=torch.bfloat16,device=self.device)
            self.obs_h=torch.empty((limit,self.hidden.shape[-1]),dtype=self.hidden.dtype,device=self.device)

    def tower(self):
        if self.trace:
            self.obs_h.index_copy_(0,self.position,self.hidden)
        logits=self.m.backbone.compute_logits(self.hidden)
        self.checks=[]
        sample=self.m.audio_decoder.decode_step(
            logits,self.hidden,self.position,self.frame,self.history,
            temperature=SAMPLING["temperature"],top_k=SAMPLING["top_k"],top_p=SAMPLING["top_p"])
        if len(self.checks)!=self.m.config.audio_decoder.num_codebooks:
            raise RuntimeError("The sampling contract changed")
        self.sampled.copy_(sample)
        self.status[0].copy_(sample[0,0])
        self.status[1].copy_(torch.stack(self.checks).all())

    def backbone(self):
        m=self.m
        self.position.add_(1)
        torch.add(self.position, 1, out=self.k_offsets[1:])
        self.frame.copy_(self.sampled)
        self.history.copy_(torch.cat((self.history[1:],self.sampled[0,:1])))
        index=self.sampled[:,0]-m.backbone.semantic_start
        text=torch.nn.functional.embedding(index,m.backbone.semantic_table)
        emb=m.audio_decoder.embed_backbone(self.sampled,text)
        h=m.backbone(inputs_embeds=emb[None],input_pos=self.position,static_kv_len=self.limit)
        self.hidden.copy_(h[0])

    def _prefix_attention(self, query, key, value, mask, *, is_causal=False, scale=None):
        """Single-row decode only. Both upstream masks are arange(S) <= position.

        Including masked tiles in SDPA can change BF16 rounding. Pass the
        true prefix length on device while retaining fixed graph addresses.
        This uses the private ATen ABI tested with PyTorch 2.8.0+cu129.
        """
        if (query.shape != (1, 16, 1, 256) or key.shape != (1, 2, self.limit, 256)
                or value.shape != key.shape or not query.is_cuda or is_causal
                or any(x.dtype != torch.bfloat16 or x.device != self.k_offsets.device
                       for x in (query, key, value))
                or mask is None or mask.dtype != torch.bool or mask.shape != (1, self.limit)):
            raise ValueError("Expected Drama 3 single-row cached prefix attention")
        # Match the reference GQA folding, then change BHSD to BSHD for ATen.
        folded = query.reshape(1, 2, 8, 256).transpose(1, 2)
        result = self.prefix_op(
            folded, key.transpose(1, 2), value.transpose(1, 2),
            bias=None, cu_seqlens_q=self.q_offsets, cu_seqlens_k=self.k_offsets,
            max_seqlen_q=8, max_seqlen_k=self.limit, dropout_p=0.0,
            custom_mask_type=0, compute_log_sumexp=False, scale=scale,
        )[0]
        return result.transpose(1, 2).reshape(query.shape)

    def _hook(self,i):
        def observe(module,inputs):
            _,ids,weights=inputs
            self.obs_ids[:,i].index_copy_(0,self.position,ids.int())
            self.obs_w[:,i].index_copy_(0,self.position,weights)
        return observe

    @contextmanager
    def _capture_mode(self):
        original=tower_ops.sample_top_k_top_p
        def batched(logits,*args,check_finite=True,**kw):
            if check_finite:
                self.checks.append(torch.isfinite(logits).all())
            return original(logits,*args,check_finite=False,**kw)
        t=self.m.audio_decoder
        with ExitStack() as stack:
            stack.enter_context(self.router.routing())
            stack.enter_context(patch.object(fp8_moe,"moe_align",self.aligner))
            stack.enter_context(patch.object(tower_ops,"sample_top_k_top_p",batched))
            if self.prefix_op is not None:
                stack.enter_context(patch.object(layer_ops, "grouped_attention", self._prefix_attention))
                stack.enter_context(patch.object(tower_ops, "grouped_attention", self._prefix_attention))
            for layer in (*t.shared_layers,*t.residual_layers):
                stack.enter_context(patch.object(layer.transformer_layer.attention,"static_kv_len",self.limit))
            if self.trace:
                for i,layer in enumerate(self.m.backbone.model.layers):
                    h=layer.mlp.experts.register_forward_pre_hook(self._hook(i))
                    stack.callback(h.remove)
            yield

    def _warmup_input(self):
        self.sampled.zero_()
        self.sampled[0, 0].fill_(self.m.backbone.semantic_start)
        self.position.zero_()
        self.k_offsets[1].fill_(1)

    def capture(self):
        if self.invalid or self.body_graph is not None or not self.router.pins.hold:
            raise RuntimeError("Capture requires a fresh decoder and live expert mapping")
        generate.ensure_drama3_caches(self.m,self.limit)
        self.cache_marker=self.m.backbone.model.layers[0].linear_attn.conv_state
        stream=torch.cuda.Stream(device=self.device)
        with self._capture_mode(),torch.random.fork_rng(devices=[0]):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._warmup_input()
                    self.backbone()
                    self.tower()
                self._warmup_input()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.body_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.body_graph,stream=stream):
                self.backbone()
            self.head_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.head_graph,stream=stream):
                self.tower()
            self.checks=[]
        return self

    def start(self,hidden,position,prompt_frames,temperature,top_k,top_p):
        if self.invalid or self.head_graph is None:
            raise RuntimeError("Decoder is invalid or closed")
        if (temperature,top_k,top_p)!=tuple(SAMPLING[k] for k in ("temperature","top_k","top_p")):
            raise ValueError("Sampling settings must match capture")
        if position != len(prompt_frames) - 1 or not 0 <= position < self.limit - 1:
            raise ValueError("Invalid first decode position")
        self.first_position = self.next_position = position
        if self.trace:
            # A missing write must not inherit data from a previous request.
            self.obs_ids.fill_(-1)
            self.obs_w.fill_(float("nan"))
            self.obs_h.fill_(float("nan"))
        self.hidden.copy_(hidden)
        self.position.fill_(position)
        self.k_offsets[1].fill_(position + 1)
        self.frame.copy_(prompt_frames[-1:])
        self.history.fill_(-1)
        window=prompt_frames[-len(self.history):,0]
        self.history[-len(window):].copy_(window)

    def step(self,position):
        """Return a borrowed frame. Copy it before another replay if retaining it."""
        if self.invalid or self.next_position != position or position >= self.limit - 1:
            raise RuntimeError("Unexpected decode position or invalid graph state")
        if self.on_tick:
            self.on_tick()
        if position != self.first_position:
            self.body_graph.replay()
        if self.on_head:
            self.on_head()
        self.head_graph.replay()
        main,ok=self.status.tolist()
        if not ok:
            self._invalidate()
            raise FloatingPointError("Non-finite speech candidate or residual score")
        self.next_position = None if main == self.m.config.eos_token_id else position + 1
        return self.sampled,main

    def _invalidate(self):
        # A masked KV tail may still contain NaNs. Make the upstream allocator
        # replace all KV and recurrent buffers before the next request.
        self.invalid = True
        self.next_position = None
        self.m.cache_capacity = 0

    @contextmanager
    def listen(self,f):
        if self.on_tick:
            raise RuntimeError("Listener already active")
        self.on_tick=f
        try:
            yield
        finally:
            self.on_tick=None

    @contextmanager
    def listen_head(self, callback):
        """Match the eager LM-head pre-hook, after the preceding backbone step."""
        if self.on_head is not None:
            raise RuntimeError("Head listener already active")
        self.on_head = callback
        try:
            yield
        finally:
            self.on_head = None

    @contextmanager
    def use(self):
        def get(model,capacity):
            if (self.invalid or model is not self.m or capacity>self.limit
                or model.cache_capacity < self.limit
                or self.body_graph is None or self.head_graph is None
                or self.cache_marker is not model.backbone.model.layers[0].linear_attn.conv_state
                or not self.router.pins.hold):
                raise ValueError("Cache, mapping or shape changed; recapture required")
            return self
        with patch.object(generate.Drama3DecodeGraphs,"for_model",staticmethod(get)):
            try:
                yield
            except FloatingPointError:
                self._invalidate()
                raise

    def close(self):
        torch.cuda.synchronize()
        self.next_position = None
        self.head_graph=self.body_graph=None
