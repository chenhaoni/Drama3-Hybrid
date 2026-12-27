"""Single-owner end-to-end entry for both graph modes.

One dedicated process per session. The upstream graph adapter temporarily
patches process-wide dispatch. Never share a live model across threads.
"""
from contextlib import ExitStack
import gc
from pathlib import Path
import threading
from time import perf_counter as now
from unittest.mock import patch

from .cache import ensure_cold, require, verify
from .plan import plan as make_plan
from .reference import role_tensors
from .meter import Meter
from .codec import decoder, retained_hash, DECODER, LEAN
from .loader import mount
from .prefill import BatchReader, FullRouter, evict_pool
from .storage import ColdView, Storage, copy_sample
from .router import Router, Reader
from . import prefix, segments
from lab.bench import torch, np, SAMPLING, generate, make_prompt, decode, digest
from study import validation

_ACTIVE = threading.Lock()
EMPTY = dict(capacity=0, gpu_bytes=0, host_bytes=0)


def requested():
    return torch.cuda.memory_stats().get("requested_bytes.all.current", 0)


def release(reader):
    pre = reader.pool_info()
    before = requested()
    evict_pool(reader)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    require(before - requested() == pre["gpu_bytes"] and reader.pool_info() == EMPTY, "Pool leak")
    return pre


def choose(meter, **options):
    current = meter.take()
    return make_plan(min(current["free"], current["budget"] - current["local"]),
                     current["available"], current["sys_limit"] - current["sys_commit"], **options)


class Session:
    def __init__(self, plan, cache, refs=None, *, meter=None, strict_cache=True, strict_hits=False):
        self.plan = plan
        self.cache = Path(cache)
        self._references = dict(refs or {})
        self.meter = meter
        self.strict_cache = strict_cache
        self.strict_hits = strict_hits
        self.log = dict(plan=plan.to_dict(), args=dict(limit=prefix.LIMIT, attention="prefix"),
                        samples={}, sampling=dict(SAMPLING))
        self.snapshots = {}
        self.boundaries = {}
        self.stack = ExitStack()
        self.owner = None
        self.ready = False
        self.used = False

    def _mark(self, phase):
        self.meter.phase = phase
        self.log["samples"][phase] = self.meter.take()

    def __enter__(self):
        if self.used or not _ACTIVE.acquire(blocking=False):
            raise RuntimeError("Use one fresh Session per process")
        self.used = True
        self.owner = threading.get_ident()
        self.stack.callback(_ACTIVE.release)
        try:
            self._open()
            self.ready = True
            return self
        except BaseException:
            self.stack.close()
            raise

    def _open(self):
        verify()
        plan, stack = self.plan, self.stack
        if self.meter is None:
            self.meter = stack.enter_context(Meter())
        self._mark("admission")
        self.refs = role_tensors(self._references, self.meter.identity)
        approved = choose(self.meter, target=plan.tier, gpu_slots=plan.gpu_slots,
                          warm_slots=plan.warm_slots, mode=plan.mode, cache_budget=plan.cache_budget)
        require(approved == plan, "Plan does not match policy")
        stack.enter_context(torch.inference_mode())
        stack.enter_context(patch.object(generate, "tqdm", lambda seq: seq))
        torch.set_num_threads(8)
        torch.cuda.init()
        require(torch.cuda.current_device() == 0, "One logical CUDA device 0 required")
        self.stream = torch.cuda.current_stream()
        self._mark("weights")
        path = None if plan.full else ensure_cold(self.cache, strict=self.strict_cache)
        self.model, self.log["loader"] = mount(plan, self.cache, path)
        self.log["slots"] = self.model.slot_plan
        generate.ensure_drama3_caches(self.model, prefix.LIMIT)
        torch.cuda.synchronize()
        self.addresses = prefix.signature(self.model)
        self.log["buffers"] = dict(kv=46, linear=60, tracked=len(self.addresses))
        self.ctx = prefix.identity(self.model, plan, self.refs, self.meter.identity)
        self.log["identity"] = self.ctx
        self._mark("mapping")
        torch.cuda.empty_cache()
        if plan.full:
            self.router = stack.enter_context(FullRouter(self.model))
            self.log["router"] = dict(mapped_bytes=self.router.pins.mapped_bytes,
                                      registered_bytes=sum(t.nbytes for t in self.router.pins.registered))
            capture = validation.captured(self.router, self.log, "D", observe=False)
            self.log["graph_shape"] = dict(body=1, head=1, shared_body_pool=False, layer_sync=0)
        else:
            view = stack.enter_context(ColdView(path, plan.layout))
            store = stack.enter_context(Storage(path, plan))
            self.log["alias_checks"] = [copy_sample(view, j) for j in sorted({0, plan.warm_slots-1})
                                        if 0 <= j < plan.warm_slots]
            self.router = Router(self.model, view, store)
            stack.callback(self.router.close)
            self.log["router"] = self.router.describe()
            capture = segments.captured(self.router, self.log, False)
        self._mark("capture")
        self.graph = stack.enter_context(capture)
        if plan.full:
            self.reader = BatchReader(self.router)
        else:
            self.log["cleared_after_capture"] = store.reset_after_capture()
            self.router.instrument(self.graph.body_graph)
            stack.callback(delattr, self.graph.body_graph, "replay")
            self.reader = Reader(self.router)
        self.check()
        self._mark("decoder")
        gc.collect()
        before = requested()
        self.codec, self.log["codec"] = decoder()
        gc.collect()
        torch.cuda.synchronize()
        self.log["codec"]["requested_delta"] = requested() - before
        require(self.log["codec"]["requested_delta"] == LEAN, "Unexpected codec allocation")
        torch.cuda.empty_cache()
        self._mark("ready")

    def _live(self):
        if (not self.ready or self.owner != threading.get_ident()
                or self.stream != torch.cuda.current_stream()):
            raise RuntimeError("Use the owning stream of a live session")

    def check(self):
        prefix.same_addresses(self.model, self.addresses)
        require(self.reader.pool_info() == EMPTY, "Pool was not reclaimed")
        if not self.plan.full:
            self.router.stable()

    def __exit__(self, *exc):
        try:
            if exc[0] is None:
                self.check()
                self._mark("verification")
                require(retained_hash(self.codec) == DECODER, "Codec changed during generation")
                self.log["final_pool"] = self.reader.pool_info()
                self.log["stable_buffers"] = len(self.addresses)
        finally:
            self.ready = False
            self.snapshots.clear()
            try:
                self.stack.__exit__(*exc)
            finally:
                self.codec = self.reader = self.graph = self.router = self.model = None
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    def prompt(self, case):
        self._live()
        if not isinstance(case.get("text"), str) or not case["text"].strip():
            raise ValueError("Expected nonempty text")
        value = make_prompt(self.model, case, self.refs)
        if not 0 < len(value) <= prefix.LIMIT - SAMPLING["max_new_tokens"]:
            raise ValueError("Prompt exceeds graph capacity")
        return value

    def plan_prefixes(self, cases):
        """Use actual token rows, including the paired label. No hard-coded role lengths."""
        self._live()
        if self.snapshots:
            raise RuntimeError("Plan prefixes before generating snapshots")
        self.boundaries.clear()
        for role in self.refs:
            prompts = [self.prompt(c) for c in cases if c.get("role") == role]
            if prompts:
                common = prefix.common_rows(prompts)
                self.boundaries[role] = prefix.aligned_rows(common)
                self.log.setdefault("prefixes", {})[role] = dict(common=common, n=self.boundaries[role])
        return dict(self.boundaries)

    def save_snapshot(self, role, path):
        self._live()
        return self.snapshots[role].persist(path)

    def load_snapshot(self, case, path, record):
        self._live()
        role = case["role"]
        key = prefix.key_for(self.ctx, role, self.prompt(case), self.boundaries[role])
        self.snapshots[role] = prefix.read_snapshot(self.model, path, record, key)

    def waveform(self, frames, label="decode"):
        self._live()
        self.check()
        self.meter.phase = label
        if isinstance(frames, np.ndarray):
            frames = torch.from_numpy(frames)
        if (frames.device.type != "cpu" or frames.ndim != 2 or frames.shape[1] != 11
                or not 1 <= len(frames) <= 192 or frames.dtype != torch.long
                or int(frames[:,1:].min()) < 0 or int(frames[:,1:].max()) >= 4096):
            raise ValueError("Expected 1..192 rows of valid Drama 3 acoustic codes")
        start = now()
        pcm = decode(self.codec, frames)
        torch.cuda.synchronize()
        elapsed = (now() - start) * 1000
        self.meter.take()
        require(pcm.dtype == np.float32 and len(pcm) == len(frames)*2048, "Unexpected PCM")
        self.check()
        return pcm, elapsed

    def generate(self, case, *, kind="auto", label="request", strict=None):
        """Return (telemetry, int64 frames, mono float32 PCM). Never play audio."""
        self._live()
        self.check()
        m, reader, meter = self.model, self.reader, self.meter
        role, seed = case.get("role"), case["seed"]
        boundary = self.boundaries.get(role, 0)
        if kind == "auto":
            kind = ("hit" if role in self.snapshots else "build") if boundary else "stock"
        if kind not in ("stock", "build", "hit") or (kind != "stock" and not boundary):
            raise ValueError("Plan a nonempty prefix first")
        if kind == "hit" and role not in self.snapshots or kind == "build" and role in self.snapshots:
            raise ValueError("Wrong prefix state")
        strict = self.strict_hits if strict is None else strict
        context = {}
        old = m.backbone.embed

        def capture(x):
            if m.backbone.offset == boundary:
                if "captured" in context:
                    raise RuntimeError("Repeated prefix boundary")
                self.snapshots[role], context["captured"] = prefix.capture_at_boundary(m, self.addresses, key)
            return old(x)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        meter.phase = label + "_ar"
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with ExitStack() as stack:
            stack.enter_context(reader.select(True))
            if kind == "build":
                stack.enter_context(patch.object(m.backbone, "embed", capture))
            start = now()
            prompt = self.prompt(case)
            after_prompt = now()
            n = 0
            key = None if kind == "stock" else prefix.key_for(self.ctx, role, prompt, boundary)
            m.backbone.prepare_prompt(prompt)
            if kind == "hit":
                n = boundary
                context["restored"] = prefix.apply_snapshot(m, self.addresses, self.snapshots[role], key, strict)
                frames, finish = prefix.resume_graph(m, self.graph, prompt, n)
            else:
                frames, finish = generate.generate_drama3(m, prompt, **SAMPLING)
            torch.cuda.synchronize()
            ar = now()
        meter.take()
        meter.phase = label + "_trim"
        pre = release(reader)
        meter.phase = label + "_wave"
        before_codec = now()
        samples = decode(self.codec, frames) if len(frames) else np.empty((0,), dtype=np.float32)
        torch.cuda.synchronize()
        wave = now()
        meter.take()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        end = now()
        meter.phase = label + "_audit"
        assert (kind == "build") == ("captured" in context) and (kind == "hit") == ("restored" in context)
        assert m.backbone.offset == len(prompt) and (len(frames) == 192) == (finish == "length")
        assert finish in ("eos", "length") and len(samples) == len(frames) * 2048
        self.check()
        io = reader.report(True)
        assert io["layers"] == len(reader.active_layers) * ((len(prompt) - n + 31) // 32)
        record = dict(seed=seed, kind=kind, prefix=context, n=n, prompt_hash=digest(prompt.numpy()),
                      prompt_rows=len(prompt), finish=finish, prompt_ms=(after_prompt-start)*1000,
                      ar_ms=(ar-after_prompt)*1000, wave_ms=(wave-before_codec)*1000,
                      request_ms=(end-start)*1000, released=pre["gpu_bytes"], pool_before=pre,
                      trim_ms=1000*((before_codec-ar)+(end-wave)), logical=io["logical"],
                      stable_buffers=len(self.addresses), pool_end=io["pool"], largest=io["largest"],
                      allocated_peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved())
        if not self.plan.full:
            record.update(tiers=io["tiers"], storage=self.router.report_timing())
        return record, frames.numpy(), samples
