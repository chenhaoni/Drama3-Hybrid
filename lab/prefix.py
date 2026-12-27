"""Chunk-aligned prefix replay, A/B/A contamination check and first PCM timing."""

from .bench import (
    cli,
    run_dir,
    save_json,
    make_prompt,
    get_refs,
    generate,
    start_info,
    now,
    decode,
    codec_load,
    torch,
    np,
    CKPT,
    SAMPLING,
    peaks,
    digest,
    load_offloaded_model,
)
import hashlib


def buffers(model, n, paired):
    for i, layer in enumerate(model.backbone.model.layers):
        if layer.layer_type == "full_attention":
            for key in ("k_cache", "v_cache"):
                yield f"b{i}_{key}", getattr(layer.self_attn, key)[:, :, :n]
        else:
            for key in ("conv_state", "recurrent_state"):
                yield f"b{i}_{key}", getattr(layer.linear_attn, key)
    tower = model.audio_decoder
    for i, layer in enumerate((*tower.shared_layers, *tower.residual_layers)):
        for key in ("k_cache", "v_cache"):
            yield f"t{i}_{key}", getattr(layer.transformer_layer.attention, key)[:, :, :paired]


def prefill(model, prompt, start=0, end=None):
    """Process whole pinned-size chunks. Pairing always follows the full prompt."""
    frames = prompt.to(model.device)
    bb, t = model.backbone, model.audio_decoder
    pos = torch.arange(len(prompt), device=t.device)
    size = SAMPLING["prefill_chunk_size"]
    if end is None:
        end = len(prompt)
    assert start % size == 0 and start < end <= len(prompt)
    for i in range(start, end, size):
        j = min(end, i + size)
        f = frames[i:j]
        x = t.embed_backbone(f, bb.embed(f[:, 0]))
        h = bb(inputs_embeds=x[None], input_pos=pos[i:j])[0]
        m = min(len(frames) - 1, j)
        if m > i:
            t.prefill(h[: m - i], pos[i:m], frames[i:m], frames[i + 1 : m + 1])
    return h[-1:]


def collect(model, n):
    return {k: v.contiguous().cpu() for k, v in buffers(model, n, n)}


def restore(model, n, state):
    for k, target in buffers(model, n, n):
        target.copy_(state[k])


def state_hash(model, n):
    h = hashlib.sha256()
    for k, t in buffers(model, n, n - 1):
        h.update(k.encode())
        h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def timed(fn):
    torch.cuda.synchronize()
    s = now()
    v = fn()
    torch.cuda.synchronize()
    return v, now() - s


def first_draw(model, h, prompt):
    torch.manual_seed(1214)
    t = model.audio_decoder
    frames = prompt.cuda()
    logits = model.backbone.compute_logits(h)
    sample = t.decode_step(
        logits,
        h,
        torch.tensor([len(prompt) - 1], device=t.device),
        frames[-1:],
        frames[:, 0],
        temperature=0.7,
        top_k=30,
        top_p=0.7,
    )
    return sample.cpu().tolist()[0]


def probe_prefix(model, refs, role, other):
    def make(r, s):
        return make_prompt(model, dict(role=r, text=s), refs)

    a = make(role, "我知道了。")
    b = make(role, "原来你早就知道了。")
    c = make(other, "你的车快到了。")
    size = SAMPLING["prefill_chunk_size"]
    joint = min(len(a), len(b))
    diff = (a[:joint] != b[:joint]).any(dim=-1).nonzero()
    common = int(diff[0, 0]) if len(diff) else joint
    n = (common - 1) // size * size
    assert n > 0 and torch.equal(a[: n + 1], b[: n + 1]) and not torch.equal(c[: n + 1], b[: n + 1])
    generate.ensure_drama3_caches(model, max(map(len, (a, b, c))) + SAMPLING["max_new_tokens"])
    prefill(model, b)
    _, build_s = timed(lambda: prefill(model, a, 0, n))
    snapshot, snapshot_s = timed(lambda: collect(model, n))
    expected = state_hash_after = None
    runs = []
    for i in range(3):
        h, full_s = timed(lambda: prefill(model, b))
        expected = state_hash(model, len(b))
        gold = first_draw(model, h, b)
        prefill(model, c)  # unrelated reference overwrites the live state
        _, restore_s = timed(lambda: restore(model, n, snapshot))
        out, tail_s = timed(lambda: prefill(model, b, n))
        state_hash_after = state_hash(model, len(b))
        actual = first_draw(model, out, b)
        runs.append(
            dict(
                full_s=full_s,
                restore_s=restore_s,
                suffix_s=tail_s,
                resumed_s=restore_s + tail_s,
                hidden_bits_equal=bool(torch.equal(h, out)),
                hidden_max_abs=float((h - out).abs().max()),
                first_codes_equal=gold == actual,
                state_bits_equal=expected == state_hash_after,
            )
        )
    return dict(
        role=role,
        distractor=other,
        common_rows=common,
        resumed_at=n,
        target_rows=len(b),
        saved_bytes=sum(t.numel() * t.element_size() for t in snapshot.values()),
        prefix_build_s=build_s,
        snapshot_s=snapshot_s,
        runs=runs,
    )


@torch.inference_mode()
def run():
    args = cli()
    if (
        args.variant != "base"
        or args.split_storage
        or args.expert_slots
        or args.profile
        or args.trace
        or args.workload != "smoke"
    ):
        raise ValueError("This validation tool is pinned to the baseline loader")
    if args.budget > 17:
        raise ValueError("Use <=17 GiB on this machine with a resident codec")
    report = start_info(args)
    if report["device_free"] < (args.budget + 7) * 2**30:
        raise RuntimeError("Need room for a resident codec")
    refs = get_refs(args.refs, {"A", "B", "C"})
    out = run_dir(args.name)
    out.mkdir()
    generate.tqdm = lambda r: r
    torch.cuda.reset_peak_memory_stats()
    model, report["model_load_s"] = timed(
        lambda: load_offloaded_model(CKPT, gpu_budget_gib=args.budget)
    )
    report["prefix"] = []
    for role, other in (("A", "B"), ("B", "C"), ("C", "A")):
        record = probe_prefix(model, refs, role, other)
        print("prefix", record, flush=True)
        report["prefix"].append(record)
    save_json(out / "prefix.json", report)
    report["prefix_peaks"] = peaks()
    codec, report["codec_load_s"] = timed(codec_load)
    report["codec_rate"] = int(codec.sample_rate)

    def preview_trial():
        initial = None
        log = {}

        def preview(frames):
            nonlocal initial
            if initial is None:
                log["first_codes_s"] = now() - s
                initial = decode(codec, frames)
                log["first_pcm_s"] = now() - s
                log["chunk_frames"] = len(frames)
                log["chunk_rms"] = float(np.mean(initial**2) ** 0.5)

        torch.manual_seed(1214)
        torch.cuda.synchronize()
        s = now()
        prompt = make_prompt(model, {"text": "原来你早就知道了。"}, refs)
        frames, finish = generate.generate_drama3(
            model, prompt, **SAMPLING, frame_callback=preview, stream_interval=8
        )
        wave = decode(codec, frames)
        log.update(
            total_s=now() - s,
            finish=finish,
            frame_hash=digest(frames.numpy()),
            samples=len(wave),
            max_prefix_diff=float(np.abs(initial - wave[: len(initial)]).max()),
            peaks=peaks(),
        )
        print("preview", log, flush=True)
        return log

    report["trials"] = [preview_trial() for _ in range(4)]
    save_json(out / "report.json", report)


if __name__ == "__main__":
    run()
