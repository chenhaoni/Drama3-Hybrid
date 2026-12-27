"""Compare identical requests with the two TTS layouts interleaved in one process."""

from .bench import (
    cli,
    start_info,
    now,
    torch,
    ROOT,
    make_prompt,
    generate,
    SAMPLING,
    run_dir,
    save_json,
    digest,
)
from .compact import load_variant, candidate_ids
from .env import BUILD_ROOT
import collections
import json
import statistics


def trace_frame(model, prompt, out):
    from torch.profiler import profile, ProfilerActivity, supported_activities

    if ProfilerActivity.CUDA not in supported_activities():
        return {"supported": False}
    rec = profile(activities=[ProfilerActivity.CUDA])
    steps = 0
    before = 0
    approx = 0

    def before_head(module, inputs):
        nonlocal steps, before, approx
        if steps == 0:
            torch.cuda.synchronize()
            before = model.offload_pool.bytes_transferred
            rec.start()
        if steps == 1:
            torch.cuda.synchronize()
            rec.stop()
            approx = model.offload_pool.bytes_transferred - before
        steps += 1

    handle = model.backbone.lm_head.register_forward_pre_hook(before_head)
    torch.manual_seed(1214)
    try:
        generate.generate_drama3(model, prompt, **SAMPLING)
    finally:
        handle.remove()
    path = out / "one-step.json"
    rec.export_chrome_trace(str(BUILD_ROOT / path.relative_to(ROOT)))
    events = json.loads(path.read_text(encoding="utf8"))["traceEvents"]
    cats = collections.Counter()
    copies = collections.Counter()
    calls = collections.Counter()
    elapsed = collections.Counter()
    for e in events:
        category = e.get("cat")
        if not category or e.get("ph") != "X":
            continue
        cats[category] += 1
        elapsed[category] += e.get("dur", 0)
        if "memcpy" in category.lower():
            copies[e["name"]] += e.get("args", {}).get("bytes", 0)
            calls[e["name"]] += 1
    return dict(
        supported=True,
        expected_expert_h2d=approx,
        copies=copies,
        calls=calls,
        categories=cats,
        summed_us=elapsed,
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
        raise ValueError("This tool runs fixed combinations")
    report = start_info(args)
    out = run_dir(args.name)
    out.mkdir()
    generate.tqdm = lambda r: r
    model = load_variant(args.budget, "base", 768)
    bb = model.backbone
    cfg = model.config
    ids = candidate_ids(cfg).cuda()
    complete_head = bb.lm_head
    full_embedding = bb.model.embed_tokens
    prompt = make_prompt(model, dict(text="原来你早就知道了。"), {})
    compact_head = torch.nn.Linear(
        cfg.text.hidden_size, len(ids), bias=False, device="meta", dtype=torch.bfloat16
    )
    compact_head.to_empty(device="cuda:0")
    compact_head.weight.copy_(complete_head.weight.index_select(0, ids))
    cpu_embedding = torch.nn.Embedding.from_pretrained(full_embedding.weight.cpu(), freeze=True)
    band = full_embedding.weight[
        cfg.semantic_start_token_id : cfg.semantic_end_token_id + 1
    ].clone()

    def trial(layout):
        small = layout in ("compact", "head")
        split = layout in ("compact", "embed")
        bb.model.embed_tokens = cpu_embedding if split else full_embedding
        bb.lm_head = compact_head if small else complete_head
        bb.semantic_table = band if split else None
        bb.output_ids = ids if small else None
        torch.manual_seed(1214)
        torch.cuda.synchronize()
        s = now()
        bb.prepare_prompt(prompt)
        frames, finish = generate.generate_drama3(model, prompt, **SAMPLING)
        torch.cuda.synchronize()
        return dict(
            layout=layout,
            s=now() - s,
            frames=len(frames),
            finish=finish,
            frame_hash=digest(frames.numpy()),
        )

    report["warmups"] = [trial(q) for q in ["base", "compact"]]
    report["cases"] = []
    for q in ["base", "compact", "compact", "base", "compact", "base", "base", "compact"]:
        result = trial(q)
        print(result)
        report["cases"].append(result)
    report["median_s"] = {
        q: statistics.median(c["s"] for c in report["cases"] if c["layout"] == q)
        for q in ("base", "compact")
    }
    print(report["median_s"])
    save_json(out / "report.json", report)
    report["isolated"] = [trial("head"), trial("embed"), trial("base")]
    save_json(out / "report.json", report)
    report["cuda_trace"] = trace_frame(model, prompt, out)
    print(report["cuda_trace"])
    save_json(out / "report.json", report)


if __name__ == "__main__":
    run()
