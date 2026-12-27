"""A/B a single-row expert layout, keeping the pinned FP8 GEMMs and routing weights."""

from .bench import (
    cli,
    torch,
    now,
    run_dir,
    start_info,
    generate,
    make_prompt,
    digest,
    save_json,
    CKPT,
    load_offloaded_model,
    SAMPLING,
)
from .paired import trace_frame
from fish_speech.models.text2semantic.fish_omni import fp8_moe
import statistics


def single_row(default, device):
    # For 1 row with 8 distinct routes, each expert has 1 pair + 15 pads.
    # An expert block is independent of every other block. Preserve output pair
    # indices and use original expert order rather than sorting these blocks.
    layout = torch.full((8, 16), 8, dtype=torch.int32, device=device)
    layout[:, 0] = torch.arange(8, dtype=torch.int32, device=device)
    pairs = layout.flatten()
    padded = torch.tensor([128], dtype=torch.int32, device=device)

    def align(topk_ids, num_experts, block_m):
        if (
            topk_ids.shape != (1, 8)
            or block_m != 16
            or topk_ids.device != pairs.device
            or num_experts < 8
        ):
            return default(topk_ids, num_experts, block_m)
        return pairs, topk_ids.reshape(-1).int().contiguous(), padded

    return align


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
        or args.split
        or args.refs
    ):
        raise ValueError("This controlled test expects just a name and a budget")
    report = start_info(args)
    out = run_dir(args.name)
    out.mkdir()
    generate.tqdm = lambda r: r
    model = load_offloaded_model(CKPT, gpu_budget_gib=args.budget)
    prompt = make_prompt(model, dict(text="原来你早就知道了。"), {})
    default = fp8_moe.moe_align
    single = single_row(default, model.device)

    def trial(layout):
        fp8_moe.moe_align = single if layout == "direct" else default
        torch.manual_seed(1214)
        torch.cuda.synchronize()
        before = model.offload_pool.bytes_transferred
        start = now()
        frames, finish = generate.generate_drama3(model, prompt, **SAMPLING)
        torch.cuda.synchronize()
        item = dict(
            layout=layout,
            s=now() - start,
            frames=len(frames),
            finish=finish,
            frame_hash=digest(frames.numpy()),
            uploaded=model.offload_pool.bytes_transferred - before,
        )
        print(item)
        return item

    try:
        report["warmups"] = [trial("sorted"), trial("direct")]
        report["cases"] = [
            trial(x)
            for x in [
                "sorted",
                "direct",
                "direct",
                "sorted",
                "direct",
                "sorted",
                "sorted",
                "direct",
            ]
        ]
        report["median_s"] = {
            k: statistics.median(c["s"] for c in report["cases"] if c["layout"] == k)
            for k in ("sorted", "direct")
        }
        assert (
            len(
                {
                    (c["frame_hash"], c["finish"], c["uploaded"])
                    for c in report["cases"] + report["warmups"]
                }
            )
            == 1
        )
        save_json(out / "report.json", report)
        report["cuda_trace"] = trace_frame(model, prompt, out)
        save_json(out / "report.json", report)
        print(report["median_s"], report["cuda_trace"]["categories"])
    finally:
        fp8_moe.moe_align = default


if __name__ == "__main__":
    run()
