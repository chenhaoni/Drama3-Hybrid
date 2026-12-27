"""Fixed phase 1 controls. Import the private environment before torch."""
from argparse import Namespace
import hashlib
import json
from pathlib import Path

from lab.bench import (
    ROOT, torch, make_prompt, start_info, generate, SAMPLING, save_json, digest, run_dir,
    now, peaks,
)
from lab.compact import load_variant
from lab.compare import read_report

BUDGETS = {0: 6, 776: 8, 1458: 10, 2141: 12}
CONTROL = {0: "slots0", 776: "slots8", 1458: "slots10", 2141: "slots12"}


def memory():
    """CUDA peaks since last reset. Windows process peaks are lifetime counters."""
    torch.cuda.synchronize()
    return dict(
        **peaks(),
        current_allocated=torch.cuda.memory_allocated(),
        current_reserved=torch.cuda.memory_reserved(),
    )


def check_source(report, reference):
    for key in ("ref_hash", "offload", "sampling", "fish", "revision"):
        if report[key] != reference[key]:
            raise RuntimeError(f"Different {key} versus phase 1")


def load_control(name, slots, control, **options):
    """Reuse a recorded layout verbatim, including the 1,360-slot held-out run."""
    out = run_dir(name)
    _, base = read_report(control)
    if base["slot_plan"]["slots"] != slots:
        raise ValueError("Reference slot count differs")
    args = Namespace(
        name=name, variant="compact", budget=base["args"]["budget"],
        expert_slots=str(slots), split_storage=True, profile="pilot-hot", **options,
    )
    report = start_info(args)
    check_source(report, base)
    rank = json.loads((ROOT / "results/pilot-hot.json").read_text("utf8"))
    report["profile_hash"] = digest(json.dumps(rank["ranking"]).encode())
    if rank["revision"] != report["revision"] or report["profile_hash"] != base["profile_hash"]:
        raise RuntimeError("Reference expert ranking changed")
    out.mkdir(exist_ok=False)
    report["control"] = control
    report["study_sha256"] = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(Path(__file__).parent.glob("*.py"))
    }
    generate.tqdm = lambda rows: rows
    torch.cuda.reset_peak_memory_stats()
    start = now()
    model = load_variant(args.budget, args.variant, slots, rank["ranking"], split=True)
    torch.cuda.synchronize()
    report.update(load_s=now() - start, slot_plan=model.slot_plan, load_peaks=memory())
    if model.slot_plan != base["slot_plan"]:
        raise RuntimeError("Expected the original experiment layout")
    torch.cuda.reset_peak_memory_stats()
    return out, report, model, base


def checked_prompt(model, case, refs):
    prompt = make_prompt(model, case, refs)
    if len(prompt) != case["prompt_rows"] or digest(prompt.numpy()) != case["prompt_hash"]:
        raise RuntimeError(f"Prompt changed for {case['id']}")
    return prompt


def setup(name, slots, **options):
    out, report, model, base = load_control(name, slots, CONTROL[slots], **options)
    case = base["cases"][0]
    prompt = checked_prompt(model, case, {})
    report.update(prompt_hash=case["prompt_hash"], seed=case["seed"], text=case["text"])
    save_json(out / "init.json", report)
    return out, report, model, prompt, case


def eager(m, prompt, c, **kwargs):
    torch.manual_seed(c["seed"])
    torch.cuda.synchronize()
    start = now()
    m.backbone.prepare_prompt(prompt)
    frames, finish = generate.generate_drama3(m, prompt, **SAMPLING, **kwargs)
    torch.cuda.synchronize()
    elapsed = now() - start
    if (frames.shape != (c["frames"], prompt.shape[1])
            or digest(frames.numpy()) != c["frame_hash"] or finish != c["finish"]):
        raise AssertionError(f"Reference differs: {len(frames)} {finish}")
    return elapsed
