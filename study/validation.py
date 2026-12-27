"""Exact graph checks against archived traces. No timing here is a benchmark."""
from contextlib import contextmanager

from .common import SAMPLING, digest, generate, memory, now, run_dir, save_json, torch
from .graphs import Decode
from .mapped import Mapped
from lab.trace import Recorder
import numpy as np


def diff(actual, expected):
    shapes = None
    if actual.shape != expected.shape:
        shapes = [list(actual.shape), list(expected.shape)]
        if actual.ndim != expected.ndim or actual.shape[1:] != expected.shape[1:]:
            return dict(count=None, first=None, shapes=shapes)
        common = min(len(actual), len(expected))
        actual, expected = actual[:common], expected[:common]
    if actual.dtype == expected.dtype == np.float32:
        # Keep signed zeros and the exact router weight bits in the comparison.
        actual, expected = actual.view(np.uint32), expected.view(np.uint32)
    bad = actual != expected
    count = int(np.count_nonzero(bad))
    first = None
    if count:
        first = [int(i) for i in np.unravel_index(bad.argmax(), bad.shape)]
    return dict(count=count, first=first, shapes=shapes)


def rows_for_output(frames, finish):
    if finish == "eos":
        return frames
    if finish == "length" and frames > 0:
        return frames - 1
    raise ValueError(f"Unexpected termination: {frames} frames, {finish!r}")


def untouched(sentinel, start, end):
    return bool(sentinel[:start].all() and sentinel[end:].all())


def observed_arrays(graph, recorder, prompt, frames, finish):
    """Eager hooks see only prefill. Replays record the remaining rows on device."""
    k = len(prompt)
    end = k + rows_for_output(len(frames), finish)
    if end > graph.limit:
        raise ValueError("Observation exceeds graph capacity")
    chunks = [len(t) for t in recorder.ids[0]]
    if (recorder.hidden or sum(chunks) != k
            or any([len(t) for t in layer] != chunks for layer in recorder.ids)):
        raise ValueError("Unexpected prefill trace or eager decode fallback")

    ids = graph.obs_ids.cpu().numpy()
    weights = graph.obs_w.cpu().float().numpy()
    hidden = graph.obs_h.cpu()
    guards = {
        "ids": untouched(ids == -1, k, end),
        "weights": untouched(np.isnan(weights), k, end),
        "hidden": untouched(torch.isnan(hidden).numpy(), k - 1, end),
    }
    # Keep signed IDs until after comparison, so a missing write (-1) cannot
    # masquerade as a valid expert 255. Hidden states retain their BF16 bits.
    pre_ids = torch.stack([torch.cat(layer) for layer in recorder.ids], dim=1).cpu().numpy()
    pre_weights = torch.stack([torch.cat(layer) for layer in recorder.weights], dim=1)
    arrays = dict(
        prompt=prompt.numpy(), pre_chunks=np.asarray(chunks, dtype=np.int64),
        frames=frames.numpy(), ids=np.concatenate((pre_ids, ids[k:end])),
        weights=np.concatenate((pre_weights.cpu().float().numpy(), weights[k:end])),
        hidden_bf16=hidden[k - 1:end].view(torch.uint16).numpy(),
    )
    return arrays, guards


def inspect_graph(arrays, source, case):
    reference = run_dir(source) / case["id"]
    gold = np.load(reference.with_suffix(".npy"), allow_pickle=False)
    if digest(gold) != case["frame_hash"]:
        raise ValueError(f"Archived frames changed for {reference.name}")
    k = case["prompt_rows"]
    checks = {"frames": diff(arrays["frames"], gold)}
    with np.load(reference.with_suffix(".npz"), allow_pickle=False) as trace:
        checks["prompt"] = diff(arrays["prompt"], trace["prompt"])
        checks["pre_chunks"] = diff(arrays["pre_chunks"], trace["pre_chunks"])
        for field in ("ids", "weights"):
            expected = trace[field]
            checks["prefill_" + field] = diff(arrays[field][:k], expected[:k])
            checks[field] = diff(arrays[field][k:], expected[k:])
        checks["hidden"] = diff(arrays["hidden_bf16"], trace["hidden_bf16"])
        checks["first_hidden"] = diff(arrays["hidden_bf16"][:1], trace["hidden_bf16"][:1])
    return checks


def accepted(record):
    if record["observe"]:
        required = {
            "frames", "prompt", "pre_chunks", "prefill_ids", "prefill_weights",
            "ids", "weights", "hidden", "first_hidden",
        }
        if not required.issubset(record.get("check", {})):
            return False
        if set(record.get("guards", {})) != {"ids", "weights", "hidden"}:
            return False
    return (
        record["finish"] == record["expected_finish"]
        and record["prompt_hash"] == record["expected_prompt_hash"]
        and record["frame_hash"] == record["expected_frame_hash"]
        and record["frame_shape"] == record["expected_frame_shape"]
        and record["head_calls"] == record["decode_rows"] + 1
        and all(record.get("guards", {}).values())
        and all(
            item["count"] == 0 and item["first"] is None and item["shapes"] is None
            for item in record.get("check", {}).values()
        )
    )


def trial(graph, prompt, case, source, out, label):
    """Measure the first LM-head boundary in a diagnostic run, then verify on CPU."""
    model = graph.m
    if len(prompt) + SAMPLING["max_new_tokens"] > graph.limit:
        raise ValueError(f"Request {case['id']} exceeds capture capacity")
    boundary = None
    calls = 0

    def before_head():
        nonlocal boundary, calls
        if boundary is None:
            torch.cuda.synchronize()
            boundary = now()
        calls += 1

    torch.manual_seed(case["seed"])
    recorder = Recorder(model) if graph.trace else None
    try:
        with graph.listen_head(before_head):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = now()
            model.backbone.prepare_prompt(prompt)
            frames, finish = generate.generate_drama3(model, prompt, **SAMPLING)
            torch.cuda.synchronize()
            end = now()
            inference_peaks = memory()
    finally:
        if recorder is not None:
            for handle in recorder.handles:
                handle.remove()
    if boundary is None:
        raise RuntimeError("Graph head was never called")
    rows = rows_for_output(len(frames), finish)
    record = dict(
        id=case["id"], label=label, source=source, seed=case["seed"], observe=graph.trace,
        prompt_hash=digest(prompt.numpy()), expected_prompt_hash=case["prompt_hash"],
        prompt_rows=len(prompt),
        frames=len(frames), finish=finish, expected_finish=case["finish"],
        frame_shape=list(frames.shape), expected_frame_shape=[case["frames"], prompt.shape[1]],
        frame_hash=digest(frames.numpy()), expected_frame_hash=case["frame_hash"],
        decode_rows=rows, head_calls=calls, ar_s=end - start,
        prefill_s=boundary - start, decode_s=end - boundary,
        decode_ms_per_frame=(end - boundary) * 1000 / len(frames) if len(frames) else None,
        inference_peaks=inference_peaks,
    )
    if recorder is not None:
        arrays, guards = observed_arrays(graph, recorder, prompt, frames, finish)
        record["trace_file"] = label + ".npz"
        np.savez(out / record["trace_file"], **arrays)
        record["guards"] = guards
        record["check"] = inspect_graph(arrays, source, case)
    record["match"] = accepted(record)
    if not record["match"]:
        np.save(out / "diverged.npy", frames.numpy(), allow_pickle=False)
    return record


def pool_bytes(graph):
    pool = graph.pool()
    segments = torch.cuda.memory_snapshot(pool)
    if any(segment["segment_pool_id"] != pool for segment in segments):
        raise RuntimeError("Allocator did not filter the requested graph pool")
    return dict(
        segments=len(segments),
        reserved=sum(s["total_size"] for s in segments),
        allocated=sum(s["allocated_size"] for s in segments),
    )


@contextmanager
def mapped(model, report, out):
    report["before_mapping"] = memory()
    torch.cuda.reset_peak_memory_stats()
    start = now()
    with Mapped(model, block=report["args"]["block"]) as router:
        report.update(
            pin_s=now() - start, mapped_bytes=router.pins.mapped_bytes,
            registered_bytes=sum(t.nbytes for t in router.pins.registered),
            mapped_peaks=memory(),
        )
        save_json(out / "mapped.json", report)
        yield router


@contextmanager
def captured(router, report, key, *, observe):
    attention = report["args"]["attention"]
    stage = {"observe": observe, "before_capture": memory(), "attention": attention}
    report.setdefault("captures", {})[key] = stage
    torch.cuda.reset_peak_memory_stats()
    start = now()
    graph = Decode(router.model, report["args"]["limit"], router, observe=observe, attention=attention)
    if graph.prefix_op is not None:
        stage["operator_schema"] = str(graph.prefix_op._schema)
    try:
        graph.capture()
        torch.cuda.synchronize()
        stage.update(capture_s=now() - start, capture_peaks=memory())
        if graph.body_graph.pool() == graph.head_graph.pool():
            raise RuntimeError("Expected independent capture pools")
        stage["pools"] = dict(body=pool_bytes(graph.body_graph), head=pool_bytes(graph.head_graph))
        with graph.use():
            yield graph
    finally:
        graph.close()


def checkpoint(out, report):
    # A reader should see either the previous record or the whole next one.
    path = out / "report.json"
    pending = out / "report.tmp"
    save_json(pending, report)
    pending.replace(path)


@contextmanager
def recording(out, report):
    report.update(
        status="running",
        memory_scope="CUDA peaks per stage, host peaks cumulative, current values at stage end",
    )
    if "diagnostic_steps" not in report["args"]:
        report["timing_scope"] = "diagnostic AR, synchronized before first LM head, excludes Codec"
    checkpoint(out, report)
    try:
        yield
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    else:
        report["status"] = "passed"
    finally:
        checkpoint(out, report)


def save_trial(out, report, group, record):
    report.setdefault(group, []).append(record)
    print(group, record["label"], record["frames"], record["finish"], record["match"], flush=True)
    if not record["match"]:
        raise ValueError(f"Graph mismatch in {record['label']}")
    checkpoint(out, report)
