"""Observe routes at the expert input before staging remaps IDs. Single-request eager mode."""

import time
import numpy as np
import torch


class Recorder:
    def __init__(self, model):
        self.pool = model.offload_pool
        self.handles = []
        self.layers = model.backbone.model.layers
        self.hidden = []
        self.ids = [[] for _ in self.layers]
        self.weights = [[] for _ in self.layers]
        self.layer_inputs = {k: [] for k in (2, 19, 39)}
        self.after_first = None
        self.start_decode = None

        def collect(layer):
            def hook(module, inputs):
                x, ids, weights = inputs
                self.ids[layer].append(ids.detach())
                self.weights[layer].append(weights.detach())
                if layer in self.layer_inputs and self.hidden:
                    self.layer_inputs[layer].append(x.detach())

            return hook

        def head(module, inputs):
            if not self.hidden:
                torch.cuda.synchronize()
                self.start_decode = time.perf_counter()
                self.prefill_counts = {
                    k: int(getattr(self.pool, k))
                    for k in ("calls", "bytes_transferred", "experts_transferred")
                }
            self.hidden.append(inputs[0].detach())

        def next_backbone(module, inputs):
            if len(self.hidden) == 1 and self.after_first is None:
                self.after_first = time.perf_counter()

        for i, layer in enumerate(self.layers):
            self.handles.append(layer.mlp.experts.register_forward_pre_hook(collect(i)))
        self.handles.append(model.backbone.lm_head.register_forward_pre_hook(head))
        self.handles.append(model.backbone.register_forward_pre_hook(next_backbone))

    def finish(self, path, prompt, frames, finish, start, end, before, delta):
        for h in self.handles:
            h.remove()
        lengths = [x.shape[0] for x in self.ids[0]]
        for layer in self.ids:
            assert lengths == [x.shape[0] for x in layer]
        n = len(prompt)
        decode_rows = len(frames) - int(finish == "length")
        assert len(self.hidden) == decode_rows + 1 and sum(lengths) == n + decode_rows
        pre = {key: v - before[key] for key, v in self.prefill_counts.items()}
        post = {key: v - pre[key] for key, v in delta.items()}
        ids = torch.stack([torch.cat(a, 0) for a in self.ids], dim=1).cpu().numpy()
        assert ids.shape == (n + decode_rows, len(self.layers), 8)
        assert (
            ids.min() >= 0
            and ids.max() < 256
            and np.all(np.diff(np.sort(ids, axis=-1), axis=-1) > 0)
        )
        weights = torch.stack([torch.cat(a, 0) for a in self.weights], dim=1).float().cpu().numpy()
        assert np.isfinite(weights).all() and np.allclose(weights.sum(axis=-1), 1, atol=0.005)
        cpu_layers = [
            i for i, layer in enumerate(self.layers) if not layer.mlp.experts.w13_weight.is_cuda
        ]
        cold = np.ones((len(self.layers), 256), dtype=bool)
        for i in cpu_layers:
            cold[i, list(getattr(self.layers[i].mlp.experts, "hot_ids", ()))] = False
        pre_chunks = lengths[: len(lengths) - decode_rows]
        assert sum(pre_chunks) == n
        at = 0
        count = 0
        for size in pre_chunks:
            count += sum(
                int(cold[layer, np.unique(ids[at : at + size, layer])].sum())
                for layer in cpu_layers
            )
            at += size
        misses = sum(int(cold[layer, ids[n:, layer]].sum()) for layer in cpu_layers)
        for observed, expected in [(pre, count), (post, misses)]:
            assert observed["experts_transferred"] == expected
            assert observed["bytes_transferred"] == expected * 3146496
        hidden = torch.cat(self.hidden, 0).view(torch.uint16).cpu().numpy()
        activations = {
            f"layer{layer}_bf16": torch.cat(values, 0).view(torch.uint16).cpu().numpy()
            if decode_rows
            else np.empty((0, 2048), dtype=np.uint16)
            for layer, values in self.layer_inputs.items()
        }
        np.savez(
            path.with_suffix(".npz"),
            ids=ids.astype(np.uint8),
            weights=weights,
            prompt=prompt.numpy(),
            pre_chunks=pre_chunks,
            hidden_bf16=hidden,
            **activations,
        )
        return dict(
            prefill_s=self.start_decode - start,
            decode_s=end - self.start_decode,
            decode_rows=decode_rows,
            first_frame_proxy_s=None if self.after_first is None else self.after_first - start,
            prefill_staging=pre,
            decode_staging=post,
            pre_chunks=pre_chunks,
        )
