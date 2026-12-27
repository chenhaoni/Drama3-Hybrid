# How one line reaches the decoder

Drama 3 has about 36.88 GiB of weights, including roughly 30.01 GiB of routed experts. **Capacity** determines where all the experts live. **Latency** depends on how quickly the current step can reach the few it needs. The GPU still performs most of the computation.

![Prompt, prefix, routing, storage tiers and waveform decoding](../../assets/architecture-en.svg)

[Mermaid source](flow.mmd) · [Configuration formulas](reference.md) · [Session API](api.md)

## 1　Trim resident tensors while preserving sampling

Speech synthesis uses 4,096 semantic IDs plus EOS as output candidates. `lab/compact.py` keeps those rows, then scatters scores back into the original index space with negative infinity elsewhere. The sampler still sees the original IDs. On input, the prompt embeddings are looked up ahead of time. Only the semantic table stays resident for frame-by-frame generation.

The head and input changes remove 1,016,590,336 and 1,016,594,432 resident bytes respectively. This relies on a restricted set of speech candidates. A general-purpose model requiring logits across its entire vocabulary cannot assume the same reduction.

## 2　Place 10,240 expert rows

There are 40 layers with 256 routed experts each. A fixed global ranking orders experts across layers. The first `g` rows go to the GPU. In low-memory mode the next `w` rows live in pinned memory, and the remaining rows are read from a file. Placement preserves the model's routing decisions.

| Component | Size | Invariant |
| --- | ---: | --- |
| Combined gate and up weights | 2,097,152 B | Original FP8 representation |
| Inverse scales | 512 B | Block scales |
| Down weights | 1,048,576 B | Original FP8 representation |
| Inverse scales | 256 B | Block scales |
| Useful payload per row | 3,146,496 B | Sum of four components |
| On-disk stride | 3,149,824 B | 769 × 4,096, about 30.04 GiB total |

Use `rank × 3,149,824` as the file offset and `(rank − g) × 3,149,824` within the warm region. Keep these coordinate systems separate. The read-only bank records its ranking digest, shard identity and full SHA-256. All profiles share the same order.

## 3　Remove CPU stalls in the frame loop

In `full` mode the lookup table holds GPU tensor addresses and CUDA device aliases for mapped host memory. The Triton `_gather8` kernel gathers four fields in each layer's top-eight order into fixed scratch buffers. The mapping and graph owners must remain alive through all replays.

One graph runs the body and another runs the output stage. Device-side prefix lengths and mapped reads reduce CPU round trips to inspect routing IDs and schedule transfers. Replay depends on stable addresses. Never persist pointers or carry them across sessions.

In one earlier short-line experiment, pinning 2,141 expert rows on the GPU reduced the logical cold payload from 32.821 to 15.971 GiB. Overall speed still depends on routing synchronization, graph scheduling, prefill and waveform decoding. The headline speedups come from complete request measurements.

## 4　Reuse a prompt and resample each line

Prefill uses 32-row chunks. Repeated expert IDs within a layer are deduplicated and mapped back to their original order. After autoregression, the engine synchronizes, evicts the prefill pool, checks the requested byte delta and remaining capacity, then decodes the waveform.

`plan_prefixes` compares actual 11-column prompt rows for each role. For `c` shared rows, the boundary is `n = 32 × floor((c − 1) / 32)`, with zero for an empty prefix. Row `n − 1` still needs the label from row `n`.

- Sharing 32 rows gives a zero boundary. Sharing 33 permits 32 cached rows. Sharing 97 permits 96.
- Identity includes `n + 1` prompt rows, the role transcript and codes, plan, sampling, device, weights, code, configuration and tokenizer.
- Restore writes in place into 46 KV buffers and 60 linear states. Sealing and disk reads use full checks. `--strict-hits` recomputes digests for in-memory hits too.
- Snapshots hold prompt state. Every new line still uses its own seed. Replan when changing roles or chunk boundaries.

## 5　Use segmented graphs when host memory is tight

A and B2 share a 64-row pinned window for cold experts. A uses the operating system file cache. B2 uses Windows unbuffered reads and a bounded process-local LRU. Device caches can still intervene. The B2 budget covers pinned rows and LRU entries. The transfer window is separate.

Each step has 40 routing boundaries. The CPU dispatches rows from the GPU, pinned region or file at these boundaries. The body becomes 41 ordered segments sharing a graph pool. The output graph stays separate. This bounds storage at the cost of synchronization and I/O. Requested bytes include repeat reads and cannot be equated to physical SSD traffic.

On Windows, track process commit, registered host bytes and the system-wide change separately. `Peak process commit + registered bytes` is a planning estimate. Background activity and driver cleanup can change the observed system total.

## 6　Separate reference import and waveform decoding

A separate CUDA process encodes a new voice with the full codec and exits. The main process constructs a decode-only module through `meta`, omitting 3 GiB of masks and 911,659,520 bytes of encoder-only data.

The full codec uses 4,912,776,712 bytes and the resident decoder uses 779,891,720 bytes, a reduction of about 3.85 GiB. The engine verifies retained tensor digests and requested memory. Audio comparisons preserve cold and warm order and compare float32 bit patterns sample by sample.

## The additional tradeoff at 8 GiB

`w8g128_all` packs 328 matrices outside the routed expert bank into symmetric INT8 groups of 128 columns with FP16 scales. Routed experts remain FP8. Triton handles one-row and multi-row inputs separately, reconstructing BF16 values within tiles. This avoids a full dequantized parameter and an external general matrix multiply workspace. Outputs and other working buffers still occupy memory.

This path is lossy. Matching the W8 archive bit for bit establishes implementation consistency only. See [quality checks and known failures](limits.md) for the comparison with FP8.
