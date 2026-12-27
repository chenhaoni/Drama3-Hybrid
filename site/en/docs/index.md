# Hybrid inference for Drama 3

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [Install locally](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/en/install.md) · [Studio · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.en.md)

**Built with Fish Audio** · Independent research · Windows x64 · CUDA

Suppose three characters share a scene. How long do you wait for the first complete line? Once the voices are ready, how fast can you generate the rest?

On an RTX 5090 with a 24 GiB cap, the first complete waveform took **33.78 s** on average after the worker was released. That includes framework and model loading. Required files had been read and reference codes were already available. Reference encoding and streaming latency were outside this measurement.

With the model and roles ready, the 18-line batch averaged **36.01 s** for **59.54 s** of audio. Treat the two measurements separately.

## Find your starting point

| Goal | Open | What you get |
| --- | --- | --- |
| Check a machine | [Planner](../plan.html) | Three resource inputs, guards and commands |
| Generate speech | [Quickstart](start.md) | Environment checks, a request and WAV export |
| Understand memory | [Architecture](architecture.md) | Expert placement, caches and codec |
| Tune a profile | [CLI and planning](reference.md) | Flags, units, constraints and selection order |
| Integrate an app | [Sessions and data](api.md) | Python calls, roles and output contract |
| Audit the numbers | [Measurements](measurements.md) | Paired times, baselines, failures and verifier |
| Troubleshoot | [Limits and fixes](limits.md) | Memory errors, length caps and negative results |
| Automate safely | [Agent guide](agent.md) | File map, lifecycle and acceptance checks |
| Check provenance | [Sources and terms](sources.md) | Pinned upstream versions and scope |

## What comes with this package

The offline site includes a planner, guides, examples and measured data. Speech generation requires a prepared local installation. The page never opens model weights, inspects hardware or uploads text.

Run the commands from the engine root. It contains `run.ps1`, `.venv`, `.local/ref`, `lab`, `study/engine_v2` and a reference to a verified checkpoint. The documentation and the engine subdirectory alone cannot recreate that environment.

## How to read the profiles

- For 24 and 16 GiB, consider sustained batch time alongside [startup and per-line variability](measurements.md).
- 12 GiB preserves FP8 and matched a host-uncapped baseline on fixed inputs. Check system commit separately.
- 8 GiB uses lossy W8. Review endings, silent tails and stop reasons before using an output.
- All measurements come from one RTX 5090. Capacity caps cannot reproduce another GPU's bandwidth or a physical 32 GB computer's file cache.

[Complete English technical guide](TECHNICAL_DEEP_DIVE.md) · [Machine index](../../llms.txt) · [Measurement summary](../../data/benchmarks.json)
