# Local Voice Studio

[简体中文](README.md) · [Install](../docs/en/install.md) · [Agent entry](../llms.txt) · [CLI](../docs/en/start.md)

**Built with Fish Audio** · Local use · [Original work under MITNC-1.0](../LICENSE) · [Drama 3 and Fish Speech terms](../LICENSE-Fish-Audio.txt)

## Start with one line

1. Double-click `Start-Studio.cmd` and open `http://127.0.0.1:7860/`. Check the detected profile. Refresh hardware readings after switching GPUs or freeing memory.
2. Select and apply an output folder. Studio defaults to `runs/studio/outputs` and creates a subfolder per batch. To add an authorized reference, unload the engine and supply your recording and exact transcript in Voice Library.
3. Load the engine. Start with a short line without a reference. Split longer text into a script, assign voices and listen to each line. Check the stop reason. Each line is limited to 192 frames, about 8.92 seconds.
4. Choose Unload Engine when finished. After the last page disconnects, Studio allows a short grace period for refresh. Active operations can defer unloading. Closing the launcher terminal ends the local service.

![Studio preview with example hardware and paths](../assets/studio-en.png)

## Local HTTP API

Use trusted local clients only. The API can read and write local files and use the GPU. Keep it off public proxies and networks. Check `GET /api/engine/status` for existing work first. Read `GET /api/agent/guide` for capabilities. Sending a UTF-8 `application/json` body to `POST /api/agent/synthesize` generates audio. This example also requests unloading, so check that no one else needs the session.

Use `items` for Studio and `requests` for the batch CLI. Studio accepts 1–100 items. The checked-in [Studio example](../examples/studio-request.json) uses Chinese.

```json
{"items":[{"text":"The mist has lifted.","seed":1214}],"unload_after":true}
```

Read `wav_path`, `pcm_path`, `codes_path`, `duration_s`, `rtf` and `finish` from each entry in `batch.items`. An absolute `output_dir` overrides the destination for one batch without changing Studio settings. By default `unload_after` is `false`. When no browser is connected, idle unloading is scheduled after 120 seconds by default. If `finish` is `length`, check for truncation or a silent tail and retry a shorter line. Listen even when the value is `eos`. Check the active job before resubmitting after HTTP 409.

The local `/llms.txt`, `/api/agent/guide` and `/openapi.json` provide further details. Redact absolute paths before sharing.

## MCP integration

**Use [proxy mode](../examples/mcp-proxy.json) when Studio is running** to share its worker. Replace every `D:/Drama3-Hybrid` in the example with the absolute checkout path. Keep `command` and `args` if your client uses a different config wrapper. The launcher locates the checkout from its own file even if the client ignores `cwd`.

```json
{
  "mcpServers": {
    "drama3": {
      "command": "D:/Drama3-Hybrid/.venv/Scripts/python.exe",
      "cwd": "D:/Drama3-Hybrid",
      "args": [
        "-I",
        "-B",
        "-X",
        "utf8",
        "-u",
        "D:/Drama3-Hybrid/start_mcp.py",
        "--server",
        "http://127.0.0.1:7860"
      ]
    }
  }
}
```

**[Standalone mode](../examples/mcp-standalone.json)** works with Studio closed. Remove the final `--server` and its URL. Choose one mode. Standalone runs over stdio and closes its worker at EOF. Proxy mode connects only to loopback and leaves Studio running.

| Tool | Purpose |
| --- | --- |
| `drama3_hardware` | Inspect current capacities and recommendation |
| `drama3_plan` | Evaluate free VRAM, available RAM and commit headroom |
| `drama3_engine_status` | Read worker state and settings |
| `drama3_list_voices` | List imported voices |
| `drama3_import_voice` | Import an authorized local recording using CUDA while idle |
| `drama3_synthesize` | Generate one serial batch and inspect each stop reason |
| `drama3_unload` | Stop the worker owned by this session |

Use `inputSchema` from `tools/list` for exact parameters. Obtain user authorization for recordings, synthesis, output paths and unloading.
