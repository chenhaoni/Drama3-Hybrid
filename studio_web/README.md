# 本地配音工作台

[English](README.en.md) · [安装](../docs/install.md) · [Agent 入口](../llms.txt) · [CLI](../docs/start.md)

**Built with Fish Audio** · 本地使用 · [原创部分采用 MITNC-1.0](../LICENSE) · [Drama 3 与 Fish Speech 许可](../LICENSE-Fish-Audio.txt)

## 从一句话开始

1. 双击 `启动本地配音工作台.cmd`，在浏览器打开 `http://127.0.0.1:7860/`。查看自动建议的档位。更换显卡或关闭其他占显存程序后，刷新硬件信息。
2. 选择输出文件夹并应用。默认保存在仓库下的 `runs/studio/outputs`，每批建立独立子目录。录入自己的参考音时，先卸载引擎，再在「角色音色库」提供有授权的录音和逐字稿。
3. 加载引擎。第一次可用无参考音模式，输入短句。长文按句拆成剧本，按需指定不同角色，逐句试听并检查结束状态。每句最多 192 帧，约 8.92 秒。
4. 用完可点「卸载释放显存」。最后一个页面断开后有短暂宽限期用于刷新。正在进行的任务可能延后释放。关闭启动终端会结束本地服务。

![工作台预览，硬件和路径为示例](../assets/studio-zh.png)

## 本地 HTTP 接口

接口可以读写本机文件并调用 GPU，仅供可信的本机程序使用。请勿转发端口或放在公共代理后面。先读 `GET /api/engine/status`，避免和已有任务争用。本机通过 `GET /api/agent/guide` 取得能力说明。向 `POST /api/agent/synthesize` 发送 UTF-8 的 `application/json` 正文会实际合成。下例还请求卸载，请先确认没有其他使用者。

[工作台示例](../examples/studio-request.json)与 CLI 的 `requests` 格式分开。一次提交 1 到 100 个 `items`。

```json
{"items":[{"text":"海边的雾散了。","seed":1214}],"unload_after":true}
```

从 `batch.items` 逐句读取 `wav_path`、`pcm_path`、`codes_path`、`duration_s`、`rtf` 和 `finish`。`output_dir` 可为单批指定绝对输出目录。它不更改界面默认值。默认 `unload_after` 为 `false`，无浏览器连接时批次结束后默认空闲 120 秒再请求卸载。`finish` 为 `length` 时，检查是否截断或拖尾，缩短台词后重试。即使为 `eos` 也要听音确认。遇到 409 先检查当前任务，避免重复提交。

本机可查询 `/llms.txt`、`/api/agent/guide`、`/openapi.json`。其中可能包含绝对路径，对外分享前请脱敏。

## MCP 接入

**工作台已经打开时使用[代理模式](../examples/mcp-proxy.json)**，让客户端共用同一个工作进程。下方 JSON 中的 `D:/Drama3-Hybrid` 全部换成仓库绝对路径。客户端若要求其他配置结构，请保留 `command` 和 `args`。客户端即使忽略 `cwd`，启动脚本也能从自身位置定位仓库。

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

**[独立模式](../examples/mcp-standalone.json)**适合未打开工作台的场景。移除末尾的 `--server` 及其 URL。两种模式只选一种。独立模式通过标准输入输出通信，断开后关闭本进程的工作器。代理模式只连接本机，不接管工作台生命周期。

| 工具 | 用法 |
| --- | --- |
| `drama3_hardware` | 读取本机可用量与建议档位 |
| `drama3_plan` | 只计算方案，输入可用显存、内存和提交余量 |
| `drama3_engine_status` | 读当前状态和设置 |
| `drama3_list_voices` | 列出已经导入的角色 |
| `drama3_import_voice` | 导入获授权的音频，需空闲并调用 CUDA |
| `drama3_synthesize` | 串行生成一批，检查每句结束原因 |
| `drama3_unload` | 卸载本会话的工作进程 |

完整参数以 `tools/list` 返回的 `inputSchema` 为准。涉及录音、合成、保存路径与卸载的操作须获得使用者授权。
