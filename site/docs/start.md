# 从两句台词到 WAV

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md)

本页针对已经配置好的 Windows 引擎。第一次建议先用无参考的两句短文本，确认能得到完整结尾，再录入角色。本页中的网页链接只提供输入模板和辅助脚本。

## 1　确认工作目录

在引擎根目录打开 PowerShell。以下命令只检查文件和规划参数，不启动 CUDA。

```powershell
Test-Path .\run.ps1
Test-Path .\.venv\Scripts\python.exe
Test-Path .\.local\baseline.json
Test-Path .\.local\ref\SHA256SUMS
Test-Path .\results\pilot-hot.json
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26
```

前五项都应为 `True`。若缺文件，请核对本机安装。规划成功只说明资源数字可行，无法证明模型文件完整。

这三个整数依次代表**空闲显存、可用物理内存、整机提交余量**，单位为 GiB。Windows 任务管理器把已提交内存显示为“已用 / 上限”。例如 38 / 64 的余量约为 26。输入示例预计选中 12 GiB、A、776 个显存专家槽和 1,792 行锁页。若你实际资源不同，先用[配置助手](../plan.html)换成自己的数字。

## 2　复用或准备缓存

已有校验通过的 `runs/cache` 可以复用。首次建立或手工核对完整专家库与 W8 缓存时运行以下命令。读取和写入这些大文件需要时间。

```powershell
.\run.ps1 study.engine_v2 prepare runs/cache
```

FP8 库约占 30.04 GiB，W8 目录约 2.23 GiB，另需检查点和运行空间。首次创建前至少留出相应容量与额外 8 GiB 余量。命令会校验缓存，发现错误时请保留旧目录，在 `runs/` 下用全新路径重建，并同步更改后续 `--cache` 参数。

## 3　准备请求

将 [requests.json](../examples/requests.json) 下载到引擎根目录，或用编辑器保存以下 UTF-8 无 BOM 文件。每项必须有非空文本和整数种子，保留顺序。

```json
{
  "requests": [
    {"text": "雨停了。你看，整座城都亮了起来。", "seed": 1214},
    {"text": "The last train is still at the platform.", "seed": 1215}
  ]
}
```

本例没有指定角色。相同种子不保证更换分块、参考音或运行版本后仍会生成相同的声音。

## 4　生成并核对

下方命令会占用本机 GPU。确认已选择合适配置且没有其他会话在使用引擎，再在同一 PowerShell 窗口执行。这里把计划固定在上面的示例值，资源不符时应使用配置助手产生的参数。

```powershell
$out = "runs/demo-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\requests.json $out --cache runs/cache --target 12 --mode A --warm-slots 1792
if ($LASTEXITCODE -ne 0) { throw "Batch did not finish" }
$report = Get-Content -LiteralPath "$out/report.json" -Raw -Encoding utf8 | ConvertFrom-Json
$report.outputs | Select-Object name, finish, frames, sample_rate, request_ms
```

预期两项，依次为 `request_0000` 和 `request_0001`。检查每项 `finish` 是否为 `eos`。若为 `length`，先试听或拆短句子再生成。单条最多 192 帧，按每帧 2,048 个采样点折合约 8.92 秒。

输出目录必须位于引擎 `runs/` 下，父目录已存在，本轮目录尚未创建。失败后使用新目录重试，保留首次报错和文件。

## 5　导出第一句

批量命令输出 `.npy` 数组。下载 [export_wav.py](../examples/export_wav.py) 到引擎根目录，在相同窗口运行。它只处理现有数组，不播放声音，也不调用模型。

```powershell
.\.venv\Scripts\python.exe -E -s -B -X utf8 .\export_wav.py $out 0 "$out/line-01.wav"
```

脚本检查完成状态、采样率、帧数和有限值，用独占新建方式写入 44.1 kHz 单声道 float32 WAV，然后回读并逐位核对。索引从 0 开始。它会拒绝已存在的目标文件和触及长度上限的片段。

## 6　让同一角色说多句

只使用已获授权的音频。准备单声道 44,100 Hz、至少 2,048 个采样点的 WAV，命名为 `role.wav`。另存 [with-reference.json](../examples/with-reference.json) 至引擎根目录，务必将 `transcript` 改成录音中逐字说出的原文。

```powershell
.\run.ps1 study.engine_v2 encode .\role.wav runs/my_role
if ($LASTEXITCODE -ne 0) { throw "Reference import failed" }
$next = "runs/role-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\with-reference.json $next --cache runs/cache --target 12 --mode A --warm-slots 1792
```

编码使用同一块 GPU 的独立短进程。`runs/my_role` 必须是全新目录，已经编码且校验有效时可跳过第一步。角色目录相对于 JSON 所在路径解析。`report.json` 的 `outputs[].kind` 表示完整提示、建立或命中前缀。是否复用由实际提示决定。

[继续查看会话接口](api.md) · [遇到错误](limits.md)
