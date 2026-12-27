# Drama 3 混合推理引擎 · 完整技术手册

Built with Fish Audio · 实测日期 2026-12-24

## 01 · Drama 3 混合推理手册

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md)

**Built with Fish Audio** · 独立研究 · Windows x64 · CUDA

给三个角色配一场戏，第一句多久能听到？角色就绪后，连续生成 18 句又要等多久？

在 RTX 5090 的 24 GiB 限额下，从工作进程放行到取得第一句完整波形，平均 **33.78 秒**。测试前已读过必要文件，也已备好参考码。这项计时包含框架和模型加载，未测参考音编码或流式首包延迟。

模型和角色就绪后，连续生成 18 句平均用时 **36.01 秒**，得到 **59.54 秒**音频。两个时间来自不同环节，请分开看。

### 从这里开始

| 目标 | 入口 | 你会得到什么 |
| --- | --- | --- |
| 评估自己的电脑 | [配置助手](../plan.html) | 三个资源输入、估算门槛和可复制的命令 |
| 合成第一段声音 | [快速上手](start.md) | 检查环境、写请求、导出 WAV |
| 读懂内存布局 | [推理路径](architecture.md) | 专家调度、缓存与解码器的工作方式 |
| 调整参数 | [命令与规划](reference.md) | 每个参数的单位、约束和选档顺序 |
| 接入应用 | [会话与数据](api.md) | Python 调用、角色导入、输出结构 |
| 看基准依据 | [性能与复核](measurements.md) | 两轮数字、对照组、失败证据与检查脚本 |
| 排查问题 | [边界与排错](limits.md) | 资源不足、触顶、冷缓存和已试过的弯路 |
| 给自动化工具 | [Agent 接入](agent.md) | 文件索引、生命周期和验收规则 |
| 查版本与使用条款 | [来源与许可](sources.md) | 上游出处、版本固定与发布边界 |

### 先弄清手里有什么

这套资料包含可离线打开的展示页、资源计算器、文档、示例和实测数据。真正运行语音生成需要一套已经准备好的本地引擎。网页不会加载权重、检测硬件或上传文本。

本文中的命令在引擎根目录执行。那里应有 `run.ps1`、`.venv`、`.local/ref`、`lab`、`study/engine_v2` 和经过校验的检查点。单独下载本文档或复制 `study/engine_v2` 文件夹无法构成可运行环境。

### 哪些数字能用于决策

- 24 和 16 GiB 适合先看连续处理时间，再看[冷启动和逐句差异](measurements.md)。
- 12 GiB 保留 FP8。它在固定输入下与不限主机提交的基线输出相同。需要单独核对整机余量。
- 8 GiB 使用有损 W8。需要自行试听，尤其应检查尾音、静音段和停止原因。
- 实测来自同一台 5090。在这个环境中设置容量限制，无法重现实物小卡的带宽或一台 32 GB 电脑的文件缓存。

[下载完整中文技术文档](TECHNICAL_DEEP_DIVE.md) · [机器可读索引](../llms.txt) · [全部测量摘要](../data/benchmarks.json)

## 02 · 从两句台词到 WAV

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md)

本页针对已经配置好的 Windows 引擎。第一次建议先用无参考的两句短文本，确认能得到完整结尾，再录入角色。本页中的网页链接只提供输入模板和辅助脚本。

### 1　确认工作目录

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

### 2　复用或准备缓存

已有校验通过的 `runs/cache` 可以复用。首次建立或手工核对完整专家库与 W8 缓存时运行以下命令。读取和写入这些大文件需要时间。

```powershell
.\run.ps1 study.engine_v2 prepare runs/cache
```

FP8 库约占 30.04 GiB，W8 目录约 2.23 GiB，另需检查点和运行空间。首次创建前至少留出相应容量与额外 8 GiB 余量。命令会校验缓存，发现错误时请保留旧目录，在 `runs/` 下用全新路径重建，并同步更改后续 `--cache` 参数。

### 3　准备请求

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

### 4　生成并核对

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

### 5　导出第一句

批量命令输出 `.npy` 数组。下载 [export_wav.py](../examples/export_wav.py) 到引擎根目录，在相同窗口运行。它只处理现有数组，不播放声音，也不调用模型。

```powershell
.\.venv\Scripts\python.exe -E -s -B -X utf8 .\export_wav.py $out 0 "$out/line-01.wav"
```

脚本检查完成状态、采样率、帧数和有限值，用独占新建方式写入 44.1 kHz 单声道 float32 WAV，然后回读并逐位核对。索引从 0 开始。它会拒绝已存在的目标文件和触及长度上限的片段。

### 6　让同一角色说多句

只使用已获授权的音频。准备单声道 44,100 Hz、至少 2,048 个采样点的 WAV，命名为 `role.wav`。另存 [with-reference.json](../examples/with-reference.json) 至引擎根目录，务必将 `transcript` 改成录音中逐字说出的原文。

```powershell
.\run.ps1 study.engine_v2 encode .\role.wav runs/my_role
if ($LASTEXITCODE -ne 0) { throw "Reference import failed" }
$next = "runs/role-" + [guid]::NewGuid().ToString("N")
.\run.ps1 study.engine_v2 batch .\with-reference.json $next --cache runs/cache --target 12 --mode A --warm-slots 1792
```

编码使用同一块 GPU 的独立短进程。`runs/my_role` 必须是全新目录，已经编码且校验有效时可跳过第一步。角色目录相对于 JSON 所在路径解析。`report.json` 的 `outputs[].kind` 表示完整提示、建立或命中前缀。是否复用由实际提示决定。

[继续查看会话接口](api.md) · [遇到错误](limits.md)

## 03 · 一句台词的推理路径

Drama 3 的模型权重约为 36.88 GiB，其中约 30.01 GiB 是路由专家。**容量问题**是如何存放所有专家，**延迟问题**是如何迅速取到本步需要的那几个。引擎沿着这两个问题拆分工作，主要计算仍在 GPU 上完成。

![输入、前缀、路由、显存与主存、文件和解码的关系](../assets/architecture-zh.svg)

[图的 Mermaid 源文件](flow.mmd) · [参数与估算公式](reference.md) · [会话代码](api.md)

### 1　缩小常驻张量，保留采样语义

语音合成时，输出头只需考虑 4,096 个语义 ID 和一个 EOS。`lab/compact.py` 保留这些候选行，再把结果散回原 ID 空间，其余位置填负无穷。采样仍按原始索引进行。输入侧先查出提示嵌入，进入逐帧解码后只需常驻语义表。

两项分别减少 1,016,590,336 和 1,016,594,432 字节的常驻权重。这里利用了语音路径的候选集合。处理任意词表 logits 的通用模型不能直接套用这些假设。

### 2　把 10,240 行放在合适的位置

模型有 40 层，每层 256 个路由专家。通过固定热度表把各层专家排成一个全局序列。前 `g` 行放 GPU，低内存模式再把后续 `w` 行放入锁页区，剩余行从文件取得。排序只改变放置位置，每次路由仍按模型的选择执行。

| 部分 | 字节或尺寸 | 不变量 |
| --- | ---: | --- |
| gate 与 up 合并的权重 | 2,097,152 B | FP8 原始表示 |
| 对应逆尺度 | 512 B | 分块尺度 |
| down 权重 | 1,048,576 B | FP8 原始表示 |
| 对应逆尺度 | 256 B | 分块尺度 |
| 每行有效载荷 | 3,146,496 B | 四部分之和 |
| 文件行步长 | 3,149,824 B | 769 × 4,096，约 30.04 GiB 全库 |

文件位移使用 `rank × 3,149,824`。锁页区内部使用 `(rank − g) × 3,149,824`。两种基址不能混用。只读库记录排序摘要、分片标识和完整 SHA-256。多个档位共用同一个打包顺序。

### 3　让单帧计算少等 CPU

在 `full` 路径中，地址表只包含 GPU 张量地址和 CUDA 返回的主机设备别名。Triton `_gather8` 依照当前层 top-8 的顺序，把四类字段取到固定暂存区。主机映射和图的生命周期必须覆盖每次回放。

引擎使用一张主体图和一张输出图。有效前缀长度由设备侧路径处理，避免让 CPU 在每一层读回专家编号再组织拷贝。图回放依赖稳定的地址，不能序列化指针或跨会话重用设备地址。

早期实验中，常驻 2,141 行让某条短句的冷专家逻辑载荷从 32.821 降到 15.971 GiB。仅从这个变化无法推断整体速度。路由同步、图调度、预填充和 Codec 仍会消耗时间。首页倍率来自完整请求实测。

### 4　复用角色提示，仍然重新生成台词

预填充维持每块 32 行。对同一层内重复的专家 ID 去重，再按索引恢复顺序。每次自回归完成后同步并释放预填充池，检查请求字节的变化和池容量，随后解码波形。

`plan_prefixes` 按角色比较实际的 11 列提示行。若有 `c` 行相同，可复用的边界为 `n = 32 × floor((c − 1) / 32)`，空前缀取零。原因是第 `n − 1` 行还依赖第 `n` 行的标签。

- 共用 32 行时，边界为 0。共用 33 行时可缓存 32 行。共用 97 行时可缓存 96 行。
- 快照绑定提示前 `n + 1` 行、角色文本与码、计划、采样、设备、权重、代码、配置和分词器身份。
- 恢复时写回原来的 46 个 KV 缓冲和 60 个线性状态。首次封存和磁盘载入做完整核验，内存命中可用 `--strict-hits` 再算摘要。
- 保存的是提示状态。新句仍使用自己的种子采样。改变角色或跨越分块边界时，先重新规划。

### 5　内存不够时改用分段图

模式 A 和 B2 通过同一个 64 行锁页搬运窗提供冷专家。A 让操作系统管理文件缓存。B2 通过 Windows 无缓冲读取和进程内有界 LRU 取得数据，设备自身仍可能带缓存。B2 的预算包含锁页行和 LRU，搬运窗另算。

每个解码步有 40 个路由边界。CPU 在边界上按 GPU、锁页区和文件分派所需行。为此主体拆为 41 段，按固定顺序共用图池，输出图独立。内存占用更可控，代价是同步与磁盘等待。应用请求读量含重复访问，不能直接用作 SSD 物理读取量。

Windows 下还要分开报告进程提交、锁页注册量和整机提交增量。`进程提交峰值 + 注册量` 只适合估算占用，后台活动和驱动回收都会影响整机实测。

### 6　拆开参考音编码和波形解码

新角色的参考音由独立 CUDA 进程用完整 Codec 编码，完成后退出。主进程通过 `meta` 路径构造仅供解码的模块，跳过 3 GiB 掩码和 911,659,520 字节的编码专用部分。

完整 Codec 占 4,912,776,712 字节，常驻解码器占 779,891,720 字节，相差约 3.85 GiB。引擎检查保留张量的摘要和实际请求字节。核对波形时固定冷热顺序，以 float32 的位模式逐点比较。

### 8 GiB 的额外取舍

`w8g128_all` 对 328 个非路由专家矩阵使用 128 列分组的对称 INT8 码及 FP16 尺度。路由专家继续使用 FP8。Triton 内核对单行和多行分别计算，在分块内恢复 BF16 值，避免持有整张反量化权重和额外通用矩阵乘工作区。输出张量和其他计算缓冲仍占用显存。

这一路径有损。它与自身 W8 归档的逐位复现只能说明实现一致。与 FP8 的听感比较需看[独立的质量与失败记录](limits.md)。

## 04 · 命令与资源规划

入口是 `study.engine_v2`。`run.ps1` 切换到引擎根目录，使用本机 `.venv` 和 `-E -s -B -X utf8 -u` 启动模块。保留断言，不要加 `-O`。相对参数路径以引擎根目录为基准，JSON 内的角色目录另按 JSON 所在位置解析。

### 四个子命令

| 命令 | 参数 | 作用与副作用 |
| --- | --- | --- |
| `plan` | `--free-vram V --available-ram R --commit-headroom C` | 只计算，输出 JSON，无 CUDA |
| `prepare` | `CACHE` | 在 `runs/` 内建立或验证 FP8 库和 W8 数据 |
| `encode` | `WAV OUTPUT` | 同卡独立进程，写入新目录中的 `codes.npy` 与 `reference.json` |
| `batch` | `INPUT OUTPUT --cache CACHE` | 选择计划，执行单会话，按顺序写请求结果 |

`plan` 和 `batch` 共用下表中的选项。只有 `batch` 支持额外的 `--strict-hits`，用于严格核验快照命中。`--free-vram`、`--available-ram` 和 `--commit-headroom` 只用于 `plan`。

| 参数 | 默认 | 约束 |
| --- | --- | --- |
| `--target` | 自动 | 24、16、12 或 8。固定预设后仍检查余量 |
| `--mode` | `auto` | `full`、`A`、`B2` 或 `auto`，区分大小写 |
| `--gpu-slots` | 由档位决定 | 非负整数，按全局排名分配 |
| `--warm-slots` | 根据模式试选 | 非负整数，与 GPU 行合计不超过 10,240 |
| `--cache-gib` | 0 | 仅 B2 需要正整数，其余模式为 0 |

### 自动选择的顺序

| 目标 GiB | GPU 默认行 | 精度 | 低内存候选锁页行 |
| ---: | ---: | --- | --- |
| 24 | 2,141 | FP8 | 1,792 → 1,536 |
| 16 | 1,458 | FP8 | 1,792 → 1,536 |
| 12 | 776 | FP8 | 1,792 → 1,536 |
| 8 | 0 | W8 有损 | 3,072 → 2,048 |

1. 未指定目标时，从高到低尝试。若也没有指定 GPU 行数，空闲显存少于 `目标 − 1 GiB` 时先跳过该档。
2. `auto` 在每档先试 `full`，再试 A。显式提供 `warm_slots` 时自动模式只试 A。B2 需要明确选择。
3. 三个资源门槛必须同时满足。无可行方案时抛出 `MemoryError`。若选中 W8，界面应明确提示有损，并在交付前检查音质。
4. 实际会话使用 `min(设备空闲显存, DXGI 本地预算 − 进程本地用量)` 及实时可用内存和整机提交余量重新检查。后台占用变化可能导致预先可行的计划被拒绝。

**目标档是放置策略。** `--target 12` 本身不会调用显存分配器硬限，也不会创建 Windows Job。正式测量额外用独立运行器施加两项约束。

### 门槛公式

CLI 使用整数 GiB，Python 传入字节。`Plan.to_dict()` 中带 `_guard` 的容量和 `cache_budget` 均为字节。下列符号与 `study/engine_v2/plan.py` 一致，所有计算均为整数。

```text
G = 2^30       M = 2^20
E = 3,146,496  S = 3,149,824
g = gpu_slots  w = warm_slots
B = cache_budget
vram_guard = (7040 if W8 else 9728) * M + g * E

full
  ram_guard    = (10240 - g) * E + 12 * G
  commit_guard = (10240 - g) * E + 26 * G

A / B2
  footprint    = (B if B2 else w * S) + 64 * S
  ram_guard    = footprint + 8 * G
  commit_guard = footprint + (13 if W8 else 15) * G + g * E
  lru_slots    = floor(B / S) - w       [B2]
```

B2 需要 `1 ≤ lru_slots ≤ 10240 − g − w`。预算太小装不下非空 LRU，太大则超过可用冷行。全锁页模式的 `warm_slots` 和 `cache_budget` 必须为零。

这些门槛用于决定是否放行，不能与运行过程中采到的显存峰值、整机提交增量或物理主存需求互换。个人电脑若只有卡的标称容量，还需要减去驱动和其他程序占用。

### 固定已测排布

下列命令只检查计划。传入的是示例可用值，适合核验行数与模式。执行批量任务时保留 `--target` 及其后的选项，再提供请求文件、新输出路径和缓存路径。

```powershell
.\run.ps1 study.engine_v2 plan --free-vram 24 --available-ram 64 --commit-headroom 64 --target 24 --mode full
.\run.ps1 study.engine_v2 plan --free-vram 16 --available-ram 64 --commit-headroom 64 --target 16 --mode full
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26 --target 12 --mode A --warm-slots 1536
.\run.ps1 study.engine_v2 plan --free-vram 12 --available-ram 24 --commit-headroom 26 --target 12 --mode B2 --warm-slots 1536 --cache-gib 8
.\run.ps1 study.engine_v2 plan --free-vram 8 --available-ram 24 --commit-headroom 26 --target 8 --mode A --warm-slots 3072
.\run.ps1 study.engine_v2 plan --free-vram 8 --available-ram 24 --commit-headroom 26 --target 8 --mode B2 --warm-slots 3072 --cache-gib 12
```

12 GiB、24 GiB 可用内存、26 GiB 提交余量的默认计算选 A 和 1,792 行。固定 1,536 行后，估算内存门槛从 14,436,007,936 降至 13,629,652,992 字节。两种配置都可能满足放行条件，性能数据仍要按各自配置读取。

## 05 · 会话与数据契约

**一个专用进程、一个活动会话、同一线程和同一 CUDA 流。** 会话会临时替换上游进程内调度函数，图和缓冲区由当前会话拥有。上层并发请求应放入队列，在同一工作线程内串行消费。禁止跨线程复用活动对象。

### 请求格式

[无参考示例](../examples/requests.json) 与[带角色示例](../examples/with-reference.json) 对应同一个批量命令。文件用 UTF-8 无 BOM 保存，顶层为对象。

| 字段 | 类型 | 约定 |
| --- | --- | --- |
| `requests` | 非空数组 | 保留请求顺序 |
| `requests[].text` | 字符串 | 至少一个非空白字符 |
| `requests[].seed` | 整数 | 每句单独设定，示例使用小的正整数 |
| `requests[].role` | 可选字符串 | 必须对应一个已提供的角色。无参考时省略 |
| `references` | 可选映射 | 角色名到参考目录和原文 |
| `references.A.directory` | 字符串 | 相对于本请求 JSON 的路径 |
| `references.A.transcript` | 非空字符串 | 与实际录音逐字一致，由使用者核对 |

参考导入产生 `codes.npy`，类型 `int64`，形状 `[10, F]`。编码值范围为 0 至 4,095。`reference.json` 记录设备、版本、采样与摘要。加载时校验同卡身份、Codec 与码文件。CPU 参考编码、未经校验的数组元组均不属于会话输入。

图容量 512 行，保留 192 行用于生成，因此提示必须在 1 至 320 行之间。提示包括参考音和其他条件，行数不能从中文字数直接推算。采样固定为 `temperature=0.7`、`top_p=0.7`、`top_k=30`、`prefill_chunk_size=32`。

### 最小 Python 工作进程

将 [session_demo.py](../examples/session_demo.py) 放在已配置的引擎根目录，按实际可用资源选择计划，在新的独立进程中运行。该示例使用 GPU，只打印结果，不导出文件。无参考角色时两句走 `stock`。

```python
from pathlib import Path
import numpy as np
from study.engine_v2.meter import Meter
from study.engine_v2.session import Session, choose

cases = [
    {"text": "雨声小了。", "seed": 1214},
    {"text": "下一班车还有两分钟。", "seed": 1215},
]
with Meter() as meter:
    selected = choose(meter, target=12, mode="A", warm_slots=1536)
    with Session(selected, Path("runs/cache"), meter=meter) as engine:
        engine.plan_prefixes(cases)
        for i, case in enumerate(cases):
            row, codes, pcm = engine.generate(case, label=f"line_{i:04d}")
            if row["finish"] != "eos":
                raise RuntimeError(f"Review line {i}")
            assert codes.dtype == np.int64 and codes.shape[1] == 11
            assert pcm.dtype == np.float32 and pcm.shape == (len(codes) * 2048,)
            assert np.isfinite(pcm).all()
            print(i, len(codes), len(pcm) / 44100, row["request_ms"])
```

`generate` 返回逐句记录、整数码和波形。批量入口另外把 `name`、`frames` 和 `sample_rate` 添加到 JSON。`Session.waveform(frames)` 接受 1 至 192 行的 CPU int64 码，返回 PCM 与解码毫秒数，可用于固定码的回归检查。

### 参考与快照

先运行 `encode` 并等子进程退出，再调用 `load_reference(directory, transcript)`。构造 `Session` 时传入 `refs={"A": ref}`，在请求中写 `"role": "A"`。如果输入来自既有引擎生成记录，`generated_references(run, roles)` 还会核对版本、提示和自然停止记录。

在生成前对整批调用 `plan_prefixes(cases)`。返回每个角色可复用的实际行数。`generate(..., kind="auto")` 按边界和会话内状态选择下列路径。

| kind | 条件 | 行为 |
| --- | --- | --- |
| `stock` | 没有可用边界，或显式要求 | 用完整提示生成 |
| `build` | 正边界、角色尚无快照 | 生成并记录共同前缀 |
| `hit` | 角色已有匹配快照 | 原位恢复后生成剩余内容 |

`save_snapshot(role, path)` 仅写新 `.safetensors` 文件，返回外部记录。将记录单独保存在可信位置。新会话先按同样条件规划，再以 `load_snapshot(case, path, record)` 恢复。文件名、字节数、摘要、前缀或设备身份不符时拒绝载入。角色名相同不足以判定可用。

### 输出检查

| 文件 | 检查要点 |
| --- | --- |
| `request_0000_codes.npy` | `int64 [F, 11]`，首列为语义，后十列为声学码 |
| `request_0000_pcm.npy` | 单声道 `float32 [2048 × F]`，44,100 Hz，全部有限 |
| `report.json` | `session`、`outputs` 与 `meter`，每句核对 `finish` 和 `frames` |
| `meter.json` | 设备信息、采样列、阶段标记与周期记录 |

字节级比较先检查 dtype、形状和顺序，再比 `codes.tobytes()` 与 `pcm.view(np.uint32)`。用声学码的 `[10, F]` 参考格式替代生成结果的 `[F, 11]` 会丢掉首列信息。普通浮点近似比较无法证明位模式相同。

`request_ms` 覆盖构造提示、自回归、清理和解码。`prompt_ms`、`ar_ms`、`trim_ms` 和 `wave_ms` 为其分项。`finish="eos"` 表明正常停止，`"length"` 表明触顶。正常停止仍需人工核对内容。进程异常时保留已生成文件和日志，以完整报告和退出状态共同判断是否成功。

## 06 · 四档性能与复核方法

**一台机器，四种容量约束。** 所有档位都来自 Windows 11、Ryzen 7 7800X3D、127.11 GiB 主存和 RTX 5090，功耗上限 475 W。CPU 推理线程数为 8。M2 于 2026 年 12 月 24 日完成。没有测未限额的 32 GiB 档。

[逐句时间](../data/utterances.csv) · [完整汇总表](../data/summary.csv) · [机器可读结果](../data/benchmarks.json) · [公开复核脚本](../tools/verify.py)

### 同样 18 句，实际等多久

采用本机 Drama 3 原始检查点、冻结的 Fish Speech 快照、Nebuluss Windows FP8 暂存池和完整 Codec 作为基线。暂存池明确排除 CUDA Graph 和并发请求。两条路径都用 32 行分块、同一套角色参考码、提示和种子。按预登记，从通过限制且输出逐位相同的基线中选择较快者。

| 档 GiB | 基线秒 | 引擎秒 | 音频秒 | 合并 RTF | 加速 | 精度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 266.37 | 36.01 | 59.54 | 0.605 | 7.40× | FP8 |
| 16 | 310.05 | 44.10 | 59.54 | 0.741 | 7.03× | FP8 |
| 12 | 触及提交上限 | 142.75 | 59.54 | 2.398 | — | FP8 |
| 8 | 触及提交上限 | 111.47 | 54.01 | 2.064 | — | 有损 W8 |

时间取两轮均值。RTF 为两轮总等待除以总音频时长。倍率为两轮基线总等待除以引擎总等待。只对同限、同码、同波形的成对结果计算倍率。8 GiB 的输出时长与精度已经变化，直接拿它与 12 GiB 的原始秒数排序会误导。

### 启动、批量与逐句交互

| 档 GiB | 批量纯处理 | 含一次切换 | 逐句常驻 | 引擎 | 含切换比 | 逐句比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 266.37 | 271.87 | 301.69 | 36.01 | 7.55× | 8.38× |
| 16 | 310.05 | 315.81 | 342.88 | 44.10 | 7.16× | 7.77× |

原版批量模式先生成所有码，再卸载模型、载入完整 Codec 并逐句解码。纯处理口径不计切换，另列含一次实测切换。逐句常驻同时保留模型和 Codec。引擎的每句计时包含提示构造、前缀恢复、自回归、清理和取得同步 PCM，排除模型载入、角色前缀建立、参考录入、结果核对、写文件和播放。

| 档与路径 | 进程就绪秒 | 启动到首个 PCM | 单句中位数 | 最慢一句 |
| --- | ---: | ---: | ---: | ---: |
| 24 · 基线 | 27.59 | 40.07 | 16.05 | 38.47 |
| 24 · 引擎 | 31.08 | 33.78 | 1.88 | 4.19 |
| 16 · 基线 | 28.24 | 43.19 | 17.95 | 44.61 |
| 16 · 引擎 | 31.26 | 34.32 | 2.28 | 5.87 |
| 12 · 引擎 | 17.48 | 27.64 | 7.53 | 17.99 |
| 8 · 引擎 | 21.79 | 29.52 | 5.82 | 10.16 |

首句为 S4A。启动起点是工作进程放行，包含框架导入和模型装载。父进程已顺读必要文件，参考码已存在。单句中位数为两轮各自中位数的均值。最慢一句取两轮最大值。没有测首个音频包。

### 两轮的差异与磁盘成本

| 配置 | 正序秒 | 倒序秒 | 差值 | 均值 | 请求读 GiB | Job 峰 | 整机增量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b24l20c32p | 265.37 | 267.37 | 2.00 | 266.37 | — | 53.74 | 49.26 |
| e24 | 35.91 | 36.11 | 0.21 | 36.01 | — | 44.51 | 45.71 |
| b16l10c32p | 296.29 | 323.80 | 27.51 | 310.05 | — | 54.36 | 54.62 |
| e16 | 39.03 | 49.18 | 10.16 | 44.10 | — | 44.16 | 44.36 |
| e12 | 134.38 | 151.12 | 16.74 | 142.75 | 651.2 | 15.55 | 23.12 |
| d12 | 196.18 | 184.68 | -11.50 | 190.43 | 409.3 | 19.03 | 25.11 |
| e8 | 112.50 | 110.45 | -2.05 | 111.47 | 484.1 | 11.11 | 20.37 |
| d8 | 171.38 | 158.91 | -12.48 | 165.14 | 337.3 | 14.12 | 23.29 |

第一轮从 24 到 8 GiB，第二轮配置顺序完全反过来，台词顺序不变。16 GiB 纯处理的逐轮比为 7.59× 与 6.58×。仅两轮无法给出置信区间或分离后台负载的贡献。

e12 / e8 使用系统缓存 A。d12 / d8 是相同锁页行数的 B2，预算为 8 / 12 GiB。12 GiB 另做 2,048 行的 A 与 9 GiB B2 单轮对照，分别为 135.48 和 171.51 秒。各组分开统计。请求读量含重复读。

### 显存与主存要分开看

| 配置 | 本地显存 | 非本地 | 工作集 | 进程提交 | 整机提交增量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| e24 | 14.373 | 23.817 | 27.834 | 44.510 | 45.708 |
| e16 | 12.381 | 25.818 | 29.855 | 44.159 | 44.363 |
| e12 | 10.387 | 4.840 | 8.931 | 15.547 | 23.124 |
| e8 | 6.002 | 9.346 | 13.404 | 11.114 | 20.365 |

单位 GiB。峰值分列，两轮取较高值。进程启动后、模型加载前设置并回读 PyTorch 分配器比例，分子为目标档 × 2³⁰，分母为 cudaMemGetInfo 总字节。再独立检查两套进程内 DXGI 采样的较高本地峰值，包括加载、192 帧压力波与回收。

四档留出段非本地波动均为 0 MiB。主动注册量和释放量逐档相符，非本地峰值还包含框架锁页区。10 ms 是采样目标，原生采样器在引擎含复测组最长间隔 580.12 ms，全部正式及补充组最长 1,360.24 ms。无法排除间隔内的瞬时迁移。

24 / 16 GiB 使用 64 GiB 进程提交限制，12 / 8 GiB 使用 20 GiB。后两档各两次基线均触发 Job 事件 9，12 GiB 以 0xC0000005 退出，8 GiB 捕获异常后返回 42。12 GiB A 组整机提交增量 23.12 / 20.35 GiB，额外复测 20.07 GiB。没有扣减背景漂移，不能判定稳定守住约 20.6 GiB。

### 为何同时公布原版默认分块

| 档 | 块长 | 提交限额 | 轮数 | 等待秒 | 成音秒 | 同码句 | 进程提交 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 128 | 64.0 | 1 | 222.15 | 51.18 | 0/18 | 53.74 |
| 16 | 128 | 64.0 | 1 | 245.27 | 51.18 | 0/18 | 54.36 |
| 12 | 128 | 不限 | 1 | 249.32 | 51.18 | 0/18 | 54.73 |
| 12 | 32 | 不限 | 2 | 339.89 | 59.54 | 36/36 | 54.73 |
| 8 | 16 | 不限 | 1 | 326.72 | 51.18 | 0/18 | 54.98 |
| 8 | 8 | 不限 | 2 | 422.78 | 66.22 | 0/36 | 54.99 |

默认 128 行的三档彼此输出一致，但相对 32 行参照没有一句同码。8 GiB 的 16 行输出恰好也是 51.18 秒，逐句比较与 128 行组仍完全不同。8 行的 S4C 两次触顶。输出时长相同不能代替逐位检查。

### 怎样复核

完整证据含 26 个探测与排除项，以及 33 个正式和补充进程。最初的预览脚本未在逐句分支保留第二句生成码，导致索引异常。受影响的三项独立保留，修复测量器后按统一版本重新执行正式序列。漂移和采样间隔复查均未替换主轮。

每个正式进程按固定顺序执行 27 项，第 8 至 25 项为 S4A 至 S9C 的 18 句。原始核验把 24 / 16 GiB 两种原版与引擎、12 GiB 不限主机原版与引擎逐轮配对，共 10 组、180 个配对实例、26,255,360 个 float32 采样点。生成码、停止原因与波形全部一致。原始样本不随本页分发。

下载完整静态包后，在包根目录用 Python 3.10 或更新版本运行下面的脚本。它检查发布清单与表间算术关系，不运行模型。

```powershell
python -B .\tools\verify.py
```

持有原始实验目录、对应虚拟环境和模型的审阅者，还可在当时的实验根目录运行以下命令。精简引擎和公开资料不包含完整 runs 树。迁移后需核对环境与文件标识，原始通过记录不代表每个副本都已复验。

```powershell
.\run.ps1 runs.m2release_20261224_153259.check --verify
.\run.ps1 lab.fingerprint phase1
```

M2 evidence.json · SHA-256

```text
f05b3fcd42bc96fc2be4f1304de18578b1704deb53eb42191cf5d52a9f001550
```

## 07 · 质量边界与排错

最重要的区分是**这次运行能否完成**、**输出是否相同**以及**人听起来是否合适**。三项分别需要运行记录、原始码与波形比较、人工听评。

### 8 GiB 档怎样判断质量

8 GiB 的 `lossy_w8g128_approved_blind` 明确表示有损。它在本次两轮主档的 36 个留出实例上与自身 W8 归档一致。相对于 FP8，输出时长从 59.54 秒变成 54.01 秒，不能据此认定音质等同。

| 检查 | 结果 | 适用范围 |
| --- | --- | --- |
| 客观双筛 | 20 例 × 5 个种子，100 条正常结束，两套筛查均通过 | 已定义的自动筛查 |
| 人工盲听 | 一人六对，W8 胜 3、平 2、负 1 | 本次听者和样本 |
| 独立控制句 S1C | W8 有 2/5 种子触及 192 帧，FP8 为 0/5 | 句尾近静音风险，未纳入上两项 |
| 本轮回归 | 种子 2200 下，8 GiB 建立 S1C 前缀时再次触顶 | 控制步骤，未混入 18 句留出集 |

### 100 条样本里看到了什么

计分集由 18 句主集、1 句编辑样本和 S2C 各取 5 个种子组成。W8 的 100 条都正常停止。V1 有 47 条配对距离提醒，另有 1 条停止方式变化，来自原精度触顶而 W8 正常停止的 S2C。提醒项需要复查，两套规则均无否决项。对 18 句主集各取 30 项特征的五种子中位距离，共计 540 项，均未超过各自参考分布的第 95 百分位。声学特征只能辅助筛查，听感需要单独评估。

### 为什么仍要单列 S1C

这句话因为先观察到异常才被选作专项对照。两个触顶种子 2200 和 10103 的低能量尾段分别持续 **6.46 秒**和 **6.11 秒**。原精度同种子都正常结束。2/5 描述同一句话的五次对照，不能据此估算任意台词的失败率。

尾段测量以 20 ms RMS 窗、10 ms 步长计算，活动阈值取 −65 dBFS 和最高窗电平减去 38 dB 二者的较高值。详见[五组帧数、停止原因与尾段时长](../data/quality.json)。

生产素材应逐句检查停顿、漏读、尾音和角色一致性。若触顶，保留原始输出，按自然语义切句后另跑。自动裁掉尾段可能掩盖截断。需要原精度时优先评估 12 GiB 以上 FP8 路径。

### 实测过的弯路

**只增加显存常驻行。** 早期固定短句从 0 到 2,141 行，冷专家逻辑载荷减少 51.34%，但仍需要冷专家的层调用只从 1,400 次降至 1,388 次。传输量与主机调度次数应分开测量。这个早期实验与 M2 的 18 句口径不同。

**尽量多放一整层。** 原版 24 GiB 分阶段 21 层、逐句 13 层以及 16 GiB 分阶段 11 层均在边界试验中越过本地显存目标。正式使用 20、12 和 10 层。16 GiB 逐句两层只留 24 MiB 本地余量。在另一台机器上先用短请求核对峰值。

**只看分配器。** 原版 8 GiB 取消主机限制、尝试 32 行分块时，本地峰达到约 8.29 GiB。降为 16 行后能跑完，但进程提交仍接近 55 GiB。分配器只管部分内存，段预算和进程提交也要观测。

**把不同分块当成同一个任务。** 24 GiB 默认 128 行用时 222.15 秒，快于 32 行的 266.37 秒，但输出只剩 51.18 秒且 18 句码全部改变。把不同输出直接相除会混入生成长度差异。

**把无缓冲读当成固定性能下限。** A 受系统文件缓存影响，B2 受设备缓存、读延迟和 LRU 命中率影响。12 GiB 下，B2 的应用请求读量低于 A，但完成同一批台词仍多花约 47.68 秒。两者只是这里实际测到的工作点。

### 先按症状定位

| 现象 | 首先检查 | 可行处理 |
| --- | --- | --- |
| `Insufficient free VRAM` 或 `MemoryError` | 空闲显存、可用物理内存、提交余量 | 重新读取实时数字，去掉手动行数或选择更低档，确认 W8 是否可接受 |
| 原版加载中断 | Job 事件、退出码、进程峰值 | 事件 9 表示触及进程提交限制，不能直接归咎显存 |
| `Invalid cold manifest` | 原始权重和冷库是否被搬动、替换 | 保留旧数据，使用新目录执行 `prepare` |
| `Prompt exceeds graph capacity` | 实际提示行，含参考音与文本 | 缩短参考音或拆句，按新提示重新规划 |
| `Wrong prefix state` | 角色、边界及是否已建立快照 | 回到新会话，先对整批调用 `plan_prefixes` |
| `Use the owning stream` | 线程、CUDA 流与会话生命周期 | 单工作线程串行处理，保持原 CUDA 流 |
| `Reference identity or digest` | 同卡设备、Codec、参考原文与码文件 | 核实来源，必要时用授权原音在同设备重新编码 |
| `finish = length` | 帧数、尾音和实际内容 | 保留现场，拆短后复查 |
| 新目录报错 | 目标是否已存在，父目录是否有效 | 在 `runs/` 内新建唯一输出名，避免重用旧结果 |

### 12 GiB 是否适合 32 GB 电脑

进程通过 20 GiB 提交限制，只证明该进程在指定条件下能够完成。12 GiB A 组整机提交一轮增加 23.12 GiB，B2 达 25.11 GiB。8 GiB B2 达 23.29 GiB。系统、桌面、文件缓存和其他应用都需要空间。物理 32 GB 主机仍需记录可用内存低点、提交峰、分页和真实等待。

[查看完整比较与采样限制](measurements.md) · [返回配置助手](../plan.html)

## 08 · Agent 接入与验收索引

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md) · [Agent 索引](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/llms.txt)

优先读取 [benchmarks.json](../data/benchmarks.json)，格式标识 `drama3.m2.public.1`。若任务只涉及性能解释、配置选择或数据复核，无需加载模型。

### 按问题找入口

| 要解决的问题 | 第一入口 | 适用范围 |
| --- | --- | --- |
| 目标硬件能否放行 | [参数与规划](reference.md) | 整数 GiB 输入与字节级门槛 |
| 如何跑一批请求 | [快速上手](start.md) | Windows、本机已配置引擎 |
| 如何管理 Session | [会话契约](api.md) | 进程、线程、流与参考文件 |
| 如何解释时间与显存 | [基准说明](measurements.md) | 固定环境、固定种子、配对比较 |
| 如何判断有损风险 | [已知边界](limits.md) | 盲听和控制样本 |
| 允许发布什么 | [版本与出处](sources.md) | 需单独审阅上游条款 |

### 结构化数据约定

- `tiers["24"|"16"|"12"|"8"]` 记录主引擎、基线键、倍率和节省秒数。`speed = null` 表示无同限倍率，禁止用 0、无穷大或不限主机结果替换。
- `profiles` 有 20 个配置。`held_s` 和 `audio_s` 为每轮 18 句总和的均值，`waits` 为原始各轮秒数。`local_gib`、`nonlocal_peak_gib`、`commit_gib`、`delta_gib` 分别为本地、非本地、进程提交和整机提交增量峰值。失败进程中的峰值只到中断时为止。
- `status` 为 `PASS`、`JOB_LIMIT` 或 `UNCAPPED_HOST`。主表的两个低档失败基线分别为 `b12l4c32` 和 `b8l0c8p`。`b12l4c32u` 只用于质量核对和瓶颈诊断。
- `utterance_ids` 为顺序固定的 18 个句子编号。`utterances[profile][i]` 按 `utterance_fields` 排列，依次为两轮毫秒数和每轮采样点数。覆盖 11 个双轮配置，共 198 行。单轮诊断与失败配置不在逐句表内。
- `pairs` 记录 10 组直接比较的统计，合计 180 个句子实例。`codes` 和 `pcm` 与各配置的归档参照比较，W8 参照为自身旧档案。
- [summary.csv](../data/summary.csv) 为原始发布表，带 UTF-8 BOM。`engine_speedup` 在可配对的**基线行**。读取时可用 `encoding="utf-8-sig"`。
- [utterances.csv](../data/utterances.csv) 为长表。`mean_wait_s = (round_1_ms + round_2_ms) / 2000`，`audio_s = samples_per_round / 44100`。
- [quality.json](../data/quality.json) 分开记录 W8 自动筛查、单人盲听和额外 S1C 对照，结构版本为 `drama3.quality.public.1`。

### 最小复核

在静态包根目录执行以下命令。Python 3.10+，只用标准库。

```powershell
python -B .\tools\verify.py
```

预期输出含 `PUBLIC_DATA_OK` 和证据摘要。此命令验证清单内的发布文件、配对计数与数值关系。无法从汇总数据还原音频或重新证明原始波形相同。需要外部固定的包摘要才能验证包的来源。

### 冻结引擎代码地图

以下路径以已安装的本地引擎为根。公开文档包不包含模型加载代码。

| 位置 | 关注点 |
| --- | --- |
| `lab/env.py`、`lab/plan.py` | 环境固定、检查点与字节常量 |
| `lab/compact.py`、`lab/bench.py` | 候选投影、嵌入、采样、提示 |
| `study/mapped.py`、`study/graphs.py` | 主机映射、设备地址表、图回放 |
| `study/engine_v2/__main__.py`、`plan.py` | CLI 和资源判定 |
| `layout.py`、`cache.py`、`storage.py` | 排名、只读打包、锁页区和 B2 |
| `loader.py`、`quant.py`、`linear.py` | 安装权重、W8 校验与计算 |
| `router.py`、`segments.py`、`prefill.py` | 专家选择、分段图、预填充池 |
| `reference.py`、`prefix.py`、`codec.py` | 角色来源、快照和波形 |
| `meter.py`、`session.py` | 资源采样与工作进程生命周期 |

表中省略目录的文件位于 `study/engine_v2/`。不要将 `lab.ui` 的实验配置器当作主推理入口。

### 程序化验收顺序

1. 检查运行目录和授权输入。计算计划并保留其完整 JSON。若目标要求 FP8，显式拒绝 `precision != "lossless_fp8"`。
2. 另起短进程导入新角色，等待其退出。单个工作进程拥有模型和同一卡上的 Session，串行处理。
3. 核对退出码、`report.json`、请求数、每句停止状态和采样点数。保留 `meter.json`。不要把已有输出文件视为本次任务成功的依据。
4. 比较性能时固定参考码、提示哈希、种子、分块与执行顺序。只在同限、输出匹配的组间报告速度倍率。
5. 不把默认 24 GiB 结果外推到 32 GiB 满显存或另一块显卡。不要把提交限额解释成物理内存限制。

[完整中文 Markdown](TECHNICAL_DEEP_DIVE.md) · [机器入口](../llms.txt)

## 09 · 来源、版本与发布范围

[GitHub](https://github.com/chenhaoni/Drama3-Hybrid) · [本地安装](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/docs/install.md) · [工作台 · REST · MCP](https://github.com/chenhaoni/Drama3-Hybrid/blob/main/studio_web/README.md)

**Built with Fish Audio**。这是独立的本地推理研究项目。Fish Audio 是上游模型和软件的提供者，本文的性能结论由本项目的测试产生。

### 上游来源

| 组件 | 本次使用的版本或位置 |
| --- | --- |
| [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) | `dd64a85cd82e9521f7202610ede97b367fc83946` |
| [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f) | `1ff3c3ed2f80d3106a83909dd25b83129c3d816f` |
| [Nebuluss Windows FP8 offload](https://github.com/Nebuluss/Drama-3/blob/713d9520b6d39df200cde08d31074dffa1ffdfab/runtime/fp8_offload.py) | `713d9520b6d39df200cde08d31074dffa1ffdfab` |
| 研究引擎 | `study.engine_v2`，冻结后在 M2 独立进程中测量 |
| 试验环境 | Windows 11 / Python 3.12.14 / PyTorch 2.8.0+cu129 / CUDA 12.9 / 驱动 617.14 |

M2 的基线由原始检查点、冻结的 Fish Speech 快照、第三方 Windows 暂存池和完整 Codec 组成。结论只适用于这套本地基线。其他后端、操作系统、驱动或官方在线服务的性能需要另行验证。

### 原始记录的指纹

以下为复核的索引值。核对静态发布包本身请用根目录 [SHA256SUMS](../SHA256SUMS) 与 [verify.py](../tools/verify.py)。

```text
M2 evidence.json
f05b3fcd42bc96fc2be4f1304de18578b1704deb53eb42191cf5d52a9f001550
M2 summary.csv
485d6f0d48ead5360f7818df768716129f54146420aace0bc7b84fbc4df708f7
M1 frozen.json
8dbf41224f249621742d0e3883277ae675744b64fc67f55b0855568c745288c1
FP8 experts.fp8
37594320abcad418b344787ca91de4d7df70e490cfa376d2ebf787112ab947d7
W8 codes + scales
5b1858a58c40dac11172ca066391ebcaf729417934596030ab18eb7e7a6a9f02
```

W8 值是按固定顺序汇总所有矩阵码和尺度摘要后得到的指纹。它不能用于直接校验单个 `.npz` 文件。FP8 值针对完整打包库。

### 包含与排除

公开资料包含说明页、资源计算器、汇总结果、归一化音量轮廓、示例请求和离线检查工具。无可播放的角色音频、私人参考音、声学码、模型权重、缓存、虚拟环境和原始试验目录。示例文本仅用于说明格式。

使用或分发上游材料前，请阅读对应版本的 [Drama 3 许可](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)、[Fish Speech 许可](https://github.com/fishaudio/fish-speech/blob/1ff3c3ed2f80d3106a83909dd25b83129c3d816f/LICENSE) 和 [Notice](../NOTICE.txt)。模型链接指向当前公开条款，实际使用时还需对照本地固定版本随附的协议。项目原创部分采用 MITNC-1.0，允许符合条件的使用者商用。第 2 条排除了 Anthropic 及其中定义的其他主体。再分发时请遵守第 1 条的声明和传递要求。Drama 3 权重与 Fish Speech 代码仍受 Fish Audio Community License v1.0 约束。商用须满足上游条件，提供其第 III 节定义的托管服务须另签书面协议。其他第三方材料和声音需另行核对授权。

请取得声音使用许可，明确合成内容的用途，避免上传私人角色和未经授权的录音。若要分发引擎、权重或服务，需要按实际分发内容重新核对许可、署名和改动说明。

[License](../LICENSE) · [Fish Audio Community License v1.0](../LICENSE-Fish-Audio.txt)

### 致谢与思路启发

感谢 [Strata](https://github.com/Niko1221/Strata/tree/296b59d2f73c8f04a805df29c2fa97655adace78) 团队。我们从它的专家调度方式得到启发，让常用专家优先驻留显存，其余专家按需从主机内存调入。

我们针对 Drama 3 的 FP8 语音模型独立实现了混合推理引擎和本地配音工作台。调研 CPU 推理路径时也参考了 [audio.cpp](https://github.com/0xShug0/audio.cpp/tree/d7d8dd26f5e9edd43098678ed2e7f88524ee58e5)。本项目的发布包未包含 Strata 或 audio.cpp 的源代码。

感谢 Fish Audio 提供 [Drama 3 模型](https://huggingface.co/fishaudio/drama-3/tree/dd64a85cd82e9521f7202610ede97b367fc83946) 和 [Fish Speech](https://github.com/fishaudio/fish-speech/tree/1ff3c3ed2f80d3106a83909dd25b83129c3d816f)。本地安装使用 [Nebuluss/Drama-3](https://github.com/Nebuluss/Drama-3/tree/713d9520b6d39df200cde08d31074dffa1ffdfab) 的 Windows FP8 卸载实现，并在隔离的 Fish Speech 副本中应用该项目的流式帧回调补丁。
