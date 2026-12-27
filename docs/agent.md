# Agent 接入与验收索引

[首次安装](install.md) · [工作台、REST 和 MCP](../studio_web/README.md) · [交互展示站](https://huggingface.co/spaces/Naonao257/Drama3-Hybrid)

从 [llms.txt](../llms.txt) 选择入口。工作台提供 `GET /api/agent/guide` 和 `POST /api/agent/synthesize`。逐句检查 `batch.items[].finish` 并试听。已有工作台时使用 [MCP 代理](../examples/mcp-proxy.json)，避免同时加载两个引擎。

优先读取 [benchmarks.json](../data/benchmarks.json)，格式标识 `drama3.m2.public.1`。若任务只涉及性能解释、配置选择或数据复核，无需加载模型。

## 按问题找入口

| 要解决的问题 | 第一入口 | 适用范围 |
| --- | --- | --- |
| 目标硬件能否放行 | [参数与规划](reference.md) | 整数 GiB 输入与字节级门槛 |
| 如何跑一批请求 | [快速上手](start.md) | Windows、本机已配置引擎 |
| 如何管理 Session | [会话契约](api.md) | 进程、线程、流与参考文件 |
| 如何解释时间与显存 | [基准说明](measurements.md) | 固定环境、固定种子、配对比较 |
| 如何判断有损风险 | [已知边界](limits.md) | 盲听和控制样本 |
| 允许发布什么 | [版本与出处](sources.md) | 需单独审阅上游条款 |

## 结构化数据约定

- `tiers["24"|"16"|"12"|"8"]` 记录主引擎、基线键、倍率和节省秒数。`speed = null` 表示无同限倍率，禁止用 0、无穷大或不限主机结果替换。
- `profiles` 有 20 个配置。`held_s` 和 `audio_s` 为每轮 18 句总和的均值，`waits` 为原始各轮秒数。`local_gib`、`nonlocal_peak_gib`、`commit_gib`、`delta_gib` 分别为本地、非本地、进程提交和整机提交增量峰值。失败进程中的峰值只到中断时为止。
- `status` 为 `PASS`、`JOB_LIMIT` 或 `UNCAPPED_HOST`。主表的两个低档失败基线分别为 `b12l4c32` 和 `b8l0c8p`。`b12l4c32u` 只用于质量核对和瓶颈诊断。
- `utterance_ids` 为顺序固定的 18 个句子编号。`utterances[profile][i]` 按 `utterance_fields` 排列，依次为两轮毫秒数和每轮采样点数。覆盖 11 个双轮配置，共 198 行。单轮诊断与失败配置不在逐句表内。
- `pairs` 记录 10 组直接比较的统计，合计 180 个句子实例。`codes` 和 `pcm` 与各配置的归档参照比较，W8 参照为自身旧档案。
- [summary.csv](../data/summary.csv) 为原始发布表，带 UTF-8 BOM。`engine_speedup` 在可配对的**基线行**。读取时可用 `encoding="utf-8-sig"`。
- [utterances.csv](../data/utterances.csv) 为长表。`mean_wait_s = (round_1_ms + round_2_ms) / 2000`，`audio_s = samples_per_round / 44100`。
- [quality.json](../data/quality.json) 分开记录 W8 自动筛查、单人盲听和额外 S1C 对照，结构版本为 `drama3.quality.public.1`。

## 最小复核

在本仓库根目录执行以下命令。Python 3.10+，只用标准库。

```powershell
python -B .\tools\verify.py
```

预期输出含 `PUBLIC_DATA_OK` 和证据摘要。此命令验证清单内的发布文件、配对计数与数值关系。无法从汇总数据还原音频或重新证明原始波形相同。需要外部固定的包摘要才能验证包的来源。

## 冻结引擎代码地图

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

## 程序化验收顺序

1. 检查运行目录和授权输入。计算计划并保留其完整 JSON。若目标要求 FP8，显式拒绝 `precision != "lossless_fp8"`。
2. 另起短进程导入新角色，等待其退出。单个工作进程拥有模型和同一卡上的 Session，串行处理。
3. 核对退出码、`report.json`、请求数、每句停止状态和采样点数。保留 `meter.json`。不要把已有输出文件视为本次任务成功的依据。
4. 比较性能时固定参考码、提示哈希、种子、分块与执行顺序。只在同限、输出匹配的组间报告速度倍率。
5. 不把默认 24 GiB 结果外推到 32 GiB 满显存或另一块显卡。不要把提交限额解释成物理内存限制。

[完整中文 Markdown](TECHNICAL_DEEP_DIVE.md) · [机器入口](../llms.txt)
