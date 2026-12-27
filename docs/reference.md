# 命令与资源规划

入口是 `study.engine_v2`。`run.ps1` 切换到引擎根目录，使用本机 `.venv` 和 `-E -s -B -X utf8 -u` 启动模块。保留断言，不要加 `-O`。相对参数路径以引擎根目录为基准，JSON 内的角色目录另按 JSON 所在位置解析。

## 四个子命令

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

## 自动选择的顺序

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

## 门槛公式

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

## 固定已测排布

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
