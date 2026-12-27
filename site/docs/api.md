# 会话与数据契约

**一个专用进程、一个活动会话、同一线程和同一 CUDA 流。** 会话会临时替换上游进程内调度函数，图和缓冲区由当前会话拥有。上层并发请求应放入队列，在同一工作线程内串行消费。禁止跨线程复用活动对象。

## 请求格式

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

## 最小 Python 工作进程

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

## 参考与快照

先运行 `encode` 并等子进程退出，再调用 `load_reference(directory, transcript)`。构造 `Session` 时传入 `refs={"A": ref}`，在请求中写 `"role": "A"`。如果输入来自既有引擎生成记录，`generated_references(run, roles)` 还会核对版本、提示和自然停止记录。

在生成前对整批调用 `plan_prefixes(cases)`。返回每个角色可复用的实际行数。`generate(..., kind="auto")` 按边界和会话内状态选择下列路径。

| kind | 条件 | 行为 |
| --- | --- | --- |
| `stock` | 没有可用边界，或显式要求 | 用完整提示生成 |
| `build` | 正边界、角色尚无快照 | 生成并记录共同前缀 |
| `hit` | 角色已有匹配快照 | 原位恢复后生成剩余内容 |

`save_snapshot(role, path)` 仅写新 `.safetensors` 文件，返回外部记录。将记录单独保存在可信位置。新会话先按同样条件规划，再以 `load_snapshot(case, path, record)` 恢复。文件名、字节数、摘要、前缀或设备身份不符时拒绝载入。角色名相同不足以判定可用。

## 输出检查

| 文件 | 检查要点 |
| --- | --- |
| `request_0000_codes.npy` | `int64 [F, 11]`，首列为语义，后十列为声学码 |
| `request_0000_pcm.npy` | 单声道 `float32 [2048 × F]`，44,100 Hz，全部有限 |
| `report.json` | `session`、`outputs` 与 `meter`，每句核对 `finish` 和 `frames` |
| `meter.json` | 设备信息、采样列、阶段标记与周期记录 |

字节级比较先检查 dtype、形状和顺序，再比 `codes.tobytes()` 与 `pcm.view(np.uint32)`。用声学码的 `[10, F]` 参考格式替代生成结果的 `[F, 11]` 会丢掉首列信息。普通浮点近似比较无法证明位模式相同。

`request_ms` 覆盖构造提示、自回归、清理和解码。`prompt_ms`、`ar_ms`、`trim_ms` 和 `wave_ms` 为其分项。`finish="eos"` 表明正常停止，`"length"` 表明触顶。正常停止仍需人工核对内容。进程异常时保留已生成文件和日志，以完整报告和退出状态共同判断是否成功。
