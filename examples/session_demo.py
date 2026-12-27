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
