"""Use the same read-only physical GPU 0 probe in the panel and its worker."""

import math
import subprocess


def devices():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=name,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=5,
        text=True,
    )
    name, free_text, total_text = result.strip().rsplit(",", 2)
    free, total = float(free_text), float(total_text)
    if not name.strip() or not 0 <= free <= total or total <= 0 or not math.isfinite(total):
        raise ValueError("Invalid nvidia-smi memory report")
    return name.strip(), free / 1024, total / 1024
