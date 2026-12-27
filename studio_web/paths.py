"""Safe path resolution, workspace confinement, and persisted user studio settings."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
LOCAL_DIR = ROOT / ".local"
SETTINGS_FILE = LOCAL_DIR / "studio_settings.json"
DEFAULT_CACHE_DIR = RUNS_DIR / "cache"
STUDIO_DIR = RUNS_DIR / "studio"
VOICES_DIR = STUDIO_DIR / "voices"
DEFAULT_OUTPUTS_DIR = STUDIO_DIR / "outputs"
OUTPUTS_DIR = DEFAULT_OUTPUTS_DIR
NOTICE_FILE = ROOT / "NOTICE"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Optional local technical docs directory (mounted read-only at /guide/ if present)
SHOWCASE_CANDIDATES = (
    ROOT / "site",
    ROOT / "docs" / "showcase",
)

# Protected engine/code directories that must never be used as user audio output folders
_FORBIDDEN_OUTPUT_DIRS = (
    (ROOT / "study").resolve(),
    (ROOT / "lab").resolve(),
    (ROOT / "studio_web").resolve(),
    (ROOT / "tests").resolve(),
    (ROOT / ".venv").resolve(),
    (ROOT / ".local").resolve(),
    (ROOT / "runs" / "cache").resolve(),
    (ROOT / "runs" / "studio" / "voices").resolve(),
)

_SAFE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def safe_id(value: str, label: str = "id") -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def confined_path(base: Path, *parts: str) -> Path:
    base_resolved = base.resolve()
    target = base_resolved.joinpath(*parts).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError("Path escapes allowed workspace directory")
    return target


def ensure_studio_dirs(studio_root: Path | None = None, output_dir: Path | None = None) -> dict[str, Path]:
    base = (studio_root or STUDIO_DIR).resolve()
    voices = base / "voices"
    outputs = (output_dir or (base / "outputs")).resolve()
    voices.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    return {"studio": base, "voices": voices, "outputs": outputs}


def validate_output_dir(raw_path: str | Path, *, create: bool = True) -> Path:
    """Validate and resolve a user-chosen absolute output directory and verify write access."""
    if not raw_path or not str(raw_path).strip():
        raise ValueError("Output directory path cannot be empty")
    text = str(raw_path).strip().strip('"').strip("'")
    p = Path(text)
    if not p.is_absolute():
        raise ValueError("Please enter a full absolute folder path (e.g. D:\\VoiceOutputs)")
    resolved = p.resolve()
    if resolved == resolved.anchor or str(resolved) == resolved.anchor:
        raise ValueError("Cannot use a drive root directly; choose a subfolder instead")
    for forbidden in _FORBIDDEN_OUTPUT_DIRS:
        if resolved == forbidden or resolved.is_relative_to(forbidden):
            raise ValueError(f"Cannot save outputs inside protected engine directory: {forbidden}")
    # Also protect the read-only checkpoint directory if configured
    try:
        from lab.env import CKPT
        ckpt_resolved = Path(CKPT).resolve()
        if resolved == ckpt_resolved or resolved.is_relative_to(ckpt_resolved):
            raise ValueError("Cannot save outputs inside the read-only model checkpoint directory")
    except ValueError:
        raise
    except Exception:
        pass

    if resolved.exists() and not resolved.is_dir():
        raise ValueError("Target path exists and is a file, not a directory")
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
        # Verify real write permission with an immediate probe file cleanup
        fd, probe_name = tempfile.mkstemp(prefix=".drama3_write_test_", dir=str(resolved))
        os.close(fd)
        Path(probe_name).unlink(missing_ok=True)
    return resolved


def load_studio_settings(settings_file: Path | None = None, default_outputs: Path | None = None) -> dict:
    sf = (settings_file or SETTINGS_FILE).resolve()
    fallback = (default_outputs or DEFAULT_OUTPUTS_DIR).resolve()
    out_dir = fallback
    if sf.is_file():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            saved = data.get("output_dir")
            if saved:
                out_dir = validate_output_dir(saved, create=True)
        except Exception:
            out_dir = fallback
    return {"output_dir": str(out_dir)}


def save_studio_settings(output_dir: str | Path, settings_file: Path | None = None) -> dict:
    resolved = validate_output_dir(output_dir, create=True)
    sf = (settings_file or SETTINGS_FILE).resolve()
    sf.parent.mkdir(parents=True, exist_ok=True)
    payload = {"output_dir": str(resolved)}
    sf.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def browse_folder_dialog(initial_dir: str | Path | None = None) -> str | None:
    """Open native Windows folder chooser in a short-lived tkinter child process."""
    init_str = str(initial_dir) if initial_dir and Path(initial_dir).is_dir() else str(DEFAULT_OUTPUTS_DIR)
    code = (
        "import json, sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "p = filedialog.askdirectory(initialdir=sys.argv[1], title='选择配音音频保存目录 / Select Output Folder'); "
        "r.destroy(); print(json.dumps({'path': p or None}, ensure_ascii=False))"
    )
    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-u", "-c", code, init_str],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    lines = (proc.stdout or "").strip().splitlines()
    if not lines:
        return None
    data = json.loads(lines[-1])
    return data.get("path") or None


def open_in_explorer(folder: Path) -> None:
    resolved = Path(folder).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {resolved}")
    os.startfile(str(resolved))


def cache_status(cache_dir: Path | None = None) -> dict:
    target = (cache_dir or DEFAULT_CACHE_DIR).resolve()
    fp8_file = target / "fp8" / "experts.fp8"
    fp8_manifest = target / "fp8" / "manifest.json"
    w8_dir = target / "w8g128_all"
    w8_manifest = w8_dir / "manifest.json"
    w8_npz = len(list(w8_dir.glob("*.npz"))) if w8_dir.is_dir() else 0
    fp8_ready = fp8_file.is_file() and fp8_manifest.is_file()
    w8_ready = w8_manifest.is_file() and w8_npz == 328
    return {
        "path": str(target),
        "exists": target.is_dir(),
        "fp8_ready": fp8_ready,
        "fp8_bytes": fp8_file.stat().st_size if fp8_file.is_file() else 0,
        "w8_ready": w8_ready,
        "w8_shards": w8_npz,
        "ready": fp8_ready and w8_ready,
    }


def detect_showcase_dir() -> Path | None:
    for candidate in SHOWCASE_CANDIDATES:
        resolved = candidate.resolve()
        if (resolved / "index.html").is_file():
            return resolved
    return None
