"""Pin public sources and verify the external model before publishing a local baseline."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
REF = LOCAL / "ref"
BASE = LOCAL / "baseline.json"
MANIFEST = ROOT / "tools" / "checkpoint.sha256"
REV = "dd64a85cd82e9521f7202610ede97b367fc83946"
FISH = "1ff3c3ed2f80d3106a83909dd25b83129c3d816f"
OFFLOAD = "713d9520b6d39df200cde08d31074dffa1ffdfab"
GENERATOR = Path("fish_speech/models/text2semantic/fish_omni/generate.py")
PUBLIC_FILES = {
    "runtime/fp8_offload.py": "eb56d1ea3a2f2994d0e2b8eaa07050223ae9a7f81c390fdf3dcff5b68900fa89",
    "runtime/streaming.patch": "7d21ab82f58718f4154f6793d8f103ba4916154faf22d533091b678e73c6c332",
    "NOTICE": "bb45358603ab524ba89bc87f8d92e663194aaa041d3738fa84a0078302bede1b",
    "LICENSE": "733a32442087acbda12ecafe8e71eb8ee5890c89b50ce7ac4ea3777faa3c823e",
}
BANK_SHA = "105030c32a06cf7021c2451bc2b6050fcee72281de7de5805651298cfc3f0f3c"
MANIFEST_SHA = "99708499be6e365150b8356129b862b3f2f0299d78e242d0b32c87d36ca61226"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    require(sha(MANIFEST) == MANIFEST_SHA, "Checkpoint manifest changed. Use the original checkout.")
    require(sha(ROOT / "results/pilot-hot.json") == BANK_SHA, "Expert order changed.")
    entries = {}
    for line in MANIFEST.read_text("utf-8").splitlines():
        expected, name = line.split("  ", 1)
        require(name == Path(name).name and name not in entries, "Invalid manifest path")
        entries[name] = expected
    require(len(entries) == 18, "Incorrect model file count")
    return entries


def verify_checkpoint(folder, entries):
    marker = folder / "revision.txt"
    if marker.is_file():
        require(marker.read_text("utf-8-sig").strip() == REV, "Checkpoint marker differs from the pinned revision")
    for number, (name, expected) in enumerate(entries.items(), 1):
        p = folder / name
        print(f"Model {number:02d}/{len(entries)}  {name}", flush=True)
        require(p.is_file(), f"Missing checkpoint file {name}")
        require(sha(p) == expected, f"Hash mismatch for {name}. Restore the pinned copy from {REV}.")


def fetch_checkpoint(entries):
    os.environ["HF_HOME"] = str(LOCAL / "cache/hf")
    os.environ["HF_XET_CACHE"] = str(LOCAL / "cache/hf/xet")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    target = LOCAL / "checkpoint"
    target.mkdir(exist_ok=True)
    require(not target.is_symlink() and target.resolve() == target, "Invalid managed checkpoint path")
    print("Downloading the pinned Fish Audio model into .local/checkpoint (about 42 GB).")
    snapshot_download(repo_id="fishaudio/drama-3", revision=REV, local_dir=target,
                      endpoint="https://huggingface.co", allow_patterns=list(entries),
                      max_workers=3, token=False)
    return target


def fetch_runtime_file(name, target):
    base = f"https://raw.githubusercontent.com/Nebuluss/Drama-3/{OFFLOAD}"
    with urllib.request.urlopen(f"{base}/{name}", timeout=90) as response:
        payload = response.read(2_000_000)
    require(hashlib.sha256(payload).hexdigest() == PUBLIC_FILES[name], f"Unexpected upstream bytes for {name}")
    target.write_bytes(payload)


def git(where, *args):
    return subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-C", str(where), *args],
        check=True, text=True, stdout=subprocess.PIPE,
    ).stdout.strip()


def reference_files(folder):
    return {
        str(f.relative_to(folder)): sha(f).upper()
        for f in sorted(folder.rglob("*")) if f.is_file() and "__pycache__" not in f.parts
    }


def stage_reference(work, checkpoint):
    checkout = work / "fish"
    checkout.mkdir()
    git(checkout, "init", "--quiet")
    git(checkout, "remote", "add", "origin", "https://github.com/fishaudio/fish-speech.git")
    git(checkout, "fetch", "--depth=1", "--no-tags", "--filter=blob:none", "origin", FISH)
    require(git(checkout, "rev-parse", "FETCH_HEAD") == FISH, "Unexpected Fish Speech revision")
    git(checkout, "checkout", FISH, "--", "fish_speech", "LICENSE", ".project-root")
    require(sha(checkout / "LICENSE") == PUBLIC_FILES["LICENSE"], "Unexpected Fish Speech license")
    require(sha(checkout / GENERATOR) == "a8c259951fc550af59dc9921b491ff4dea4c29c26be0a350204986371596e298",
            "Unexpected Fish Speech generator")
    ref = work / "ref"
    ref.mkdir()
    patch = work / "streaming.patch"
    fetch_runtime_file("runtime/streaming.patch", patch)
    git(checkout, "apply", "--check", str(patch))
    git(checkout, "apply", str(patch))
    require(sha(checkout / GENERATOR) == "325b249dd9be841e210fbea0e326cbdc99cf5b1463d20e88ca6d9c7c974199e4",
            "Unexpected frame callback patch result")
    shutil.copytree(checkout / "fish_speech", ref / "fish_speech")
    for name in (".project-root", "LICENSE"):
        shutil.copyfile(checkout / name, ref / name)
    fetch_runtime_file("runtime/fp8_offload.py", ref / "fp8_offload.py")
    fetch_runtime_file("NOTICE", ref / "NOTICE")
    fetch_runtime_file("LICENSE", ref / "LICENSE-offload")
    shutil.copyfile(MANIFEST, ref / "SHA256SUMS")
    shutil.copyfile(checkpoint / "LICENSE", ref / "LICENSE-weights")
    packages = sorted(f"{d.name}=={d.version}" for d in importlib.metadata.distributions())
    (ref / "packages.txt").write_bytes(("\n".join(packages) + "\n").encode())
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Existing pinned snapshot. Reads and verifies all 18 files.")
    args = parser.parse_args()
    require(os.name == "nt" and sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32, "Use Windows x64 Python 3.12")
    require(Path(sys.prefix).samefile(ROOT / ".venv"), "Run bootstrap.ps1 in this checkout.")
    require((LOCAL / "drama3-public-setup-v1").is_file(), "Missing bootstrap marker")
    require(LOCAL.resolve() == LOCAL, "The installation directory must be local to this checkout")
    for name in ("torch", "torchaudio", "triton-windows", "safetensors", "tokenizers", "fastapi", "uvicorn"):
        print(name, importlib.metadata.version(name))
    for name in ("torch", "torchaudio"):
        require(importlib.metadata.version(name) == "2.8.0+cu129", "Expected PyTorch 2.8.0 cu129 wheels")
    entries = inventory()
    saved = json.loads(BASE.read_text("utf-8-sig")) if BASE.is_file() else None
    if saved:
        target = Path(saved["checkpoint"])
        require(saved["revision"] == REV and saved["fish"] == FISH, "Existing baseline differs. Use a fresh checkout.")
        require(args.checkpoint is None or args.checkpoint.samefile(target), "Use a fresh checkout to change checkpoints.")
    elif args.checkpoint is None:
        target = fetch_checkpoint(entries)
    else:
        target = args.checkpoint.resolve(strict=True)
    verify_checkpoint(target, entries)
    if saved:
        require(reference_files(REF) == saved["files"], "Existing reference changed. Use a fresh checkout.")
        print("Verified the installed runtime and all model files.")
        return
    if args.checkpoint is None and not (target / "revision.txt").exists():
        (target / "revision.txt").write_text(REV + "\n", encoding="ascii")
    with tempfile.TemporaryDirectory(dir=LOCAL, prefix="install-") as tmp:
        staging = Path(tmp)
        new_ref = stage_reference(staging, target)
        metadata = dict(checkpoint=str(target), revision=REV, fish=FISH,
                        offload=sha(new_ref / "fp8_offload.py").upper(),
                        verified_config=entries["config.json"], files=reference_files(new_ref))
        new_base = staging / "baseline.json"
        new_base.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if REF.exists():
            require(reference_files(REF) == metadata["files"], "An unrelated reference exists. Use a fresh checkout.")
        else:
            new_ref.rename(REF)
        new_base.rename(BASE)
    print("Reference installed. Keep .local, .venv, runs and external checkpoints private.")


if __name__ == "__main__":
    main()
