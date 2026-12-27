"""Local voice library with mono 44.1 kHz WAV normalization and official CUDA reference import."""
import io
import json
import math
from pathlib import Path
import re
import shutil
import time
import uuid

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .paths import VOICES_DIR, confined_path, ensure_studio_dirs, safe_id

TARGET_SR = 44100
MIN_SAMPLES = 2048
MAX_DURATION_S = 60.0
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def compute_waveform_peaks(audio: np.ndarray, bars: int = 64) -> list[float]:
    """Compute normalized RMS/peak envelope bars in [0.0, 1.0] for instant UI rendering."""
    if len(audio) == 0 or bars <= 0:
        return [0.0] * max(0, bars)
    mono = np.abs(np.asarray(audio, dtype=np.float32).reshape(-1))
    edges = np.linspace(0, len(mono), bars + 1, dtype=np.int64)
    raw = []
    for i in range(bars):
        seg = mono[edges[i]:edges[i + 1]]
        raw.append(float(seg.max()) if len(seg) else 0.0)
    peak = max(raw) if raw else 0.0
    if peak <= 1e-7:
        return [0.05] * bars
    return [round(max(0.04, min(1.0, v / peak)), 4) for v in raw]


def normalize_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray, dict]:
    """Decode WAV/FLAC/OGG bytes, downmix to mono, resample to 44.1 kHz float32, validate bounds."""
    if not raw_bytes:
        raise ValueError("Audio file is empty")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Audio file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit")

    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    orig_channels = int(audio.shape[1])
    orig_sr = int(sr)
    if audio.shape[0] == 0 or orig_sr <= 0:
        raise ValueError("Decoded audio contains no samples")

    mono = audio.mean(axis=1, dtype=np.float32) if orig_channels > 1 else audio[:, 0].copy()
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains NaN or Inf values")

    resampled = False
    if orig_sr != TARGET_SR:
        g = math.gcd(orig_sr, TARGET_SR)
        up = TARGET_SR // g
        down = orig_sr // g
        mono = resample_poly(mono, up, down).astype(np.float32, copy=False)
        resampled = True

    if len(mono) < MIN_SAMPLES:
        raise ValueError("Audio is too short (minimum ~0.05 s at 44.1 kHz)")
    duration_s = len(mono) / TARGET_SR
    if duration_s > MAX_DURATION_S:
        raise ValueError(f"Reference audio is too long ({duration_s:.1f} s; maximum {MAX_DURATION_S:.0f} s)")

    peak = float(np.max(np.abs(mono)))
    if peak < 1e-5:
        raise ValueError("Reference audio appears completely silent")
    if peak > 1.0:
        mono = (mono / peak * 0.98).astype(np.float32, copy=False)

    info = {
        "orig_sample_rate": orig_sr,
        "orig_channels": orig_channels,
        "sample_rate": TARGET_SR,
        "channels": 1,
        "resampled": resampled,
        "downmixed": orig_channels > 1,
        "samples": int(len(mono)),
        "duration_s": round(duration_s, 3),
        "peaks": compute_waveform_peaks(mono, 64),
    }
    return np.ascontiguousarray(mono, dtype=np.float32), info


def slugify_voice_id(name: str) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()[:24]
    suffix = uuid.uuid4().hex[:8]
    return safe_id(f"{ascii_part}_{suffix}" if ascii_part else f"voice_{suffix}", "voice_id")


class VoiceStore:
    """Manages local studio voices confined strictly inside runs/studio/voices/."""

    def __init__(self, voices_root: Path | None = None, encoder_fn=None):
        if voices_root is None:
            ensure_studio_dirs()
            self.root = VOICES_DIR.resolve()
        else:
            self.root = Path(voices_root).resolve()
            self.root.mkdir(parents=True, exist_ok=True)
        self._encoder_fn = encoder_fn

    def _encode_cuda(self, wav_path: Path, encoded_dir: Path) -> dict:
        if self._encoder_fn is not None:
            return self._encoder_fn(wav_path, encoded_dir)
        from study.engine_v2.reference import save_reference
        return save_reference(wav_path, encoded_dir)

    def list_voices(self) -> list[dict]:
        items = []
        if not self.root.is_dir():
            return items
        for folder in sorted(self.root.iterdir(), key=lambda p: p.name):
            meta_file = folder / "voice.json"
            if not folder.is_dir() or not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                encoded_ok = (folder / "encoded" / "reference.json").is_file() and (
                    folder / "encoded" / "codes.npy"
                ).is_file()
                meta["encoded_ready"] = encoded_ok
                meta["audio_url"] = f"/api/voices/{meta['id']}/audio"
                items.append(meta)
            except Exception:
                continue
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items

    def get_voice(self, voice_id: str) -> dict:
        vid = safe_id(voice_id, "voice_id")
        folder = confined_path(self.root, vid)
        meta_file = folder / "voice.json"
        if not meta_file.is_file():
            raise FileNotFoundError(f"Voice not found: {vid}")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["encoded_ready"] = (folder / "encoded" / "reference.json").is_file() and (
            folder / "encoded" / "codes.npy"
        ).is_file()
        meta["audio_url"] = f"/api/voices/{vid}/audio"
        meta["_dir"] = str(folder)
        meta["_encoded_dir"] = str(folder / "encoded")
        return meta

    def audio_path(self, voice_id: str) -> Path:
        vid = safe_id(voice_id, "voice_id")
        wav = confined_path(self.root, vid, "source.wav")
        if not wav.is_file():
            raise FileNotFoundError(f"Voice WAV not found: {vid}")
        return wav

    def import_voice(self, *, name: str, transcript: str, raw_bytes: bytes, filename: str = "upload.wav") -> dict:
        clean_name = name.strip()
        clean_text = transcript.strip()
        if not clean_name or len(clean_name) > 80:
            raise ValueError("Voice name must be 1..80 characters")
        if not clean_text or len(clean_text) > 500:
            raise ValueError("Reference transcript must be 1..500 characters")

        mono, info = normalize_audio_bytes(raw_bytes)
        vid = slugify_voice_id(clean_name)
        folder = confined_path(self.root, vid)
        folder.mkdir(parents=True, exist_ok=False)
        wav_path = folder / "source.wav"
        encoded_dir = folder / "encoded"

        try:
            sf.write(str(wav_path), mono, TARGET_SR, subtype="FLOAT")
            enc_meta = self._encode_cuda(wav_path, encoded_dir)
            warnings_list = []
            if info["duration_s"] < 2.0:
                warnings_list.append("short_reference")
            elif info["duration_s"] > 18.0:
                warnings_list.append("long_reference")
            record = {
                "id": vid,
                "name": clean_name,
                "transcript": clean_text,
                "source_filename": Path(filename or "upload.wav").name,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "duration_s": info["duration_s"],
                "sample_rate": TARGET_SR,
                "samples": info["samples"],
                "resampled": info["resampled"],
                "downmixed": info["downmixed"],
                "orig_sample_rate": info["orig_sample_rate"],
                "orig_channels": info["orig_channels"],
                "peaks": info["peaks"],
                "frames": int(enc_meta.get("frames", 0)),
                "encode_s": round(float(enc_meta.get("encode_s", 0.0)), 3),
                "device": enc_meta.get("device"),
                "warnings": warnings_list,
                "encoded_ready": True,
                "audio_url": f"/api/voices/{vid}/audio",
            }
            (folder / "voice.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            return record
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def update_transcript(self, voice_id: str, *, name: str | None = None, transcript: str | None = None) -> dict:
        vid = safe_id(voice_id, "voice_id")
        folder = confined_path(self.root, vid)
        meta_file = folder / "voice.json"
        if not meta_file.is_file():
            raise FileNotFoundError(f"Voice not found: {vid}")
        record = json.loads(meta_file.read_text(encoding="utf-8"))
        if name is not None:
            clean_name = name.strip()
            if not clean_name or len(clean_name) > 80:
                raise ValueError("Voice name must be 1..80 characters")
            record["name"] = clean_name
        if transcript is not None:
            clean_text = transcript.strip()
            if not clean_text or len(clean_text) > 500:
                raise ValueError("Reference transcript must be 1..500 characters")
            record["transcript"] = clean_text
        meta_file.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        record["encoded_ready"] = (folder / "encoded" / "reference.json").is_file()
        record["audio_url"] = f"/api/voices/{vid}/audio"
        return record

    def delete_voice(self, voice_id: str) -> None:
        vid = safe_id(voice_id, "voice_id")
        folder = confined_path(self.root, vid)
        if not folder.is_dir():
            raise FileNotFoundError(f"Voice not found: {vid}")
        shutil.rmtree(folder)

    def spec_for_worker(self, voice_ids: list[str] | None = None) -> dict[str, dict]:
        """Build reference manifest passed to studio_web.worker for Session load."""
        selected = set(voice_ids) if voice_ids is not None else None
        out = {}
        for item in self.list_voices():
            if selected is not None and item["id"] not in selected:
                continue
            if not item.get("encoded_ready"):
                continue
            folder = confined_path(self.root, item["id"])
            out[item["id"]] = {
                "directory": str(folder / "encoded"),
                "transcript": item["transcript"],
                "name": item["name"],
            }
        return out
