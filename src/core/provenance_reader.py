"""
VoxTrace Day 17: C2PA / SynthID Provenance Reader
Location: src/core/provenance_reader.py
Purpose: Inspects audio file headers and frequency bands for C2PA manifests,
         generator metadata tags, and embedded watermark signatures prior to ML extraction.
"""

from pathlib import Path
from typing import Dict, Any, List
import hashlib
import numpy as np
import soundfile as sf


C2PA_MARKERS = [
    b"c2pa",
    b"jumb",
    b"c2pa.claim",
    b"c2pa.manifest",
    b"contentauthenticity",
    b"cai:",
]

AI_TOOL_MARKERS = [
    b"elevenlabs",
    b"synthid",
    b"openai",
    b"bark",
    b"google tts",
    b"voicemaker",
    b"edge-tts",
    b"xtts",
    b"lavf",
]


def _sha256_file(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan_raw_header(file_path: Path, max_bytes: int = 262144) -> Dict[str, Any]:
    """Reads header/metadata byte windows for C2PA/JUMBF and known AI tool tags."""
    file_size = file_path.stat().st_size
    with open(file_path, "rb") as f:
        head = f.read(max_bytes)
        tail = b""
        if file_size > max_bytes:
            f.seek(max(0, file_size - 65536))
            tail = f.read(65536)

    blob = (head + tail).lower()
    c2pa_hits: List[str] = [m.decode("ascii") for m in C2PA_MARKERS if m in blob]
    tool_hits: List[str] = [m.decode("ascii") for m in AI_TOOL_MARKERS if m in blob]

    return {
        "c2pa_manifest_detected": len(c2pa_hits) > 0,
        "c2pa_markers_found": c2pa_hits,
        "generator_tags_found": tool_hits,
    }


def _scan_frequency_bands(file_path: Path) -> Dict[str, Any]:
    """
    Lightweight heuristic check for unnatural high-frequency energy concentration
    or ultrasonic cutoff anomalies commonly associated with watermarked / vocoded audio.
    """
    try:
        y, sr = sf.read(str(file_path), always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if len(y) < 1024:
            return {"status": "skipped", "reason": "Audio too short for spectral scan"}

        # Take up to first 10 seconds for speed
        max_samples = min(len(y), sr * 10)
        segment = y[:max_samples].astype(np.float32)

        spectrum = np.abs(np.fft.rfft(segment))
        freqs = np.fft.rfftfreq(len(segment), d=1.0 / sr)
        total_energy = float(np.sum(spectrum ** 2) + 1e-12)

        # High band: 7kHz to Nyquist (watermark / vocoder artifacts often sit here)
        high_mask = freqs >= min(7000, sr * 0.43)
        high_ratio = float(np.sum(spectrum[high_mask] ** 2) / total_energy)

        # Narrowband spike check (potential spread-spectrum / carrier watermark cue)
        high_spec = spectrum[high_mask]
        peak_to_median = 0.0
        if len(high_spec) > 0:
            med = float(np.median(high_spec) + 1e-9)
            peak_to_median = float(np.max(high_spec) / med)

        suspicious_band = peak_to_median > 35.0
        return {
            "status": "ok",
            "sample_rate_hz": int(sr),
            "high_band_energy_ratio": round(high_ratio, 5),
            "high_band_peak_to_median": round(peak_to_median, 2),
            "watermark_band_anomaly": suspicious_band,
        }
    except Exception as e:
        return {"status": "error", "reason": str(e)}


def inspect_provenance(file_path: str) -> Dict[str, Any]:
    """
    Main entry point: scans file headers and frequency bands before ML inference.
    """
    path = Path(file_path)
    if not path.exists():
        return {"status": "error", "error": f"File not found: {file_path}"}

    header_info = _scan_raw_header(path)
    spectral_info = _scan_frequency_bands(path)

    flags = []
    if header_info["c2pa_manifest_detected"]:
        flags.append("C2PA Manifest Present")
    if header_info["generator_tags_found"]:
        flags.append(f"Generator Tag: {', '.join(header_info['generator_tags_found'])}")
    if spectral_info.get("watermark_band_anomaly"):
        flags.append("High-Frequency Watermark Anomaly")

    return {
        "status": "ok",
        "file_name": path.name,
        "file_size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "header_scan": header_info,
        "frequency_scan": spectral_info,
        "provenance_flags": flags,
        "has_provenance_signal": len(flags) > 0,
    }