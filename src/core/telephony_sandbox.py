"""
VoxTrace Day 16: Telephony Codec Sandbox & Audio Laundering Detector
Location: src/core/telephony_sandbox.py
Capabilities:
  1. PSTN 300 Hz - 3400 Hz Butterworth bandpass filtering (scipy.signal)
  2. AMR-NB (8 kHz) cellular codec simulation (torchaudio + safe scipy fallback)
  3. Acoustic Integrity Check detecting artificial white noise injection or pitch-shifting
     added to mask low delta_var smoothness.
"""

from __future__ import annotations

import warnings
from math import gcd
from typing import Any, Dict, Tuple

import numpy as np
from scipy import signal

try:
    import torch  # type: ignore[import-not-found]
    import torchaudio  # type: ignore[import-not-found]
    TORCHAUDIO_AVAILABLE = True
except Exception:
    TORCHAUDIO_AVAILABLE = False

LAUNDERING_WARNING = "⚠️ Intentional acoustic masking/noise injection detected."


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Normalizes input waveform to a 1D float32 array in [-1, 1]."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    return arr


def apply_pstn_bandpass(
    audio: np.ndarray,
    sr: int,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    order: int = 5,
) -> np.ndarray:
    """Applies a zero-phase 300 Hz - 3400 Hz PSTN bandpass filter using scipy.signal."""
    wav = _to_mono_float32(audio)
    nyquist = 0.5 * float(sr)
    low = max(1e-4, low_hz / nyquist)
    high = min(0.999, high_hz / nyquist)
    if low >= high:
        return wav
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, wav).astype(np.float32)


def simulate_amr_nb(
    audio: np.ndarray,
    sr: int,
    target_sr: int = 8000,
    quant_bits: int = 8,
) -> Tuple[np.ndarray, int]:
    """
    Simulates AMR-NB (8 kHz) narrowband cellular compression.
    Pipeline:
      1. 300 Hz - 3400 Hz PSTN bandpass filter
      2. Resample to 8 kHz via torchaudio (with scipy.signal.resample_poly fallback)
      3. Cellular mu-law companding (ITU-T G.711 / AMR narrowband quantization proxy)
    """
    filtered = apply_pstn_bandpass(audio, sr, low_hz=300.0, high_hz=3400.0)

    if sr != target_sr:
        if TORCHAUDIO_AVAILABLE:
            tensor = torch.from_numpy(filtered).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            with torch.no_grad():
                down = resampler(tensor).squeeze(0).numpy().astype(np.float32)
        else:
            g = gcd(int(target_sr), int(sr))
            up, down_f = int(target_sr) // g, int(sr) // g
            down = signal.resample_poly(filtered, up, down_f).astype(np.float32)
    else:
        down = filtered.copy()

    # Apply mu-law companding to emulate cellular codec quantization noise floor
    mu = float(2 ** quant_bits - 1)
    safe = np.clip(down, -1.0, 1.0)
    compressed = np.sign(safe) * np.log1p(mu * np.abs(safe)) / np.log1p(mu)
    quantized = np.round(compressed * (mu / 2.0)) / (mu / 2.0)
    reconstructed = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)

    return np.clip(reconstructed, -1.0, 1.0).astype(np.float32), target_sr


def _estimate_high_freq_flatness_and_floor(wav: np.ndarray, sr: int) -> Tuple[float, float]:
    """Computes spectral flatness and high-frequency energy ratio above 3400 Hz."""
    if wav.size < 256:
        return 0.0, 0.0
    nperseg = min(512, wav.size)
    freqs, psd = signal.welch(wav, fs=sr, nperseg=nperseg)
    psd = np.maximum(psd, 1e-12)

    geo_mean = float(np.exp(np.mean(np.log(psd))))
    arith_mean = float(np.mean(psd))
    flatness = geo_mean / max(arith_mean, 1e-12)

    total_energy = float(np.sum(psd))
    if sr > 7200:
        hf_mask = freqs >= 3400.0
        hf_ratio = float(np.sum(psd[hf_mask]) / max(total_energy, 1e-12))
    else:
        # Narrowband audio has no >3400 Hz band; check upper cellular band uniformity
        hf_mask = freqs >= 2600.0
        hf_ratio = float(np.sum(psd[hf_mask]) / max(total_energy, 1e-12)) * 0.5

    return flatness, hf_ratio


def _estimate_pitch_shift_anomaly(wav: np.ndarray, sr: int) -> Tuple[float, float]:
    """
    Estimates autocorrelation pitch-peak consistency to detect unnatural
    pitch-shifting / spectral smearing while ignoring normal PSTN filtering.
    """
    if wav.size < int(0.1 * sr):
        return 0.0, 0.0
    frame_len = max(256, int(0.03 * sr))
    hop = frame_len // 2
    f0_estimates = []
    for start in range(0, len(wav) - frame_len, hop):
        frame = wav[start : start + frame_len]
        if float(np.sqrt(np.mean(frame ** 2))) < 0.015:
            continue
        frame = frame - np.mean(frame)
        corr = signal.correlate(frame, frame, mode="full")[frame_len - 1 :]
        min_lag = max(1, int(sr / 450.0))
        max_lag = min(len(corr) - 1, int(sr / 65.0))
        if max_lag <= min_lag:
            continue
        peak_lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
        f0_estimates.append(float(sr) / float(peak_lag))

    if len(f0_estimates) < 4:
        return 0.0, 0.0
    f0_arr = np.asarray(f0_estimates, dtype=np.float32)
    f0_std = float(np.std(f0_arr))
    f0_median = float(np.median(f0_arr))
    return f0_std, f0_median


def _estimate_delta_var_proxy(wav: np.ndarray, sr: int) -> float:
    """Fast proxy for frame-to-frame spectral envelope delta-delta variance."""
    if wav.size < 512:
        return 1.0
    # Peak-normalize so quiet recordings don't produce artificially tiny variance
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = wav / peak
    nperseg = min(512, wav.size)
    _, _, zxx = signal.stft(wav, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    log_mag = np.log1p(np.abs(zxx))
    if log_mag.shape[1] < 5:
        return 1.0
    d1 = np.diff(log_mag, axis=1)
    d2 = np.diff(d1, axis=1)
    return float(np.var(d2))


def check_acoustic_integrity(
    audio: np.ndarray,
    sr: int,
    delta_var: float | None = None,
) -> Dict[str, Any]:
    """
    Acoustic Integrity Check:
    Detects artificial white noise injection or pitch-shifting added to mask low
    delta_var smoothness, without flagging normal GSM/AMR cellular compression.
    """
    wav = _to_mono_float32(audio)
    flatness, hf_ratio = _estimate_high_freq_flatness_and_floor(wav, sr)
    f0_std, f0_median = _estimate_pitch_shift_anomaly(wav, sr)
    dv = float(delta_var) if delta_var is not None else _estimate_delta_var_proxy(wav, sr)

    # Check 1: Broadband artificial white noise injection
    # Cellular AMR/PSTN rolls off sharply above 3400 Hz -> low hf_ratio and low flatness.
    is_white_noise_masking = (flatness > 0.32 and hf_ratio > 0.14) or (flatness > 0.45)

    # Check 2: Extreme pitch-shifting / unnatural F0 jump anomaly combined with very low delta_var
    is_pitch_shift_masking = (f0_median > 380.0 or f0_std > 130.0) and dv < 0.01

    # Check 3: Broadband noise floor added specifically in silent/low-energy segments
    rms_frames = []
    win = max(128, int(0.025 * sr))
    for i in range(0, max(1, len(wav) - win), win):
        seg = wav[i : i + win]
        rms_frames.append(float(np.sqrt(np.mean(seg ** 2))))
    noise_floor_ratio = 0.0
    if rms_frames:
        p10 = float(np.percentile(rms_frames, 10))
        p90 = float(np.percentile(rms_frames, 90))
        noise_floor_ratio = p10 / max(p90, 1e-6)
    is_elevated_noise_floor = noise_floor_ratio > 0.42 and flatness > 0.22

    laundering_detected = bool(
        is_white_noise_masking or is_pitch_shift_masking or is_elevated_noise_floor
    )

    reasons = []
    if is_white_noise_masking:
        reasons.append("broadband artificial white noise profile")
    if is_elevated_noise_floor:
        reasons.append("elevated constant background noise floor masking smoothness")
    if is_pitch_shift_masking:
        reasons.append("abnormal pitch-shift excursion paired with low delta_var")

    if laundering_detected:
        warnings.warn(LAUNDERING_WARNING, UserWarning)
        message = LAUNDERING_WARNING
        plain_reason = (
            "Artificial noise or pitch-shifting was added to hide synthetic voice patterns ("
            + ", ".join(reasons)
            + ")."
        )
    else:
        message = "Acoustic Integrity Passed"
        plain_reason = "No intentional noise injection or pitch-shift masking detected."

    return {
        "laundering_detected": laundering_detected,
        "warning_message": message,
        "plain_reason": plain_reason,
        "reasons": reasons,
        "metrics": {
            "spectral_flatness": round(flatness, 4),
            "hf_energy_ratio": round(hf_ratio, 4),
            "noise_floor_ratio": round(noise_floor_ratio, 4),
            "f0_median_hz": round(f0_median, 2),
            "f0_std_hz": round(f0_std, 2),
            "delta_var_used": round(dv, 6),
        },
    }


def preprocess_telephony(
    audio: np.ndarray,
    sr: int,
    simulate_amr: bool = False,
    delta_var: float | None = None,
) -> Dict[str, Any]:
    """Full Day 16 preprocessing entry point: Integrity Check + optional AMR-NB 8 kHz."""
    integrity = check_acoustic_integrity(audio, sr, delta_var=delta_var)
    if simulate_amr:
        processed, out_sr = simulate_amr_nb(audio, sr, target_sr=8000)
    else:
        processed, out_sr = _to_mono_float32(audio), sr

    return {
        "audio": processed,
        "sample_rate": out_sr,
        "amr_simulated": simulate_amr,
        "integrity": integrity,
    }