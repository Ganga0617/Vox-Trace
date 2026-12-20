"""
VoxTrace Day 16 Validation Script
Location: scripts/day16_validate_sandbox.py
Validates:
  1. 20 real & synthetic clips through PSTN 300-3400 Hz + AMR-NB 8 kHz (0 false positives).
  2. Adversarial white-noise injection triggers:
     "⚠️ Intentional acoustic masking/noise injection detected."
  3. Saves side-by-side waveform & spectrum comparison plots to docs/day16_plots/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.telephony_sandbox import (
    simulate_amr_nb,
    check_acoustic_integrity,
    LAUNDERING_WARNING,
)

PLOTS_DIR = ROOT_DIR / "docs" / "day16_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_TEST_DIR = ROOT_DIR / "test_clips"


def _synthesize_speech_like_clip(is_synthetic: bool, seed: int, sr: int = 16000, dur: float = 2.5) -> np.ndarray:
    """Generates realistic harmonic speech-like audio when local dataset is unavailable."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    base_f0 = rng.uniform(115.0, 210.0)
    if is_synthetic:
        # Smooth, flat F0 envelope typical of synthetic TTS
        f0 = base_f0 + 2.0 * np.sin(2 * np.pi * 1.5 * t)
    else:
        # Natural human intonation + micro-vibrato
        f0 = base_f0 + 18.0 * np.sin(2 * np.pi * 2.2 * t) + 3.5 * np.sin(2 * np.pi * 5.8 * t)

    phase = 2 * np.pi * np.cumsum(f0) / sr
    wav = np.zeros_like(t)
    for harmonic in range(1, 10):
        amp = 1.0 / (harmonic ** 1.15)
        wav += amp * np.sin(harmonic * phase)

    # Syllable-like amplitude modulation
    syllable_env = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(2.5, 4.5) * t)
    wav = wav * syllable_env
    wav = wav / max(float(np.max(np.abs(wav))), 1e-6) * 0.75
    return wav.astype(np.float32)


def load_20_test_clips() -> List[Tuple[str, str, np.ndarray, int]]:
    """Loads up to 20 clips from test_clips/ if present, otherwise generates synthetic fixtures."""
    clips: List[Tuple[str, str, np.ndarray, int]] = []
    exts = {".wav", ".mp3", ".flac", ".ogg", ".opus"}

    for label in ("real", "synthetic"):
        folder = LOCAL_TEST_DIR / label
        if folder.exists():
            files = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])[:10]
            for p in files:
                try:
                    data, sr = sf.read(str(p))
                    if data.ndim > 1:
                        data = np.mean(data, axis=1)
                    clips.append((p.name, label.upper(), data.astype(np.float32), int(sr)))
                except Exception:
                    continue

    real_count = sum(1 for c in clips if c[1] == "REAL")
    synth_count = sum(1 for c in clips if c[1] == "SYNTHETIC")

    for i in range(real_count, 10):
        wav = _synthesize_speech_like_clip(is_synthetic=False, seed=100 + i)
        clips.append((f"sim_real_{i+1:02d}.wav", "REAL", wav, 16000))

    for i in range(synth_count, 10):
        wav = _synthesize_speech_like_clip(is_synthetic=True, seed=200 + i)
        clips.append((f"sim_synthetic_{i+1:02d}.wav", "SYNTHETIC", wav, 16000))

    return clips[:20]


def save_comparison_plot(
    clean_wav: np.ndarray,
    clean_sr: int,
    amr_wav: np.ndarray,
    amr_sr: int,
    out_path: Path,
    title_label: str,
) -> None:
    """Saves a high-contrast side-by-side waveform & PSD spectrum plot."""
    t_clean = np.linspace(0, len(clean_wav) / clean_sr, len(clean_wav))
    t_amr = np.linspace(0, len(amr_wav) / amr_sr, len(amr_wav))

    f_clean, p_clean = signal.welch(clean_wav, fs=clean_sr, nperseg=min(512, len(clean_wav)))
    f_amr, p_amr = signal.welch(amr_wav, fs=amr_sr, nperseg=min(512, len(amr_wav)))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle(f"VoxTrace Day 16 — Clean vs. AMR-NB 8 kHz ({title_label})", fontsize=13, fontweight="bold")

    axes[0, 0].plot(t_clean, clean_wav, color="#2563EB", linewidth=0.8)
    axes[0, 0].set_title(f"Clean Waveform ({clean_sr} Hz)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(t_amr, amr_wav, color="#D97706", linewidth=0.8)
    axes[0, 1].set_title(f"PSTN + AMR-NB Waveform ({amr_sr} Hz)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].semilogy(f_clean, np.maximum(p_clean, 1e-12), color="#2563EB", linewidth=1.2)
    axes[1, 0].set_title("Clean Spectrum (PSD)")
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Power")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].semilogy(f_amr, np.maximum(p_amr, 1e-12), color="#D97706", linewidth=1.2)
    axes[1, 1].axvspan(300, 3400, color="#10B981", alpha=0.12, label="PSTN 300–3400 Hz")
    axes[1, 1].set_title("AMR-NB 8 kHz Filtered Spectrum (PSD)")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("Power")
    axes[1, 1].legend(loc="upper right")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("=" * 78)
    print("VoxTrace Day 16 — Telephony Codec Sandbox & Audio Laundering Validation")
    print("=" * 78)

    clips = load_20_test_clips()
    print(f"Loaded {len(clips)} validation clips (10 REAL / 10 SYNTHETIC).\n")

    print(f"{'#':<3} {'Clip Name':<22} {'Type':<10} {'AMR Flag?':<11} {'Flatness':<10} {'Status'}")
    print("-" * 78)

    false_positives = 0
    for idx, (name, label, wav, sr) in enumerate(clips, start=1):
        amr_wav, amr_sr = simulate_amr_nb(wav, sr, target_sr=8000)
        res = check_acoustic_integrity(amr_wav, amr_sr)
        flagged = res["laundering_detected"]
        if flagged:
            false_positives += 1
        status = "FAIL (FP)" if flagged else "PASS"
        print(
            f"{idx:<3} {name:<22} {label:<10} {str(flagged):<11} "
            f"{res['metrics']['spectral_flatness']:<10.4f} {status}"
        )

        # Save side-by-side validation plot for the first clip of each class
        if idx in (1, 11):
            plot_file = PLOTS_DIR / f"day16_clean_vs_amr_{label.lower()}.png"
            save_comparison_plot(wav, sr, amr_wav, amr_sr, plot_file, name)
            print(f"    -> Saved plot: {plot_file}")

    print("-" * 78)
    print(f"Cellular Compression False Positives: {false_positives}/{len(clips)} (Target: 0)")

    # Adversarial Audio Laundering Test (Artificial White Noise Injection)
    print("\n" + "=" * 78)
    print("Adversarial Test: Injecting Artificial White Noise into Synthetic Clip")
    print("=" * 78)
    _, _, synth_wav, synth_sr = clips[10]
    rng = np.random.default_rng(999)
    laundered_wav = np.clip(synth_wav + rng.normal(0.0, 0.25, size=synth_wav.shape), -1.0, 1.0).astype(np.float32)

    launder_res = check_acoustic_integrity(laundered_wav, synth_sr, delta_var=0.05)
    print(f"Laundering Detected : {launder_res['laundering_detected']}")
    print(f"Alert Message       : {launder_res['warning_message']}")
    print(f"Spectral Flatness   : {launder_res['metrics']['spectral_flatness']}")
    print(f"HF Energy Ratio     : {launder_res['metrics']['hf_energy_ratio']}")
    print(f"Expected Warning    : {LAUNDERING_WARNING}")
    print("=" * 78)


if __name__ == "__main__":
    main()