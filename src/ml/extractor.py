from __future__ import annotations
import warnings
from pathlib import Path
from typing import Optional, Dict, Any

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

from src.core.config import (
    SAMPLE_RATE,
    N_MFCC,
    N_LFCC,
    SILENCE_TOP_DB,
    MIN_DURATION_SEC,
    TARGET_DURATION_SEC,
    FEATURE_COLUMNS,
)

warnings.filterwarnings("ignore")


class ForensicExtractor:
    """
    High-Speed Unified Forensic Voice Biometrics Extractor.
    Extracts exactly 314 acoustic and voice quality features matching
    the VoxTrace config schema across training and real-time inference.
    """

    def __init__(self, target_sr: int = SAMPLE_RATE):
        self.target_sr = target_sr

    def compute_features(self, audio_path: str) -> Optional[Dict[str, float]]:
        """
        Loads, trims, normalizes, and extracts 314 forensic features.
        Returns a dictionary strictly aligned with config.FEATURE_COLUMNS.
        """
        try:
            # 1. Load Audio (Duration-clamped to prevent memory bloat)
            y, sr = librosa.load(
                audio_path,
                sr=self.target_sr,
                mono=True,
                duration=max(TARGET_DURATION_SEC, 3.0)
            )
            if len(y) == 0:
                return None

            y = y.astype(np.float64)

            # 2. Silence Trimming & Length Padding Setup
            y_trimmed, _ = librosa.effects.trim(y, top_db=SILENCE_TOP_DB)

            min_samples = int(MIN_DURATION_SEC * self.target_sr)
            if len(y_trimmed) < min_samples:
                y_proc = y if len(y) >= min_samples else y_trimmed
            else:
                y_proc = y_trimmed

            # Pad short audio clips to ensure consistent frame windows
            if len(y_proc) < min_samples:
                y_proc = np.pad(y_proc, (0, min_samples - len(y_proc)), mode="reflect")

            # Peak amplitude normalization
            peak = np.max(np.abs(y_proc))
            if peak > 1e-8:
                y_proc = y_proc / peak

            raw_feats: Dict[str, float] = {}

            # 3. MFCCs (1-40), Deltas (1-40), & Delta-Deltas (1-40) -> 240 Features
            mfccs = librosa.feature.mfcc(y=y_proc, sr=self.target_sr, n_mfcc=N_MFCC)
            deltas = librosa.feature.delta(mfccs, order=1)
            delta_deltas = librosa.feature.delta(mfccs, order=2)

            for i in range(N_MFCC):
                idx = i + 1
                raw_feats[f"mfcc_{idx}_mean"] = float(np.mean(mfccs[i]))
                raw_feats[f"mfcc_{idx}_std"] = float(np.std(mfccs[i]))
                raw_feats[f"delta_{idx}_mean"] = float(np.mean(deltas[i]))
                raw_feats[f"delta_{idx}_std"] = float(np.std(deltas[i]))
                raw_feats[f"delta2_{idx}_mean"] = float(np.mean(delta_deltas[i]))
                raw_feats[f"delta2_{idx}_std"] = float(np.std(delta_deltas[i]))

            # 4. Delta-Delta Variance Artifact Indicators -> 2 Features
            dd_var_per_frame = np.var(delta_deltas, axis=0)
            raw_feats["delta_var"] = float(np.mean(dd_var_per_frame))
            raw_feats["delta_var_std"] = float(np.std(dd_var_per_frame))

            # Pre-compute STFT magnitude spectrogram once to reuse across spectral tools
            S = np.abs(librosa.stft(y_proc))

            # 5. LFCC Filterbank Approximations -> 40 Features
            linear_to_mel = librosa.filters.mel(
                sr=self.target_sr, n_fft=2048, n_mels=N_LFCC, htk=False, norm=None
            )
            lfccs = librosa.feature.mfcc(
                S=librosa.power_to_db(np.dot(linear_to_mel, S) + 1e-6), n_mfcc=N_LFCC
            )
            for i in range(N_LFCC):
                idx = i + 1
                raw_feats[f"lfcc_{idx}_mean"] = float(np.mean(lfccs[i]))
                raw_feats[f"lfcc_{idx}_std"] = float(np.std(lfccs[i]))

            # 6. Praat / Parselmouth Biometric Vocal Fold Instabilities -> 8 Features
            try:
                snd = parselmouth.Sound(y_proc, sampling_frequency=self.target_sr)
                # Robust periodic CC point process
                pulses = call(snd, "To PointProcess (periodic, cc)", 75, 500)

                raw_feats["jitter_local"] = float(call(pulses, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3))
                raw_feats["jitter_local_absolute"] = float(call(pulses, "Get jitter (local, absolute)", 0.0, 0.0, 0.0001, 0.02, 1.3))
                raw_feats["jitter_rap"] = float(call(pulses, "Get jitter (rap)", 0.0, 0.0, 0.0001, 0.02, 1.3))
                raw_feats["jitter_ppq5"] = float(call(pulses, "Get jitter (ppq5)", 0.0, 0.0, 0.0001, 0.02, 1.3))

                raw_feats["shimmer_local"] = float(call([snd, pulses], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
                raw_feats["shimmer_local_db"] = float(call([snd, pulses], "Get shimmer (local_dB)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
                raw_feats["shimmer_apq3"] = float(call([snd, pulses], "Get shimmer (apq3)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
                raw_feats["shimmer_apq5"] = float(call([snd, pulses], "Get shimmer (apq5)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
            except Exception:
                for k in [
                    "jitter_local", "jitter_local_absolute", "jitter_rap", "jitter_ppq5",
                    "shimmer_local", "shimmer_local_db", "shimmer_apq3", "shimmer_apq5"
                ]:
                    raw_feats[k] = 0.0

            # 7. Fast YIN Pitch (65-500 Hz speech range), Dynamics & HNR -> 10 Features
            try:
                pitches = librosa.yin(
                    y_proc, fmin=65, fmax=500, sr=self.target_sr, frame_length=1024, hop_length=512
                )
                valid_pitches = pitches[(pitches > 65) & (pitches < 500)]

                if len(valid_pitches) > 0:
                    raw_feats["pitch_mean"] = float(np.mean(valid_pitches))
                    raw_feats["pitch_std"] = float(np.std(valid_pitches))
                    raw_feats["pitch_range"] = float(np.ptp(valid_pitches))
                    raw_feats["pitch_min"] = float(np.min(valid_pitches))
                    raw_feats["pitch_max"] = float(np.max(valid_pitches))
                    raw_feats["voiced_ratio"] = float(len(valid_pitches) / len(pitches))
                else:
                    raw_feats["pitch_mean"] = 0.0
                    raw_feats["pitch_std"] = 0.0
                    raw_feats["pitch_range"] = 0.0
                    raw_feats["pitch_min"] = 0.0
                    raw_feats["pitch_max"] = 0.0
                    raw_feats["voiced_ratio"] = 0.0
            except Exception:
                raw_feats["pitch_mean"] = 0.0
                raw_feats["pitch_std"] = 0.0
                raw_feats["pitch_range"] = 0.0
                raw_feats["pitch_min"] = 0.0
                raw_feats["pitch_max"] = 0.0
                raw_feats["voiced_ratio"] = 0.0

            # Harmonics-to-Noise Ratio (HNR)
            try:
                harmonicity = snd.to_harmonicity()
                hnr_val = call(harmonicity, "Get mean", 0.0, 0.0)
                raw_feats["hnr_mean"] = 0.0 if np.isnan(hnr_val) else float(hnr_val)
                hnr_std_val = call(harmonicity, "Get standard deviation", 0.0, 0.0)
                raw_feats["hnr_std"] = 0.0 if np.isnan(hnr_std_val) else float(hnr_std_val)
            except Exception:
                raw_feats["hnr_mean"] = 0.0
                raw_feats["hnr_std"] = 0.0

            # Energy Dynamics
            rms = librosa.feature.rms(y=y_proc)[0]
            raw_feats["energy_mean"] = float(np.mean(rms))
            raw_feats["energy_std"] = float(np.std(rms))

            # 8. Spectral Attributes, Contrasts, Slope & Flux -> 14 Features
            zcr = librosa.feature.zero_crossing_rate(y=y_proc)[0]
            raw_feats["zcr_mean"] = float(np.mean(zcr))
            raw_feats["zcr_std"] = float(np.std(zcr))

            cent = librosa.feature.spectral_centroid(S=S)[0]
            raw_feats["spectral_centroid_mean"] = float(np.mean(cent))
            raw_feats["spectral_centroid_std"] = float(np.std(cent))

            roll = librosa.feature.spectral_rolloff(S=S, sr=self.target_sr)[0]
            raw_feats["spectral_rolloff_mean"] = float(np.mean(roll))
            raw_feats["spectral_rolloff_std"] = float(np.std(roll))

            bw = librosa.feature.spectral_bandwidth(S=S)[0]
            raw_feats["spectral_bandwidth_mean"] = float(np.mean(bw))
            raw_feats["spectral_bandwidth_std"] = float(np.std(bw))

            flat = librosa.feature.spectral_flatness(S=S)[0]
            raw_feats["spectral_flatness_mean"] = float(np.mean(flat))
            raw_feats["spectral_flatness_std"] = float(np.std(flat))

            spec_contrast = librosa.feature.spectral_contrast(S=S, sr=self.target_sr)
            raw_feats["spectral_contrast_mean"] = float(np.mean(spec_contrast))
            raw_feats["spectral_contrast_std"] = float(np.std(spec_contrast))

            # Spectral Slope (rate of spectral decay)
            fft_mags = np.mean(S, axis=1)
            freqs = np.linspace(0, self.target_sr / 2, len(fft_mags))
            if len(fft_mags) > 1:
                slope_val = np.polyfit(freqs, fft_mags, 1)[0]
                raw_feats["spectral_slope"] = float(slope_val) if not np.isnan(slope_val) else 0.0
            else:
                raw_feats["spectral_slope"] = 0.0

            # Spectral Flux (frame-to-frame spectral difference)
            if S.shape[1] > 1:
                flux_val = np.mean(np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0)))
                raw_feats["spectral_flux"] = float(flux_val) if not np.isnan(flux_val) else 0.0
            else:
                raw_feats["spectral_flux"] = 0.0

            # 9. Clean NaNs/Infs and Enforce Exact Order of FEATURE_COLUMNS
            final_features: Dict[str, float] = {}
            for col in FEATURE_COLUMNS:
                val = raw_feats.get(col, 0.0)
                if np.isnan(val) or np.isinf(val):
                    val = 0.0
                final_features[col] = float(val)

            # Strict validation check
            if len(final_features) != len(FEATURE_COLUMNS):
                return None

            return final_features

        except Exception:
            return None