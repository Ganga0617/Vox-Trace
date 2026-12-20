"""
VoxTrace Day 17: Lightweight Dual-Speaker Diarizer
Location: src/core/diarizer.py
Purpose: Uses energy-based VAD and lightweight acoustic feature clustering
         (spectral centroid + MFCC mean) to split a call into Speaker A and Speaker B tracks.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import tempfile
import numpy as np
import librosa
import soundfile as sf


def _energy_vad_segments(
    y: np.ndarray,
    sr: int,
    top_db: int = 26,
    min_seg_sec: float = 0.6,
    max_gap_sec: float = 0.35,
) -> List[Tuple[int, int]]:
    """Splits audio into active speech segments using energy-based VAD."""
    intervals = librosa.effects.split(y, top_db=top_db)
    if len(intervals) == 0:
        return [(0, len(y))]

    # Merge tiny gaps belonging to the same utterance
    merged: List[List[int]] = []
    max_gap = int(max_gap_sec * sr)
    for start, end in intervals:
        if not merged:
            merged.append([int(start), int(end)])
        elif start - merged[-1][1] <= max_gap:
            merged[-1][1] = int(end)
        else:
            merged.append([int(start), int(end)])

    # Filter out very short clicks/noise
    min_samples = int(min_seg_sec * sr)
    filtered = [(s, e) for s, e in merged if (e - s) >= min_samples]
    return filtered if filtered else [(0, len(y))]


def _segment_embedding(seg: np.ndarray, sr: int) -> np.ndarray:
    """Lightweight acoustic fingerprint for speaker separation (no heavy GPU model needed)."""
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sr)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=seg)))
    return np.concatenate([mfcc_mean, [centroid / 4000.0, zcr * 10.0]])


def _simple_kmeans_2(features: np.ndarray, max_iter: int = 25) -> np.ndarray:
    """Pure NumPy 2-cluster K-Means to separate Speaker A and Speaker B."""
    n = features.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int)

    # Standardize features so MFCC and centroid contribute evenly
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0) + 1e-8
    norm = (features - mean) / std

    # Initialize centroids as the two farthest segments
    dists = np.linalg.norm(norm[:, None, :] - norm[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(dists), dists.shape)
    c0, c1 = norm[i].copy(), norm[j].copy()

    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        d0 = np.linalg.norm(norm - c0, axis=1)
        d1 = np.linalg.norm(norm - c1, axis=1)
        new_labels = (d1 < d0).astype(int)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.any(labels == 0):
            c0 = np.mean(norm[labels == 0], axis=0)
        if np.any(labels == 1):
            c1 = np.mean(norm[labels == 1], axis=0)

    # Ensure the first speaker heard is always labeled Speaker A (0)
    if labels[0] == 1:
        labels = 1 - labels
    return labels


def diarize_speakers(
    file_path: str,
    target_sr: int = 16000,
    output_dir: str = None,
) -> Dict[str, Any]:
    """
    Splits a recording into Speaker A and Speaker B tracks and saves temporary .wav files
    for independent VoxTrace authenticity scoring.
    """
    path = Path(file_path)
    if not path.exists():
        return {"status": "error", "error": f"File not found: {file_path}"}

    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    intervals = _energy_vad_segments(y, sr)

    if len(intervals) == 1:
        out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="voxtrace_diar_"))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_a = out_dir / "speaker_A.wav"
        sf.write(str(out_a), y, sr)
        return {
            "status": "ok",
            "num_speakers_detected": 1,
            "segments": [
                {
                    "speaker": "Speaker A",
                    "start_sec": 0.0,
                    "end_sec": round(len(y) / sr, 2),
                }
            ],
            "tracks": {"Speaker A": str(out_a)},
        }

    embeddings = np.vstack([_segment_embedding(y[s:e], sr) for s, e in intervals])
    labels = _simple_kmeans_2(embeddings)

    segments_info: List[Dict[str, Any]] = []
    audio_a: List[np.ndarray] = []
    audio_b: List[np.ndarray] = []
    pad = np.zeros(int(0.15 * sr), dtype=np.float32)

    for (s, e), lbl in zip(intervals, labels):
        speaker_name = "Speaker A" if lbl == 0 else "Speaker B"
        segments_info.append({
            "speaker": speaker_name,
            "start_sec": round(s / sr, 2),
            "end_sec": round(e / sr, 2),
            "duration_sec": round((e - s) / sr, 2),
        })
        if lbl == 0:
            audio_a.extend([y[s:e], pad])
        else:
            audio_b.extend([y[s:e], pad])

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="voxtrace_diar_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks: Dict[str, str] = {}
    if audio_a:
        out_a = out_dir / "speaker_A.wav"
        sf.write(str(out_a), np.concatenate(audio_a), sr)
        tracks["Speaker A"] = str(out_a)
    if audio_b:
        out_b = out_dir / "speaker_B.wav"
        sf.write(str(out_b), np.concatenate(audio_b), sr)
        tracks["Speaker B"] = str(out_b)

    return {
        "status": "ok",
        "num_speakers_detected": len(tracks),
        "segments": segments_info,
        "tracks": tracks,
    }