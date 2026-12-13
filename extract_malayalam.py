#!/usr/bin/env python3
import os
import sys
import glob
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import (
    ML_REAL_DIR,
    ML_SYNTH_DIR,
    MALAYALAM_FEATURE_CSV,
    FEATURE_COLUMNS,
    NUM_CPU_WORKERS,
)
from src.ml.extractor import ForensicExtractor

def worker_task(item):
    file_path, label = item
    extractor = ForensicExtractor()
    feats = extractor.compute_features(file_path)
    if feats:
        feats["label"] = int(label)
        feats["language"] = "malayalam"
        feats["file_path"] = str(file_path)
        return feats
    return None

def main():
    print("=" * 75)
    print("🎙️ VoxTrace Day 2: Malayalam Feature Extraction (314 Features)")
    print("=" * 75)

    valid_exts = (".wav", ".mp3", ".flac", ".m4a")
    real_files = [f for f in glob.glob(str(ML_REAL_DIR / "*.*")) if f.lower().endswith(valid_exts)]
    synth_files = [f for f in glob.glob(str(ML_SYNTH_DIR / "*.*")) if f.lower().endswith(valid_exts)]

    print(f"📁 Real Malayalam Found      : {len(real_files)} clips (Expected: ~1992)")
    print(f"📁 Synthetic Malayalam Found : {len(synth_files)} clips (Expected: ~1992)")

    if len(real_files) == 0 and len(synth_files) == 0:
        raise FileNotFoundError(
            f"No Malayalam audio found in:\n  {ML_REAL_DIR}\n  {ML_SYNTH_DIR}\n"
            f"Please check that the folder names and paths exist."
        )

    queue = [(f, 0) for f in real_files] + [(f, 1) for f in synth_files]
    print(f"⚡ Total Queue: {len(queue)} files across {NUM_CPU_WORKERS} parallel CPU workers...")

    results = []
    with ProcessPoolExecutor(max_workers=NUM_CPU_WORKERS) as executor:
        futures = [executor.submit(worker_task, item) for item in queue]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting Malayalam Biometrics"):
            res = fut.result()
            if res:
                results.append(res)

    df_malayalam = pd.DataFrame(results)

    # Reorder columns to ensure exact alignment
    meta_cols = ["file_path", "language", "label"]
    ordered_cols = [c for c in FEATURE_COLUMNS if c in df_malayalam.columns] + meta_cols
    df_malayalam = df_malayalam[ordered_cols]

    MALAYALAM_FEATURE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_malayalam.to_csv(MALAYALAM_FEATURE_CSV, index=False)

    print("\n" + "=" * 75)
    print(f"✅ Malayalam Extraction Complete!")
    print(f"   Saved rows    : {len(df_malayalam)}")
    print(f"   Feature count : {len(FEATURE_COLUMNS)} acoustic features + metadata")
    print(f"   Output file   : {MALAYALAM_FEATURE_CSV}")
    print("=" * 75)

if __name__ == "__main__":
    main()