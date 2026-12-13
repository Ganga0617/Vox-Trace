#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import (
    ENGLISH_FEATURE_CSV,
    MALAYALAM_FEATURE_CSV,
    COMBINED_FEATURE_PARQUET,
    FEATURE_COLUMNS,
)

def main():
    print("=" * 75)
    print("🔗 VoxTrace Day 2: Matrix Concatenation & Schema Alignment")
    print("=" * 75)

    if not Path(ENGLISH_FEATURE_CSV).exists():
        raise FileNotFoundError(f"English features not found at: {ENGLISH_FEATURE_CSV}")
    if not Path(MALAYALAM_FEATURE_CSV).exists():
        raise FileNotFoundError(f"Malayalam features not found at: {MALAYALAM_FEATURE_CSV}. Run extract_malayalam.py first!")

    print(f"Reading English feature matrix: {ENGLISH_FEATURE_CSV}")
    df_eng = pd.read_csv(ENGLISH_FEATURE_CSV)
    print(f"  └── Loaded {len(df_eng):,} English samples.")

    print(f"Reading Malayalam feature matrix: {MALAYALAM_FEATURE_CSV}")
    df_mal = pd.read_csv(MALAYALAM_FEATURE_CSV)
    print(f"  └── Loaded {len(df_mal):,} Malayalam samples.")

    # 1. Normalize labels in both sets (handle string vs int)
    for df_curr in [df_eng, df_mal]:
        if df_curr["label"].dtype == "object":
            df_curr["label"] = df_curr["label"].map(
                {"real": 0, "synthetic": 1, "REAL": 0, "SYNTHETIC": 1, "0": 0, "1": 1}
            ).fillna(0).astype(int)
        else:
            df_curr["label"] = df_curr["label"].astype(int)

    # 2. Add language tagging if missing
    if "language" not in df_eng.columns:
        df_eng["language"] = "english"
    if "language" not in df_mal.columns:
        df_mal["language"] = "malayalam"

    # 3. Align both DataFrames to the exact 314 FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        if col not in df_eng.columns:
            df_eng[col] = 0.0
        if col not in df_mal.columns:
            df_mal[col] = 0.0

    target_columns = FEATURE_COLUMNS + ["language", "label"]
    df_eng_aligned = df_eng[target_columns].fillna(0.0)
    df_mal_aligned = df_mal[target_columns].fillna(0.0)

    # 4. Concatenate matrices
    df_combined = pd.concat([df_eng_aligned, df_mal_aligned], ignore_index=True)

    # 5. Export to Parquet (Day 2 Deliverable)
    COMBINED_FEATURE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df_combined.to_parquet(COMBINED_FEATURE_PARQUET, engine="pyarrow", index=False)

    print("\n" + "=" * 75)
    print("✅ Subtask 2 Complete: Combined Multilingual Matrix Ready!")
    print(f"   Total Samples   : {len(df_combined):,} rows")
    print(f"   English Samples : {len(df_eng):,}")
    print(f"   Malayalam Samples: {len(df_mal):,}")
    print(f"   Feature Columns : {len(FEATURE_COLUMNS)} features")
    print(f"   Saved to        : {COMBINED_FEATURE_PARQUET}")
    print("=" * 75)

if __name__ == "__main__":
    main()