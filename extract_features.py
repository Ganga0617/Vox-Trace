import os
import sys
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# Ensure project root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import (
    REAL_DIR,
    SYNTHETIC_DIR,
    FEATURE_CHECKPOINT_CSV,
    ALLOWED_FORMATS,
    FEATURE_COLUMNS,
    NUM_CPU_WORKERS,
)
from src.ml.extractor import ForensicExtractor


def worker(item: tuple) -> dict | None:
    """Multiprocessing worker function to extract features for a single file item.

    Args:
        item (tuple): (file_path, label_id)

    Returns:
        dict | None: Dictionary of extracted features with label/metadata or None.
    """
    file_path, label = item
    try:
        extractor = ForensicExtractor()
        feats = extractor.compute_features(file_path)
        if feats:
            feats["label"] = label
            feats["file_path"] = str(file_path)
            return feats
    except Exception:
        return None
    return None


def main():
    print("=" * 75)
    print("🎙️ VoxTrace Batch Feature Extraction Pipeline (82,000+ Samples Target)")
    print("=" * 75)

    print(f"Target Real Directory      : {REAL_DIR}")
    print(f"Target Synthetic Directory : {SYNTHETIC_DIR}")
    print(f"Checkpoint Output Path     : {FEATURE_CHECKPOINT_CSV}")

    valid_exts = tuple(f.lower() for f in ALLOWED_FORMATS)

    # 1. Scan for Audio Files
    real_files = []
    if os.path.exists(REAL_DIR):
        for root, _, files in os.walk(REAL_DIR):
            for f in files:
                if f.lower().endswith(valid_exts):
                    real_files.append(os.path.join(root, f))

    synth_files = []
    if os.path.exists(SYNTHETIC_DIR):
        for root, _, files in os.walk(SYNTHETIC_DIR):
            for f in files:
                if f.lower().endswith(valid_exts):
                    synth_files.append(os.path.join(root, f))

    print(f"Found Real Audio Files      : {len(real_files):,}")
    print(f"Found Synthetic Audio Files : {len(synth_files):,}")

    all_items = [(f, 0) for f in real_files] + [(f, 1) for f in synth_files]
    if not all_items:
        print("❌ No valid audio files found! Check dataset directory paths in config.py.")
        return

    # 2. Handle Resumption if Checkpoint CSV already exists
    already_processed = set()
    if os.path.exists(FEATURE_CHECKPOINT_CSV):
        try:
            existing_df = pd.read_csv(FEATURE_CHECKPOINT_CSV, usecols=["file_path"])
            already_processed = set(existing_df["file_path"].tolist())
            print(f"🔄 Existing checkpoint detected. Skipping {len(already_processed):,} already extracted samples.")
        except Exception as e:
            print(f"⚠️ Could not parse existing checkpoint file ({e}). Starting fresh.")

    pending_items = [item for item in all_items if item[0] not in already_processed]
    total_pending = len(pending_items)

    if total_pending == 0:
        print("✅ All 82,000+ files are already processed and present in the CSV checkpoint!")
        return

    print(f"\n🚀 Extracting acoustic features for {total_pending:,} pending samples using {NUM_CPU_WORKERS} CPU cores...")

    # 3. Parallel Batch Extraction with Periodic Disk Flushing
    BATCH_SAVE_SIZE = 2500  # Flush to disk every 2,500 processed files
    extracted_buffer = []
    processed_count = 0
    os.makedirs(os.path.dirname(FEATURE_CHECKPOINT_CSV), exist_ok=True)

    with ProcessPoolExecutor(max_workers=NUM_CPU_WORKERS) as executor:
        futures = {executor.submit(worker, item): item for item in pending_items}

        for future in tqdm(as_completed(futures), total=total_pending, desc="Extracting Features"):
            res = future.result()
            if res:
                extracted_buffer.append(res)
                processed_count += 1

            # Flush batch to CSV to safeguard memory and progress
            if len(extracted_buffer) >= BATCH_SAVE_SIZE:
                batch_df = pd.DataFrame(extracted_buffer)
                
                # Enforce feature order
                ordered_cols = [col for col in FEATURE_COLUMNS if col in batch_df.columns]
                ordered_cols.extend(["label", "file_path"])
                batch_df = batch_df[ordered_cols]

                write_header = not os.path.exists(FEATURE_CHECKPOINT_CSV)
                batch_df.to_csv(FEATURE_CHECKPOINT_CSV, mode="a", index=False, header=write_header)
                extracted_buffer.clear()

    # Save remaining items in buffer
    if extracted_buffer:
        batch_df = pd.DataFrame(extracted_buffer)
        ordered_cols = [col for col in FEATURE_COLUMNS if col in batch_df.columns]
        ordered_cols.extend(["label", "file_path"])
        batch_df = batch_df[ordered_cols]

        write_header = not os.path.exists(FEATURE_CHECKPOINT_CSV)
        batch_df.to_csv(FEATURE_CHECKPOINT_CSV, mode="a", index=False, header=write_header)
        extracted_buffer.clear()

    print(f"\n✅ Feature extraction complete! Processed dataset checkpoint stored at:")
    print(f"   {FEATURE_CHECKPOINT_CSV}")


if __name__ == "__main__":
    main()