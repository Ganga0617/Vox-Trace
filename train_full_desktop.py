import os
import sys
import pandas as pd
import numpy as np
import joblib
import shap
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score

# Dynamic Desktop Path Resolution
DESKTOP_DIR = os.path.join(os.path.expanduser("~"), "Desktop")
PROJECT_DIR = os.path.join(DESKTOP_DIR, "VoxTrace")
DATASET_DIR = os.path.join(DESKTOP_DIR, "VoxTrace_Dataset")

sys.path.append(PROJECT_DIR)

from src.ml.extractor import ForensicExtractor
from src.core.config import MODEL_PATH

ASV_DIR = os.path.join(DATASET_DIR, "train", "flac")
ASV_PROTO = os.path.join(DATASET_DIR, "train", "ASVspoof2019.LA.cm.train.trn.md")
SYNTH_DIR = os.path.join(DATASET_DIR, "synthetic")
REAL_DIR = os.path.join(DATASET_DIR, "real")
REAL_EXTRA_DIR = os.path.join(DATASET_DIR, "real_extra")
CHECKPOINT_CSV = os.path.join(DATASET_DIR, "full_extracted_features.csv")

def get_all_audio_files(directory):
    if not os.path.exists(directory):
        return []
    exts = ('.wav', '.flac', '.mp3', '.m4a')
    found = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(exts):
                found.append(os.path.join(root, f))
    return found

def worker(item):
    path, label, source = item
    extractor = ForensicExtractor()
    feats = extractor.compute_features(path)
    if feats:
        feats['label'] = label
        feats['source'] = source
        feats['file_path'] = path
        return feats
    return None

def main():
    print("=" * 70)
    print("🎙️ VoxTrace Local Full Dataset Training Pipeline")
    print("=" * 70)

    work_queue = []
    
    # 1. Collect files from subdirectories
    print("📂 Indexing files from local dataset folders...")
    for p in get_all_audio_files(REAL_DIR):
        work_queue.append((p, 0, 'VCTK'))
    for p in get_all_audio_files(REAL_EXTRA_DIR):
        work_queue.append((p, 0, 'ATCK_Extra'))
    for p in get_all_audio_files(SYNTH_DIR):
        work_queue.append((p, 1, 'Synthetic'))

    if os.path.exists(ASV_PROTO):
        with open(ASV_PROTO, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    file_id, label_str = parts[1], parts[-1]
                    flac_p = os.path.join(ASV_DIR, f"{file_id}.flac")
                    if os.path.exists(flac_p):
                        lbl = 0 if label_str == 'bonafide' else 1
                        work_queue.append((flac_p, lbl, 'ASVspoof'))

    print(f"✅ Found {len(work_queue)} valid audio files across all sources.")

    # 2. Extract Features using multi-core processing
    extracted = []
    cpu_cores = max(1, os.cpu_count() - 1)
    print(f"⚡ Starting extraction with {cpu_cores} parallel CPU workers...")

    with ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        futures = [executor.submit(worker, item) for item in work_queue]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting Features"):
            res = future.result()
            if res:
                extracted.append(res)
                if len(extracted) % 1000 == 0:
                    pd.DataFrame(extracted).to_csv(CHECKPOINT_CSV, index=False)

    df = pd.DataFrame(extracted)
    df.to_csv(CHECKPOINT_CSV, index=False)
    print(f"\n💾 Feature extraction complete! Saved {len(df)} rows to {CHECKPOINT_CSV}")

    # 3. Model Training
    print("\n🧠 Training ExtraTrees Model...")
    feature_cols = [c for c in df.columns if c not in ['label', 'source', 'file_path']]
    X = df[feature_cols]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=22,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 4. Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Final Model Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['REAL', 'SYNTHETIC']))

    # 5. Save model package for app.py
    explainer = shap.TreeExplainer(model)
    package = {
        "model": model,
        "explainer": explainer,
        "feature_columns": feature_cols
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(package, MODEL_PATH)
    print(f"🎉 Model package saved successfully to: {MODEL_PATH}")

if __name__ == '__main__':
    main()