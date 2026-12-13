#!/usr/bin/env python3
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

ROOT_DIR = Path(__file__).resolve().parent
MALAYALAM_CSV = ROOT_DIR / "data" / "malayalam_features.csv"
OUTPUT_MODEL = ROOT_DIR / "src" / "ml" / "models" / "forensic_model_malayalam.joblib"
OUTPUT_MODEL_ALT = ROOT_DIR / "models" / "forensic_model_malayalam.joblib"

print("=" * 70)
print("[VoxTrace] Training Dedicated Malayalam Forensic Expert Model")
print("=" * 70)

if not MALAYALAM_CSV.exists():
    raise FileNotFoundError(f"Feature table not found at: {MALAYALAM_CSV}")

df = pd.read_csv(MALAYALAM_CSV)

# Extract features and targets cleanly
drop_cols = ["file_path", "source", "label", "language"]
feature_cols = [c for c in df.columns if c not in drop_cols]
X = df[feature_cols].fillna(0.0)

# Normalize labels
if df["label"].dtype == "object":
    y = df["label"].map({"real": 0, "synthetic": 1, "REAL": 0, "SYNTHETIC": 1, "0": 0, "1": 1}).fillna(0).astype(int).values
else:
    y = df["label"].astype(int).values

print(f"Loaded {len(X)} Malayalam clips (Real: {np.sum(y==0)}, Synth: {np.sum(y==1)})")

# Stratified split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train LightGBM with synthetic misclassification penalization
clf = lgb.LGBMClassifier(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=6,
    scale_pos_weight=1.5,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

clf.fit(X_train_scaled, y_train)

# Evaluate
y_probs = clf.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_probs >= 0.50).astype(int)

acc = accuracy_score(y_test, y_pred)
print(f"\n[SUCCESS] Malayalam Holdout Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["Real", "Synthetic"]))

# Package artifact
pkg = {
    "model": clf,
    "scaler": scaler,
    "feature_columns": feature_cols,
    "threshold": 0.50,
    "classes": [0, 1]
}

OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pkg, OUTPUT_MODEL)

OUTPUT_MODEL_ALT.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pkg, OUTPUT_MODEL_ALT)

print(f"Model successfully saved to:")
print(f"  -> {OUTPUT_MODEL}")
print(f"  -> {OUTPUT_MODEL_ALT}")