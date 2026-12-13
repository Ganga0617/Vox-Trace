import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import ExtraTreesClassifier
import lightgbm as lgb
from src.core.config import FEATURE_CHECKPOINT_CSV, MODEL_PATH

def main():
    print("=" * 70)
    print("🧠 VoxTrace High-Precision Training Engine")
    print("=" * 70)

    if not os.path.exists(FEATURE_CHECKPOINT_CSV):
        print(f"❌ Feature CSV not found at {FEATURE_CHECKPOINT_CSV}. Run extract_features.py first!")
        return

    df = pd.read_csv(FEATURE_CHECKPOINT_CSV)
    print(f"Loaded {len(df):,} processed samples.")

    # 1. Feature / Target Separation
    drop_cols = ['label', 'file_path']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['label'].values

    print(f"Class Balance: {np.bincount(y)} (0: Real, 1: Synthetic)")

    # 2. Train-Test Split (80/20 Stratified)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. Regularized LightGBM Classifier (Prevents Overfitting)
    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,             # Prevents overfitting
        min_child_samples=50,    # Regularization
        reg_alpha=0.1,           # L1 Regularization
        reg_lambda=1.0,          # L2 Regularization
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    print("\n⚡ Training regularized LightGBM model...")
    clf.fit(X_train, y_train)

    # 4. Evaluation
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("\n" + "=" * 50)
    print("📊 MODEL EVALUATION METRICS")
    print("=" * 50)
    print(f"  Accuracy  : {acc * 100:.2f}%")
    print(f"  Precision : {prec * 100:.2f}%")
    print(f"  Recall    : {rec * 100:.2f}%")
    print(f"  F1-Score  : {f1 * 100:.2f}%")
    print(f"  ROC-AUC   : {auc * 100:.2f}%")
    print("=" * 50)

    if acc >= 0.97 and prec >= 0.97 and rec >= 0.97 and f1 >= 0.97:
        print("✅ SUCCESS: Target metrics (>97%) achieved across all criteria!")
    else:
        print("⚠️ Warning: Model did not clear the 97% threshold on all metrics.")

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Real', 'Synthetic']))

    # 5. Save Artifacts
    model_artifact = {
        'model': clf,
        'feature_names': list(X.columns)
    }
    joblib.dump(model_artifact, MODEL_PATH)
    print(f"\n💾 Model successfully serialized and saved to:\n   {MODEL_PATH}")

if __name__ == "__main__":
    main()