import os
from pathlib import Path

# ==========================================
# 1. BASE & SYSTEM PATHS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "uploads"
LOGS_DIR = BASE_DIR / "logs"
DATABASE_DIR = BASE_DIR / "database"

# Dynamically resolve whether 'model' or 'models' folder exists
if (SRC_DIR / "ml" / "model").exists():
    MODEL_DIR = SRC_DIR / "ml" / "model"
else:
    MODEL_DIR = SRC_DIR / "ml" / "models"

MODEL_PATH = MODEL_DIR / "forensic_model.joblib"
BACKUP_MODEL_PATH = MODEL_DIR / "forensic_model_v1_english_backup.joblib"

# Automatically create all required runtime directories
for dir_path in [UPLOAD_DIR, LOGS_DIR, DATABASE_DIR, DATA_DIR, MODEL_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. DATASET & CHECKPOINT PATHS
# ==========================================
DATASET_BASE_DIR = Path(r"C:\Users\DELL\Downloads\VoxTrace_Dataset (1)\VoxTrace_Dataset_80k")

# English Audio Directories (40k Real / 40k Synthetic)
REAL_DIR = DATASET_BASE_DIR / "real"
SYNTHETIC_DIR = DATASET_BASE_DIR / "synthetic"

# Malayalam Audio Directories (1,992 Real / 1,992 Synthetic)
ML_REAL_DIR = DATASET_BASE_DIR / "malayalam" / "real"
ML_SYNTH_DIR = DATASET_BASE_DIR / "malayalam" / "synthetic"

# Feature CSV & Parquet Paths (Preserves Progress & Resolves ImportError)
possible_eng_csvs = [
    BASE_DIR / "extracted_features_80k.csv",
    BASE_DIR / "features.csv",
    DATA_DIR / "features.csv",
    DATA_DIR / "extracted_features_80k.csv"
]
ENGLISH_FEATURE_CSV = next((p for p in possible_eng_csvs if p.exists()), BASE_DIR / "extracted_features_80k.csv")
ENGLISH_FEATURE_BACKUP_CSV = BASE_DIR / "extracted_features_80k_backup.csv"

# Central checkpoint definition used across trainer, merge, and extractor modules
FEATURE_CHECKPOINT_CSV = DATA_DIR / "features.csv"
MALAYALAM_FEATURE_CSV = DATA_DIR / "malayalam_features.csv"
COMBINED_FEATURE_PARQUET = DATA_DIR / "combined_multilingual_features.parquet"

# ==========================================
# 3. APPLICATION UI SETTINGS
# ==========================================
APP_TITLE = "VoxTrace - Forensic Voice Verification"
APP_ICON = "🎙️"
LAYOUT = "wide"

# ==========================================
# 4. AUDIO PROCESSING SETTINGS
# ==========================================
SAMPLE_RATE = 16000
MIN_DURATION_SEC = 0.5
TARGET_DURATION_SEC = 3.0
MAX_FILE_SIZE_MB = 50
ALLOWED_FORMATS = [".wav", ".mp3", ".flac", ".m4a"]
TRIM_TOP_DB = 25
SILENCE_TOP_DB = 25
NUM_CPU_WORKERS = max(1, (os.cpu_count() or 4) - 1)

# ==========================================
# 5. MODEL ARCHITECTURE & DYNAMIC 3-ZONE TRIAGE
# ==========================================
MODEL_TYPE = "LightGBM"
DEFAULT_DECISION_THRESHOLD = 0.50

# Dynamic 3-Zone Forensic Triage Thresholds (Option 2 Method)
TRIAGE_THRESHOLDS = {
    "REAL_UPPER_BOUND": 0.35,        # <= 0.35 -> High Confidence REAL (Human)
    "UNCERTAIN_BOUND": (0.35, 0.65), # 0.35 - 0.65 -> UNCERTAIN / Forensic Review
    "SYNTHETIC_LOWER_BOUND": 0.65    # >= 0.65 -> High Confidence SYNTHETIC (AI/TTS)
}

TARGET_METRICS = {
    "accuracy": 0.98,
    "precision": 0.99,
    "recall": 0.98,
    "f1_score": 0.985,
    "specificity": 0.99
}

CONFIDENCE_THRESHOLDS = {
    "high_confidence": 0.90,
    "moderate_confidence": 0.70,
    "low_confidence": 0.50
}

VERDICT_LABELS = {
    0: "REAL",
    1: "SYNTHETIC",
    -1: "UNCERTAIN / INCONCLUSIVE"
}

# ==========================================
# 6. UNIFIED 314-FEATURE EXTRACTION SCHEMA
# ==========================================
N_MFCC = 40
N_LFCC = 20

FEATURE_COLUMNS = []

# 1. MFCC Features (80 features: Means & Stds)
for i in range(1, N_MFCC + 1):
    FEATURE_COLUMNS.extend([f"mfcc_{i}_mean", f"mfcc_{i}_std"])

# 2. MFCC Delta Features (80 features: 1st Order Velocity)
for i in range(1, N_MFCC + 1):
    FEATURE_COLUMNS.extend([f"delta_{i}_mean", f"delta_{i}_std"])

# 3. MFCC Delta-Delta Features (80 features: 2nd Order Acceleration)
for i in range(1, N_MFCC + 1):
    FEATURE_COLUMNS.extend([f"delta2_{i}_mean", f"delta2_{i}_std"])

# 4. LFCC Features (40 features: Linear Filterbank Approximations)
for i in range(1, N_LFCC + 1):
    FEATURE_COLUMNS.extend([f"lfcc_{i}_mean", f"lfcc_{i}_std"])

# 5. Parselmouth / Praat Glottal Biometrics (8 features)
FEATURE_COLUMNS.extend([
    "jitter_local", "jitter_local_absolute", "jitter_rap", "jitter_ppq5",
    "shimmer_local", "shimmer_local_db", "shimmer_apq3", "shimmer_apq5"
])

# 6. Fast YIN Pitch, Glottal Dynamics, Energy, & HNR (12 features)
FEATURE_COLUMNS.extend([
    "pitch_mean", "pitch_std", "pitch_range", "pitch_min", "pitch_max", "voiced_ratio",
    "energy_mean", "energy_std", "delta_var", "delta_var_std", "hnr_mean", "hnr_std"
])

# 7. Time-Domain, Spectral Contrast, Slope & Flux (14 features)
FEATURE_COLUMNS.extend([
    "zcr_mean", "zcr_std",
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_rolloff_mean", "spectral_rolloff_std",
    "spectral_bandwidth_mean", "spectral_bandwidth_std",
    "spectral_flatness_mean", "spectral_flatness_std",
    "spectral_contrast_mean", "spectral_contrast_std",
    "spectral_slope", "spectral_flux"
])

# Enforce strictly 314 dimensions
assert len(FEATURE_COLUMNS) == 314, f"CRITICAL ERROR: Feature vector length is {len(FEATURE_COLUMNS)}, expected exactly 314!"