#!/usr/bin/env python3
"""
VoxTrace Day 15: Dual-Expert Model Quantization & On-Device ONNX Export
Location: scripts/export_to_onnx.py
Purpose:
  1. Exports both language-routed LightGBM experts with fused StandardScaler:
     - models/voxtrace_english.onnx   (from forensic_model_v1_english_backup.joblib)
     - models/voxtrace_malayalam.onnx (from forensic_model_malayalam.joblib)
  2. Runs a 100-sample parity check (Max probability divergence < 1e-5).
  3. Benchmarks single-thread CPU inference latency (Mean latency < 45 ms).
  4. Saves automated Markdown & JSON reports to benchmarks/.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# 1. PROJECT ROOT & CONFIG RESOLUTION
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import (
    BACKUP_MODEL_PATH,
    ENGLISH_FEATURE_CSV,
    FEATURE_COLUMNS,
    MALAYALAM_FEATURE_CSV,
    MODEL_DIR,
    MODEL_PATH,
)

# Output paths
ONNX_OUT_DIR = ROOT_DIR / "models"
BENCHMARK_DIR = ROOT_DIR / "benchmarks"
ONNX_OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

REPORT_MD_PATH = BENCHMARK_DIR / "day15_onnx_report.md"
REPORT_JSON_PATH = BENCHMARK_DIR / "day15_onnx_report.json"

# Day 15 Target Thresholds
MAX_SIZE_MB = 12.0
MAX_DIVERGENCE = 1e-5  # 0.00001
MAX_MEAN_LATENCY_MS = 45.0
NUM_PARITY_SAMPLES = 100
NUM_WARMUP_RUNS = 20
NUM_BENCHMARK_RUNS = 200

# Register LightGBM converter with skl2onnx so Pipeline(scaler -> lgbm) exports cleanly
update_registered_converter(
    lgb.LGBMClassifier,
    "LightGbmLGBMClassifier",
    calculate_linear_classifier_output_shapes,
    convert_lightgbm,
    options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
)


# ---------------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def resolve_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path and path.exists():
            return path
    return None


def to_json_safe_list(values: list) -> list:
    """Converts NumPy scalar values (e.g., int32/int64/float32) to native Python types."""
    safe = []
    for v in values:
        if isinstance(v, np.integer):
            safe.append(int(v))
        elif isinstance(v, np.floating):
            safe.append(float(v))
        elif isinstance(v, np.bool_):
            safe.append(bool(v))
        elif isinstance(v, (int, float, bool, str)) or v is None:
            safe.append(v)
        else:
            safe.append(str(v))
    return safe


def load_sample_matrix(
    csv_path: Path | None,
    feature_cols: list[str],
    n_samples: int = 100,
) -> tuple[np.ndarray, str]:
    """Loads up to n_samples real feature rows as float32, falling back to synthetic vectors."""
    if csv_path and csv_path.exists():
        try:
            df = pd.read_csv(csv_path, nrows=max(n_samples * 5, 500))
            # Align all columns in one operation to avoid DataFrame fragmentation warnings
            df = df.reindex(columns=feature_cols, fill_value=0.0)
            X = df.fillna(0.0).to_numpy(dtype=np.float32)
            if len(X) >= n_samples:
                idx = np.linspace(0, len(X) - 1, num=n_samples, dtype=int)
                return X[idx], f"Real CSV ({csv_path.name})"
            if len(X) > 0:
                reps = int(np.ceil(n_samples / len(X)))
                return np.tile(X, (reps, 1))[:n_samples], f"Real CSV ({csv_path.name}, tiled)"
        except Exception as exc:
            print(f"    [!] Could not read {csv_path.name}: {exc}. Using synthetic float32 samples.")

    rng = np.random.default_rng(42)
    X_synth = rng.normal(loc=0.0, scale=1.0, size=(n_samples, len(feature_cols))).astype(np.float32)
    return X_synth, "Synthetic float32 (CSV not found locally)"


def load_model_package(joblib_path: Path) -> tuple[object, object | None, list[str], list]:
    """Deserializes VoxTrace model dictionary or wraps raw estimator."""
    artifact = joblib.load(joblib_path)
    if isinstance(artifact, dict) and "model" in artifact:
        model = artifact["model"]
        scaler = artifact.get("scaler", None)
        feat_cols = list(artifact.get("feature_columns", FEATURE_COLUMNS))
        classes = list(artifact.get("classes", getattr(model, "classes_", [0, 1])))
        return model, scaler, feat_cols, classes
    return artifact, None, list(FEATURE_COLUMNS), list(getattr(artifact, "classes_", [0, 1]))


def export_and_verify_expert(
    name: str,
    joblib_path: Path,
    onnx_output_path: Path,
    csv_path: Path | None,
) -> dict:
    """Exports a single expert (.joblib -> .onnx) with fused scaler and verifies parity + latency."""
    print("\n" + "-" * 72)
    print(f"Expert: {name}")
    print(f"  Source .joblib : {joblib_path}")
    print(f"  Target .onnx   : {onnx_output_path}")

    model, scaler, feat_cols, classes = load_model_package(joblib_path)
    n_features = len(feat_cols)
    print(f"  Features       : {n_features} | Scaler fused: {'Yes' if scaler is not None else 'No'}")

    # Build unified sklearn Pipeline so ONNX graph executes scaler + LightGBM in one call
    steps = []
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(("classifier", model))
    pipeline = Pipeline(steps)

    # Convert to ONNX with zipmap=False (outputs float32 tensor [N, 2])
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    options = {id(model): {"zipmap": False}}
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_type,
        options=options,
        target_opset={"": 15, "ai.onnx.ml": 3},
    )

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(onnx_output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    size_bytes = onnx_output_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    # Prepare 100 test vectors
    X_test, data_source = load_sample_matrix(csv_path, feat_cols, NUM_PARITY_SAMPLES)

    # Reference probabilities from original .joblib pipeline (with feature names if scaler expects them)
    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        df_test = pd.DataFrame(X_test, columns=feat_cols)
        joblib_probs = pipeline.predict_proba(df_test).astype(np.float64)
    else:
        joblib_probs = pipeline.predict_proba(X_test).astype(np.float64)

    # Single-thread ONNX Runtime session (simulates mobile CPU budget)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(onnx_output_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    prob_output_name = session.get_outputs()[1].name  # Output[0]=label, Output[1]=probabilities

    # Run 100-sample parity check
    onnx_probs = session.run([prob_output_name], {input_name: X_test})[0].astype(np.float64)
    abs_diff = np.abs(joblib_probs - onnx_probs)
    max_div = float(np.max(abs_diff))
    mean_div = float(np.mean(abs_diff))

    # Benchmark single-sample, single-thread CPU latency
    single_sample = X_test[:1]
    for _ in range(NUM_WARMUP_RUNS):
        session.run([prob_output_name], {input_name: single_sample})

    latencies_ms = []
    for _ in range(NUM_BENCHMARK_RUNS):
        t0 = time.perf_counter()
        session.run([prob_output_name], {input_name: single_sample})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    mean_lat = float(np.mean(lat_arr))
    p50_lat = float(np.percentile(lat_arr, 50))
    p95_lat = float(np.percentile(lat_arr, 95))
    p99_lat = float(np.percentile(lat_arr, 99))

    pass_size = bool(size_mb < MAX_SIZE_MB)
    pass_div = bool(max_div < MAX_DIVERGENCE)
    pass_lat = bool(mean_lat < MAX_MEAN_LATENCY_MS)

    print(f"  Parity Data    : {data_source} ({NUM_PARITY_SAMPLES} samples)")
    print(f"  Model Size     : {size_mb:.3f} MB (< {MAX_SIZE_MB:.0f} MB)      [{'PASS' if pass_size else 'FAIL'}]")
    print(f"  Max Divergence : {max_div:.8f} (< {MAX_DIVERGENCE:.5f}) [{'PASS' if pass_div else 'FAIL'}]")
    print(f"  Mean Divergence: {mean_div:.8f}")
    print(f"  Mean Latency   : {mean_lat:.3f} ms (< {MAX_MEAN_LATENCY_MS:.0f} ms)     [{'PASS' if pass_lat else 'FAIL'}]")
    print(f"  Latency p50/p95/p99 : {p50_lat:.3f} / {p95_lat:.3f} / {p99_lat:.3f} ms")

    return {
        "expert": name,
        "source_joblib": str(joblib_path.relative_to(ROOT_DIR)) if joblib_path.is_relative_to(ROOT_DIR) else str(joblib_path),
        "output_onnx": str(onnx_output_path.relative_to(ROOT_DIR)),
        "feature_count": int(n_features),
        "scaler_fused": bool(scaler is not None),
        "classes": to_json_safe_list(classes),
        "parity_data_source": data_source,
        "parity_samples": int(NUM_PARITY_SAMPLES),
        "size_mb": round(float(size_mb), 4),
        "max_divergence": max_div,
        "mean_divergence": mean_div,
        "mean_latency_ms": round(mean_lat, 4),
        "p50_latency_ms": round(p50_lat, 4),
        "p95_latency_ms": round(p95_lat, 4),
        "p99_latency_ms": round(p99_lat, 4),
        "checks": {
            "size_ok": pass_size,
            "parity_ok": pass_div,
            "latency_ok": pass_lat,
        },
    }


def write_reports(results: list[dict], total_size_mb: float, all_passed: bool) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    worst_div = float(max(r["max_divergence"] for r in results))
    worst_lat = float(max(r["mean_latency_ms"] for r in results))

    payload = {
        "timestamp": timestamp,
        "day": "Day 15 - Model Quantization & On-Device ONNX Export",
        "targets": {
            "max_size_mb": MAX_SIZE_MB,
            "max_divergence": MAX_DIVERGENCE,
            "max_mean_latency_ms": MAX_MEAN_LATENCY_MS,
        },
        "combined_size_mb": round(float(total_size_mb), 4),
        "worst_max_divergence": worst_div,
        "worst_mean_latency_ms": round(worst_lat, 4),
        "all_passed": bool(all_passed),
        "experts": results,
    }
    REPORT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# VoxTrace Day 15: ONNX Export Parity & Latency Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Overall Status:** {'PASS' if all_passed else 'FAIL'}",
        f"- **Combined ONNX Size:** {total_size_mb:.3f} MB (target `< {MAX_SIZE_MB:.0f} MB`)",
        f"- **Worst Max Divergence:** {worst_div:.8f} (target `< {MAX_DIVERGENCE:.5f}`)",
        f"- **Worst Mean CPU Latency (1 thread):** {worst_lat:.3f} ms (target `< {MAX_MEAN_LATENCY_MS:.0f} ms`)",
        "",
        "## Per-Expert Benchmark Summary",
        "",
        "| Expert | ONNX File | Features | Scaler Fused | Size (MB) | Max Divergence | Mean Latency (ms) | p50 / p95 / p99 (ms) | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        ok = all(r["checks"].values())
        md_lines.append(
            f"| {r['expert']} | `{r['output_onnx']}` | {r['feature_count']} | "
            f"{'Yes' if r['scaler_fused'] else 'No'} | {r['size_mb']:.3f} | "
            f"{r['max_divergence']:.8f} | {r['mean_latency_ms']:.3f} | "
            f"{r['p50_latency_ms']:.3f} / {r['p95_latency_ms']:.3f} / {r['p99_latency_ms']:.3f} | "
            f"{'PASS' if ok else 'FAIL'} |"
        )
    REPORT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. MAIN EXECUTION
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 72)
    print("VoxTrace Day 15: Dual-Expert ONNX Export, Parity & Latency Benchmark")
    print("=" * 72)

    eng_path = resolve_first_existing([
        Path(BACKUP_MODEL_PATH),
        MODEL_DIR / "forensic_model_v1_english_backup.joblib",
        ROOT_DIR / "src" / "ml" / "model" / "forensic_model_v1_english_backup.joblib",
        ROOT_DIR / "src" / "ml" / "models" / "forensic_model_v1_english_backup.joblib",
        Path(MODEL_PATH),
    ])
    mal_path = resolve_first_existing([
        MODEL_DIR / "forensic_model_malayalam.joblib",
        ROOT_DIR / "src" / "ml" / "model" / "forensic_model_malayalam.joblib",
        ROOT_DIR / "src" / "ml" / "models" / "forensic_model_malayalam.joblib",
    ])

    if not eng_path or not mal_path:
        print(f"[FAIL] Missing required model file(s): English={eng_path}, Malayalam={mal_path}")
        sys.exit(1)

    results = [
        export_and_verify_expert(
            name="English Expert (80k)",
            joblib_path=eng_path,
            onnx_output_path=ONNX_OUT_DIR / "voxtrace_english.onnx",
            csv_path=Path(ENGLISH_FEATURE_CSV),
        ),
        export_and_verify_expert(
            name="Malayalam Expert",
            joblib_path=mal_path,
            onnx_output_path=ONNX_OUT_DIR / "voxtrace_malayalam.onnx",
            csv_path=Path(MALAYALAM_FEATURE_CSV),
        ),
    ]

    total_size_mb = float(sum(r["size_mb"] for r in results))
    worst_div = float(max(r["max_divergence"] for r in results))
    worst_lat = float(max(r["mean_latency_ms"] for r in results))

    combined_size_ok = bool(total_size_mb < MAX_SIZE_MB)
    all_passed = bool(combined_size_ok and all(all(r["checks"].values()) for r in results))

    write_reports(results, total_size_mb, all_passed)

    print("\n" + "=" * 72)
    print("DAY 15 PROOF-OF-WORK SUMMARY")
    print("=" * 72)
    print(f"Combined ONNX size         : {total_size_mb:.3f} MB (< {MAX_SIZE_MB:.0f} MB) [{'PASS' if combined_size_ok else 'FAIL'}]")
    print(f"Max probability divergence : {worst_div:.8f} (< {MAX_DIVERGENCE:.5f}) [{'PASS' if worst_div < MAX_DIVERGENCE else 'FAIL'}]")
    print(f"Mean CPU latency           : {worst_lat:.3f} ms (< {MAX_MEAN_LATENCY_MS:.0f} ms) [{'PASS' if worst_lat < MAX_MEAN_LATENCY_MS else 'FAIL'}]")
    print(f"Reports saved              : {REPORT_MD_PATH.name}, {REPORT_JSON_PATH.name}")
    print("=" * 72)

    if not all_passed:
        print("[FAIL] One or more Day 15 checks did not meet target thresholds.")
        sys.exit(1)
    print("[PASS] All Day 15 ONNX export, parity, and latency targets passed!")


if __name__ == "__main__":
    main()