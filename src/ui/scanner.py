"""
VoxTrace CLI Scanner
Batch-process audio files for investigators and researchers.
"""

import sys
import os
import argparse
import json
import csv
from datetime import datetime
from pathlib import Path

# Dynamically add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.extractor import ForensicExtractor
from src.core.config import ALLOWED_FORMATS, CONFIDENCE_THRESHOLDS
from src.core.utils import validate_audio_file

# Import unified inference engine
try:
    from src.ml.inference import ForensicInferenceEngine as InferenceEngine
except ImportError:
    try:
        from src.ml.inference import InferenceEngine
    except ImportError:
        from src.ml.inference import VoxTraceInference as InferenceEngine


def scan_file(file_path: str, extractor: ForensicExtractor, inference_engine) -> dict | None:
    """Analyze a single audio file with dynamic engine compatibility."""
    is_valid, error_msg = validate_audio_file(file_path)
    if not is_valid:
        print(f"   [!] Skipping {file_path}: {error_msg}")
        return None

    # Predict directly via audio path or feature extraction fallback
    try:
        result = inference_engine.predict(file_path)
    except Exception:
        try:
            features = extractor.compute_features(file_path)
            if features is None:
                return None
            if hasattr(inference_engine, "predict_features"):
                result = inference_engine.predict_features(features)
            else:
                result = inference_engine.predict(features)
        except Exception as e:
            print(f"   [!] Error analyzing {file_path}: {e}")
            return None

    if not result or "error" in result:
        err = result.get("error", "Unknown error during inference.") if result else "Inference failed."
        print(f"   [!] Error analyzing {file_path}: {err}")
        return None

    # Standardize confidence handling
    raw_conf = result.get("confidence", 0.0)
    conf_decimal = raw_conf / 100.0 if raw_conf > 1.0 else raw_conf

    # Assign confidence band based on threshold
    if conf_decimal >= CONFIDENCE_THRESHOLDS.get("high_confidence", 0.90):
        confidence_band = "HIGH"
    elif conf_decimal >= CONFIDENCE_THRESHOLDS.get("moderate_confidence", 0.70):
        confidence_band = "MODERATE"
    else:
        confidence_band = "LOW"

    # Extract feature metrics for summary report
    features_dict = result.get("features", {})
    delta_var = round(float(features_dict.get("delta_var", 0.0)), 6)

    verdict = result.get("verdict", result.get("label", "UNKNOWN")).upper()

    return {
        "filename": os.path.basename(file_path),
        "verdict": verdict,
        "confidence": round(conf_decimal, 4),
        "confidence_band": confidence_band,
        "prob_real": round(float(result.get("probabilities", {}).get("REAL", 0.0)), 4),
        "prob_synthetic": round(float(result.get("probabilities", {}).get("SYNTHETIC", 0.0)), 4),
        "threshold_used": round(float(result.get("threshold_used", 0.79)), 2),
        "delta_var": delta_var,
        "timestamp": datetime.now().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="VoxTrace CLI — Batch voice scam and synthetic speech detection"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to audio file or directory"
    )
    parser.add_argument(
        "--output", "-o", default="voxtrace_report.json",
        help="Output report file (JSON or CSV)"
    )
    parser.add_argument(
        "--format", "-f", choices=["json", "csv"], default="json",
        help="Output format"
    )
    parser.add_argument(
        "--min-confidence", type=float, default=0.0,
        help="Filter results below this confidence threshold (e.g., 0.80)"
    )
    args = parser.parse_args()

    print("🔧 Loading VoxTrace LightGBM inference engine...")
    try:
        inference_engine = InferenceEngine()
    except Exception as e:
        print(f"❌ Failed to load inference engine: {e}")
        return

    extractor = ForensicExtractor()

    # Collect audio files
    input_path = args.input
    if os.path.isfile(input_path):
        files = [input_path]
    elif os.path.isdir(input_path):
        files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if os.path.splitext(f)[1].lower() in ALLOWED_FORMATS
        ]
    else:
        print(f"❌ Invalid input path: {input_path}")
        return

    print(f"📂 Found {len(files)} audio file(s) to analyze.\n")

    results = []
    for i, file_path in enumerate(files, 1):
        file_name = os.path.basename(file_path)
        print(f"[{i}/{len(files)}] Analyzing: {file_name}...")
        
        res = scan_file(file_path, extractor, inference_engine)
        if res and res["confidence"] >= args.min_confidence:
            results.append(res)
            status = "🔴" if "SYNTHETIC" in res["verdict"] else "🟢"
            print(
                f"   {status} {res['verdict']} "
                f"({res['confidence']*100:.1f}% confidence | Threshold: {res['threshold_used']})"
            )

    # Summary Output
    if results:
        real_count = sum(1 for r in results if "SYNTHETIC" not in r["verdict"])
        synthetic_count = len(results) - real_count
        avg_conf = sum(r["confidence"] for r in results) / len(results)

        print(f"\n📊 Summary:")
        print(f"   Total analyzed: {len(results)}")
        print(f"   REAL: {real_count} | SYNTHETIC: {synthetic_count}")
        print(f"   Avg confidence: {avg_conf*100:.1f}%")

        # Export Report
        if args.format == "json":
            with open(args.output, "w") as f:
                json.dump({
                    "summary": {
                        "total": len(results),
                        "real": real_count,
                        "synthetic": synthetic_count,
                        "avg_confidence": round(avg_conf, 4)
                    },
                    "results": results,
                }, f, indent=2)
        else:
            with open(args.output, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)

        print(f"\n💾 Report saved to: {args.output}")
    else:
        print("\n⚠️ No results to report.")


if __name__ == "__main__":
    main()