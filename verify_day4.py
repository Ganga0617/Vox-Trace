"""
VoxTrace Day 4 Checklist Verification Script
Location: verify_day4.py
"""
from pathlib import Path
from src.ml.inference import ForensicInferenceEngine

def test_day4_verification():
    print("=" * 60)
    print("       VOXTRACE DAY 4 VERIFICATION CHECKLIST AUDIT       ")
    print("=" * 60)

    # 1. Initialize Engine
    engine = ForensicInferenceEngine()
    print("[✓] Inference engine initialized.")
    print(f"  └── English 80k Model   : {Path(engine.english_model_path).name}")
    print(f"  └── Malayalam Expert    : {Path(engine.malayalam_model_path).name}")

    assert hasattr(engine, "compare_audios"), "compare_audios function is missing!"

    # 2. Locate Sample Clips
    dataset_dir = Path(r"C:\Users\DELL\Downloads\VoxTrace_Dataset (1)\VoxTrace_Dataset_80k")
    real_clips = list((dataset_dir / "real").glob("*.wav")) or list((dataset_dir / "real").glob("*.flac"))
    synth_clips = list((dataset_dir / "synthetic").glob("*.wav")) or list((dataset_dir / "synthetic").glob("*.flac"))

    if not real_clips or not synth_clips:
        print("[!] Audio samples not found in dataset folder. Checking current directory...")
        real_clips = list(Path(".").glob("*real*.*"))
        synth_clips = list(Path(".").glob("*synth*.*"))

    if not real_clips or not synth_clips:
        print("[!] No audio pairs found to execute live audio comparison. Please supply 2 sample files.")
        return

    file_real = str(real_clips[0])
    file_synth = str(synth_clips[0])

    print(f"\n[•] Processing Sample A (Real Human Audio): {Path(file_real).name}")
    print(f"[•] Processing Sample B (Synthetic Audio) : {Path(file_synth).name}")

    # 3. Execute compare_audios()
    result = engine.compare_audios(file_real, file_synth, language="english")

    print("\n" + "-" * 50)
    print("           DUAL AUDIO COMPARISON RESULTS         ")
    print("-" * 50)
    print(f"Sample A Identity Tag : {result['sample_a']['identity_tag']} (Verdict: {result['sample_a']['verdict']})")
    print(f"Sample B Identity Tag : {result['sample_b']['identity_tag']} (Verdict: {result['sample_b']['verdict']})")

    print("\n[•] Metric Variances:")
    for k, v in result["metric_variances"].items():
        print(f"    - {k}: {v}")

    print("\n[•] Top Delta-SHAP Feature Impacts:")
    for feat, impact in result["delta_shap_top"].items():
        print(f"    - {feat}: {impact}")

    # 4. Checklist Assertion
    assert result['sample_a']['identity_tag'] == "Real", "Sample A was not tagged as Real!"
    assert result['sample_b']['identity_tag'] == "Clone", "Sample B was not tagged as Clone!"

    print("\n" + "=" * 60)
    print("✅ [x] DAILY VERIFICATION CHECKLIST PASSED: DAY 4 IS 100% COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    test_day4_verification()