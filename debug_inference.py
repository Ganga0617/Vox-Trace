import joblib
import pandas as pd
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.ml.extractor import ForensicExtractor

def debug_audio(file_path):
    print(f"\n{'='*60}")
    print(f"DEBUGGING: {file_path}")
    print(f"{'='*60}")
    
    # 1. Load Model
    try:
        package = joblib.load('src/ml/models/forensic_model.joblib')
        model = package['model']
        expected_cols = package['feature_columns']
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # 2. Extract Features
    extractor = ForensicExtractor()
    features = extractor.compute_features(file_path)
    
    if not features:
        print("❌ Feature extraction failed.")
        return

    # 3. Print Core Metrics
    print(f"✅ Features Extracted: {len(features)}")
    print(f"🔑 CORE METRIC -> delta_var: {features.get('delta_var', 'MISSING'):.6f}")
    print(f"🔊 pitch_mean: {features.get('pitch_mean', 'MISSING'):.2f}")
    print(f"⚡ energy_mean: {features.get('energy_mean', 'MISSING'):.4f}")

    # 4. Prepare for Model
    # Create dataframe and align columns exactly as the model expects
    df = pd.DataFrame([features])
    
    # Add missing columns with 0 if any exist (prevents crash)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0.0
            
    df = df[expected_cols] # Reorder to match training

    # 5. Get Prediction
    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]
    
    print(f"\n🤖 MODEL OUTPUT:")
    print(f"   Raw Prediction Class: {prediction} (0=REAL, 1=SYNTHETIC)")
    print(f"   Probability REAL:    {probabilities[0]*100:.2f}%")
    print(f"   Probability SYNTHETIC: {probabilities[1]*100:.2f}%")
    
    if prediction == 0:
        print("   🟢 FINAL VERDICT: REAL")
    else:
        print("   🔴 FINAL VERDICT: SYNTHETIC")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        debug_audio(sys.argv[1])
    else:
        print("Usage: python debug_inference.py <path_to_audio_file>")