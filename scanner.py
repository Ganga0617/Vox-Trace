import joblib
import config
from extractor import ForensicExtractor
import numpy as np
import pandas as pd


def scan_file(file_path):
    try:
        model = joblib.load("forensic_model.joblib")
    except:
        print("Error: Brain not found.")
        return

    extractor = ForensicExtractor()
    print(f"\nScanning: {file_path}")
    features = extractor.compute_features(file_path)

    if features:
        feature_df = pd.DataFrame([features])[config.FEATURE_COLUMNS]


        prediction = model.predict(feature_df)[0]
        probability = model.predict_proba(feature_df)[0]

        result = "SYNTHETIC (AI)" if prediction == 1 else "REAL (HUMAN)"
        confidence = probability[prediction] * 100

        print("-" * 30)
        print(f"RESULT: {result}")
        print(f"CONFIDENCE: {confidence:.2f}%")
        print("-" * 30)
if __name__ == "__main__":
    # You will change this to any file you want to test later!
    file_to_test = "audio.mp3"
    scan_file(file_to_test)

