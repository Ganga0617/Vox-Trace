import sys
print("Python version:", sys.version)

try:
    import sklearn
    print("✓ scikit-learn version:", sklearn.__version__)
except Exception as e:
    print("✗ scikit-learn error:", e)

try:
    import librosa
    print("✓ librosa version:", librosa.__version__)
except Exception as e:
    print("✗ librosa error:", e)

try:
    import joblib
    print("✓ joblib version:", joblib.__version__)
except Exception as e:
    print("✗ joblib error:", e)

try:
    import streamlit
    print("✓ streamlit version:", streamlit.__version__)
except Exception as e:
    print("✗ streamlit error:", e)

# Test model loading
try:
    model = joblib.load("forensic_model.joblib")
    print("✓ Model loaded successfully")
except Exception as e:
    print("✗ Model loading error:", e)