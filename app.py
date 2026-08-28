import streamlit as st
import joblib
import librosa
import pandas as pd
import numpy as np
import os
import config
from extractor import ForensicExtractor


st.set_page_config(page_title="SpotIfAi", page_icon="🎙️")

st.title("🎙️ SpotIfAi")
st.subheader("Synthetic Voice Forensic Detector")
st.markdown("""
**SpotIfAi** uses advanced signal processing to analyze the 'Biological Texture' 
of audio to instantly **Spot If** a voice is Human or **AI**-generated.
""")

@st.cache_resource
def load_model():
    return joblib.load("forensic_model.joblib")

try:
    model = load_model()
    extractor = ForensicExtractor()
except:
    st.error("Model file not found! Please run training first.")
    st.stop()

st.sidebar.header("How it works")
st.sidebar.info("""
Instead of a 'Black Box', this tool looks for **Spectral Smoothness**. 
Humans have high 'Jitter' (irregularity), while AI voices are often mathematically too smooth.
""")

uploaded_file = st.file_uploader("Upload an audio file (wav, mp3, flac)", type=["wav", "mp3", "flac"])

if uploaded_file is not None:
    # 1. Play the audio
    st.audio(uploaded_file, format='audio/wav')

    with st.spinner("Analyzing acoustic fingerprint..."):
        # 2. Save temporary file to process
        temp_path = "temp_upload.wav"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # 3. Extract Features
        features = extractor.compute_features(temp_path)

        if features:
            # 4. Predict
            feature_df = pd.DataFrame([features])[config.FEATURE_COLUMNS]
            prediction = model.predict(feature_df)[0]
            probability = model.predict_proba(feature_df)[0]

            # --- DISPLAY RESULTS ---
            st.divider()

            confidence = probability[prediction] * 100

            if prediction == 1:
                st.error(f"### RESULT: SYNTHETIC (AI-GENERATED)")
                st.progress(confidence / 100)
                st.write(f"**Confidence Score:** {confidence:.2f}%")
            else:
                st.success(f"### RESULT: REAL (HUMAN VOICE)")
                st.progress(confidence / 100)
                st.write(f"**Confidence Score:** {confidence:.2f}%")

            # --- FORENSIC EXPLANATION ---
            with st.expander("🔍 See Forensic Explanation"):
                st.write("The model made this decision based on these top cues:")

                # Show the extracted features for this specific file
                st.json(features)

                st.info("""
                **Quick Guide:**
                - **delta_var:** High values suggest human irregularity; Low values suggest AI smoothness.
                - **mfcc_var:** Measures the dynamic energy range of the vocal tract.
                """)

        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

st.divider()
st.caption("""Developed as a Lightweight Forensic AI MVP.\n
Developed by Narayan U""")

with st.sidebar:
    st.divider()
    st.subheader("Methodology")
    st.write("""
    **1. Acoustic Fingerprinting:**
    The system extracts 40 MFCC coefficients to map the vocal tract shape.

    **2. Temporal Dynamics:**
    It calculates the 'Delta' (velocity) of spectral changes. 

    **3. Forensic Detection:**
    The model identifies 'Digital Perfection'—where the spectral transitions are too smooth to be human.
    """)
