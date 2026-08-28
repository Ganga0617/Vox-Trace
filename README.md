# 🎙️ SpotIfAi
### *Can you spot the AI?*

**SpotIfAi** is a lightweight, explainable forensic AI system designed to distinguish between natural human speech and AI-generated (Synthetic/TTS) audio. 

Unlike "Black Box" deep learning models, **SpotIfAi** uses handcrafted acoustic and spectral cues to identify the mathematical "Digital Smoothness" often left behind by neural vocoders.

---

## 🚀 Core Philosophy: Explainable Forensics
Most deepfake detectors give a result without an explanation. **SpotIfAi** is built on the philosophy of forensic transparency. It identifies the **"Smoothness Artifact"**:
* **Human Biology is Chaotic:** When we speak, our vocal tract produces microscopic irregularities (jitter).
* **AI is Mathematically Precise:** Neural voice generators seek the "cleanest" path, creating transitions that are too smooth for human biology to replicate.

## 📊 Performance
- **Dataset Size:** Trained on **52,000+** audio samples.
- **Overall Accuracy:** **96.46%**
- **Top Forensic Cue:** `delta_var` (The variance of spectral change).

## 🛠️ Tech Stack
- **Signal Processing:** [Librosa](https://librosa.org/)
- **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/) (Random Forest Classifier)
- **Frontend:** [Streamlit](https://streamlit.io/)
- **Logic:** Python 3.10+

## 🧬 Forensic Features Extracted
1. **MFCCs (Mel-Frequency Cepstral Coefficients):** Mapping the "vocal tract" shape.
2. **Delta Variance:** Measuring the "jitter" in transitions (Our #1 detector).
3. **Spectral Dynamics:** Analyzing frequency mass and energy distribution over time.
4. **Temporal Instability:** Identifying the lack of natural human irregularity.

## 🏃 How to Run Locally

### 1. Clone the Repo
```bash
git clone https://github.com/YOUR_USERNAME/SpotIfAi.git
cd SpotIfAi
```
### 2. Install Requirments
```bash
pip install -r requirments.txt
```
### 3. Launch the Web Interface
```bash
streamlit run app.py
```
### 4. Use the CLI Scanner
```bash
python scanner.py
```

## 📁 Project Structure
- `app.py`: Streamlit-based web dashboard for real-time interactive analysis.
- `extractor.py`: The signal processing engine (The "Ear") — handles handcrafted feature extraction.
- `trainer.py`: The machine learning logic (The "Brain") — manages dataset loading and model training.
- `config.py`: Global feature parameters and system-wide settings.
- `forensic_model.joblib`: The pre-trained weights (Verified 96.4% Accuracy).

## 🔮 Future Roadmap
- [ ] **Pitch Jitter (F0):** Integration of high-precision fundamental frequency micro-fluctuation analysis.
- [ ] **Phase Fingerprinting:** Detecting vocoder-based phase coherence and group delay artifacts.
- [ ] **Breathing Analysis:** Identifying algorithmic inhalation spectral signatures vs. physiological patterns.

## ⚖️ License & Disclaimer
Distributed under the **MIT License**.

> **Disclaimer:** SpotIfAi is a forensic tool designed to assist in detection. In an era of rapidly evolving generative AI, no detector is 100% foolproof. This tool should be used as part of a multi-step verification process and should not be the sole basis for legal or security decisions.
