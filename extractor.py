import librosa
import numpy as np


class ForensicExtractor:
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr

    def compute_features(self, file_path):

        try:

            y, sr = librosa.load(file_path, sr=self.target_sr) #load
            y, _ = librosa.effects.trim(y)  # Remove silence

            # 2. Extract MFCCs
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

            # 3. Extract Deltas (Velocity of the voice)
            deltas = librosa.feature.delta(mfccs)

            # 4. Return as a dictionary
            return {
                'mfcc_mean': np.mean(mfccs),
                'mfcc_var': np.var(mfccs),
                'delta_mean': np.mean(deltas),
                'delta_var': np.var(deltas),
                'mfcc_max': np.max(mfccs),
                'mfcc_min': np.min(mfccs)
            }
        except Exception as e:
            print(f"   [!] Error processing {file_path}: {e}")
            return None