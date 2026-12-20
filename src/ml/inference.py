"""
VoxTrace Dual & Single Audio Forensic Inference Engine
Location: src/ml/inference.py
Architecture: Language-Routed Forensic Mixture-of-Experts (English 80k + Malayalam Expert)
Capabilities: Single-clip 3-Zone Triage, SHAP Explainability, Side-by-Side Dual Analysis,
              Day 16 Telephony Codec Sandbox & Audio Laundering Detection,
              Day 17 C2PA / Watermark Provenance Reader & Multi-Speaker Diarization,
              and Day 18 Multimodal Fusion (Acoustic + Offline STT Scam Intent Triage)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Ensure project root is present in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import (
    MODEL_PATH,
    BACKUP_MODEL_PATH,
    FEATURE_COLUMNS,
    DEFAULT_DECISION_THRESHOLD,
    TRIAGE_THRESHOLDS,
)

# Day 17 Safe Imports (won't crash if modules are still being created)
try:
    from src.core.provenance_reader import inspect_provenance
    PROVENANCE_AVAILABLE = True
except Exception as _prov_err:
    PROVENANCE_AVAILABLE = False
    PROVENANCE_IMPORT_ERROR = str(_prov_err)

try:
    from src.core.diarizer import diarize_speakers
    DIARIZER_AVAILABLE = True
except Exception as _diar_err:
    DIARIZER_AVAILABLE = False
    DIARIZER_IMPORT_ERROR = str(_diar_err)

# Day 18 Safe Import (Multimodal Scam Intent Triage Engine)
try:
    from src.ml.intent_detector import get_intent_detector
    INTENT_AVAILABLE = True
except Exception as _intent_err:
    INTENT_AVAILABLE = False
    INTENT_IMPORT_ERROR = str(_intent_err)

MALAYALAM_MODEL_PATH = Path(MODEL_PATH).parent / "forensic_model_malayalam.joblib"


class ForensicInferenceEngine:
    def __init__(self, model_path: str = None):
        """
        Initializes the inference engine, routing English audios to the 80k baseline model
        and Malayalam audios to the dedicated Malayalam expert model.
        """
        # 1. Resolve English Model Path (80k English Dataset)
        self.english_model_path = self._resolve_path(
            str(BACKUP_MODEL_PATH) if Path(str(BACKUP_MODEL_PATH)).exists() else (model_path or str(MODEL_PATH)),
            [
                Path(BACKUP_MODEL_PATH),
                ROOT_DIR / "src" / "ml" / "models" / "forensic_model_v1_english_backup.joblib",
                ROOT_DIR / "models" / "forensic_model_v1_english_backup.joblib",
                ROOT_DIR / "src" / "ml" / "models" / "forensic_model.joblib",
                ROOT_DIR / "models" / "forensic_model.joblib",
                Path(MODEL_PATH),
            ]
        )

        # 2. Resolve Malayalam Expert Model Path
        self.malayalam_model_path = self._resolve_path(
            str(MALAYALAM_MODEL_PATH) if MALAYALAM_MODEL_PATH.exists() else None,
            [
                MALAYALAM_MODEL_PATH,
                ROOT_DIR / "src" / "ml" / "models" / "forensic_model_malayalam.joblib",
                ROOT_DIR / "models" / "forensic_model_malayalam.joblib",
                ROOT_DIR / "src" / "ml" / "models" / "forensic_model_multilingual.joblib",
                ROOT_DIR / "models" / "forensic_model_multilingual.joblib",
                Path(self.english_model_path),
            ]
        )

        # Load packages safely into memory
        self.pkg_english = self._load_package(self.english_model_path)
        self.pkg_malayalam = self._load_package(self.malayalam_model_path)

    def _resolve_path(self, preferred_path: str, candidate_paths: list) -> str:
        """Finds the first existing candidate model path safely."""
        if preferred_path and Path(preferred_path).exists():
            return str(preferred_path)
        for p in candidate_paths:
            if p and Path(p).exists():
                return str(p)
        return str(candidate_paths[0]) if candidate_paths else str(MODEL_PATH)

    def _load_package(self, path_str: str) -> dict:
        """Loads a model package dictionary or wraps a raw model cleanly."""
        if not path_str or not Path(path_str).exists():
            return {}
        try:
            artifact = joblib.load(path_str)
            if isinstance(artifact, dict) and "model" in artifact:
                return artifact
            return {
                "model": artifact,
                "feature_columns": FEATURE_COLUMNS,
                "classes": getattr(artifact, "classes_", [0, 1])
            }
        except Exception as e:
            print(f"[-] Warning: Failed to load {path_str}: {e}")
            return {}

    def predict_features(self, features: dict, language: str = "english") -> dict:
        """
        Runs scaled inference, evaluates Dynamic 3-Zone Triage, and computes SHAP feature contributions.
        Routes to the 80k English model or the dedicated Malayalam expert model.
        """
        # Language-Routed Expert Selection
        if language.lower() == "malayalam" and self.pkg_malayalam:
            pkg = self.pkg_malayalam
            active_lang = "Malayalam Expert"
        else:
            pkg = self.pkg_english if self.pkg_english else self.pkg_malayalam
            active_lang = "English Baseline (80k)"

        if not pkg or "model" not in pkg:
            raise FileNotFoundError("No valid trained model package available for inference.")

        model = pkg["model"]
        scaler = pkg.get("scaler", None)
        explainer = pkg.get("explainer", None)
        expected_features = pkg.get("feature_columns", FEATURE_COLUMNS)
        classes = pkg.get("classes", getattr(model, "classes_", [0, 1]))

        # Sanitize values to standard float representations
        sanitized_features = {}
        for col in expected_features:
            val = features.get(col, 0.0) if features else 0.0
            try:
                sanitized_features[col] = float(np.asarray(val).item())
            except Exception:
                sanitized_features[col] = 0.0

        # Construct single-row DataFrame with strict column alignment
        df_raw = pd.DataFrame([sanitized_features], columns=expected_features)

        # Apply StandardScaler transformation if fitted during training
        if scaler is not None:
            X_scaled = scaler.transform(df_raw)
            df_scaled = pd.DataFrame(X_scaled, columns=expected_features)
        else:
            X_scaled = df_raw.values
            df_scaled = df_raw

        # Predict class probabilities
        probabilities = model.predict_proba(X_scaled)[0]

        # Dynamic index resolution (Index 1 = SYNTHETIC, Index 0 = REAL)
        classes_list = list(classes)
        if 1 in classes_list and 0 in classes_list:
            synth_idx = classes_list.index(1)
            real_idx = classes_list.index(0)
            synthetic_prob = float(probabilities[synth_idx])
            real_prob = float(probabilities[real_idx])
        else:
            real_prob = float(probabilities[0])
            synthetic_prob = float(probabilities[1])

        # Dynamic 3-Zone Forensic Triage Integration
        synth_lower = 0.55  # Catches modern neural TTS (ElevenLabs, Meta MMS)
        real_upper = 0.35

        if synthetic_prob >= synth_lower:
            verdict = "SYNTHETIC"
            confidence = synthetic_prob * 100.0
            confidence_band = "HIGH"
            triage_zone = "RED"
        elif synthetic_prob <= real_upper:
            verdict = "REAL"
            confidence = real_prob * 100.0
            confidence_band = "HIGH"
            triage_zone = "GREEN"
        else:
            verdict = "UNCERTAIN / REQUIRES REVIEW"
            confidence = max(synthetic_prob, real_prob) * 100.0
            confidence_band = "LOW"
            triage_zone = "YELLOW"

        # Calculate SHAP Explanations and vector array
        top_features = []
        raw_shap_vector = np.zeros(len(expected_features))

        try:
            if explainer is not None:
                shap_res = explainer(df_scaled)
                vals = shap_res.values
                if len(vals.shape) == 3:
                    raw_shap_vector = vals[0, :, 1]
                elif len(vals.shape) == 2:
                    raw_shap_vector = vals[0]
                else:
                    raw_shap_vector = vals

                top_indices = np.argsort(np.abs(raw_shap_vector))[::-1][:6]
                for idx in top_indices:
                    feat_name = expected_features[idx]
                    top_features.append({
                        "feature": feat_name,
                        "impact": float(raw_shap_vector[idx]),
                        "abs_impact": float(abs(raw_shap_vector[idx])),
                        "feature_value": float(sanitized_features[feat_name]),
                    })
            elif hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                raw_shap_vector = np.array(importances, dtype=float)
                top_indices = np.argsort(importances)[::-1][:6]
                for idx in top_indices:
                    feat_name = expected_features[idx]
                    top_features.append({
                        "feature": feat_name,
                        "impact": float(importances[idx]),
                        "abs_impact": float(importances[idx]),
                        "feature_value": float(sanitized_features[feat_name]),
                    })
        except Exception:
            top_features = []

        return {
            "verdict": verdict,
            "label": verdict,
            "confidence": round(confidence, 2),
            "confidence_band": confidence_band,
            "triage_zone": triage_zone,
            "synthetic_probability": round(synthetic_prob, 4),
            "probabilities": {
                "REAL": round(real_prob, 4),
                "SYNTHETIC": round(synthetic_prob, 4),
            },
            "threshold_used": f"Triage (0.35 / {synth_lower:.2f}) | {active_lang}",
            "top_shap_features": top_features,
            "raw_shap_vector": raw_shap_vector,
            "features": sanitized_features,
            "delta_var": sanitized_features.get("delta_var", 0.0),
        }

    def predict(
        self,
        audio_path: str,
        language: str = "english",
        simulate_amr: bool = False,
    ) -> dict:
        """
        Day 16 Upgraded Inference Pipeline:
        Runs the Acoustic Integrity Check (and optional PSTN + 8 kHz AMR-NB simulation),
        extracts features, and runs language-routed forensic inference.
        """
        integrity = {
            "laundering_detected": False,
            "warning_message": "Acoustic Integrity Passed",
            "plain_reason": "No intentional noise injection or pitch-shift masking detected.",
        }
        infer_path = audio_path
        temp_amr_path = None

        try:
            import soundfile as sf
            from src.core.telephony_sandbox import preprocess_telephony

            raw_audio, raw_sr = sf.read(audio_path)
            sandbox_out = preprocess_telephony(
                raw_audio,
                int(raw_sr),
                simulate_amr=simulate_amr,
            )
            integrity = sandbox_out["integrity"]

            if simulate_amr:
                base_name = Path(audio_path).stem
                temp_amr_path = str(Path(audio_path).with_name(f"_amr8k_{base_name}.wav"))
                sf.write(temp_amr_path, sandbox_out["audio"], sandbox_out["sample_rate"])
                infer_path = temp_amr_path
        except Exception:
            pass

        try:
            from src.ml.extractor import ForensicExtractor
            extractor = ForensicExtractor()
            features = extractor.compute_features(infer_path)
            if features is None:
                features = {col: 0.0 for col in FEATURE_COLUMNS}
        except Exception:
            features = {col: 0.0 for col in FEATURE_COLUMNS}
        finally:
            if temp_amr_path and os.path.exists(temp_amr_path):
                try:
                    os.remove(temp_amr_path)
                except OSError:
                    pass

        result = self.predict_features(features, language=language)
        result["acoustic_integrity"] = integrity
        result["amr_simulated"] = simulate_amr
        return result

    def analyze_with_provenance_and_diarization(
        self,
        file_path: str,
        language: str = "english",
        simulate_amr: bool = False,
        enable_diarization: bool = False,
    ) -> dict:
        """
        Day 17 Unified Pipeline Wrapper:
        1) Scans file headers & frequency bands for C2PA manifests / watermark signatures
           prior to ML feature extraction.
        2) Optionally splits multi-speaker recordings into Speaker A and Speaker B tracks
           and scores each speaker independently using self.predict(...).
        """
        # 1. Provenance & Watermark Inspection
        if PROVENANCE_AVAILABLE:
            try:
                provenance = inspect_provenance(file_path)
            except Exception as e:
                provenance = {
                    "status": "error",
                    "error": str(e),
                    "has_provenance_signal": False,
                    "provenance_flags": [],
                }
        else:
            provenance = {
                "status": "unavailable",
                "error": f"provenance_reader module unavailable: {PROVENANCE_IMPORT_ERROR}",
                "has_provenance_signal": False,
                "provenance_flags": [],
            }

        # 2. Single-Speaker Path (Default / Non-Breaking)
        if not enable_diarization:
            result = self.predict(
                file_path,
                language=language,
                simulate_amr=simulate_amr,
            )
            result["provenance"] = provenance
            return {
                "provenance": provenance,
                "mode": "single",
                "num_speakers_detected": 1,
                "segments": [],
                "tracks": {},
                "results": {"Full Audio": result},
            }

        # 3. Multi-Speaker Diarization Path
        if not DIARIZER_AVAILABLE:
            result = self.predict(
                file_path,
                language=language,
                simulate_amr=simulate_amr,
            )
            result["provenance"] = provenance
            return {
                "provenance": provenance,
                "mode": "single",
                "num_speakers_detected": 1,
                "segments": [],
                "tracks": {},
                "diarization_error": f"diarizer module unavailable: {DIARIZER_IMPORT_ERROR}",
                "results": {"Full Audio": result},
            }

        try:
            diar = diarize_speakers(file_path)
        except Exception as e:
            result = self.predict(
                file_path,
                language=language,
                simulate_amr=simulate_amr,
            )
            result["provenance"] = provenance
            return {
                "provenance": provenance,
                "mode": "single",
                "num_speakers_detected": 1,
                "segments": [],
                "tracks": {},
                "diarization_error": str(e),
                "results": {"Full Audio": result},
            }

        if diar.get("status") != "ok" or not diar.get("tracks"):
            result = self.predict(
                file_path,
                language=language,
                simulate_amr=simulate_amr,
            )
            result["provenance"] = provenance
            return {
                "provenance": provenance,
                "mode": "single",
                "num_speakers_detected": 1,
                "segments": [],
                "tracks": {},
                "diarization_error": diar.get("error", "No speaker tracks produced."),
                "results": {"Full Audio": result},
            }

        speaker_results = {}
        for speaker_label, track_path in diar.get("tracks", {}).items():
            sp_res = self.predict(
                track_path,
                language=language,
                simulate_amr=simulate_amr,
            )
            sp_res["provenance"] = provenance
            speaker_results[speaker_label] = sp_res

        return {
            "provenance": provenance,
            "mode": "diarized",
            "num_speakers_detected": diar.get("num_speakers_detected", len(speaker_results)),
            "segments": diar.get("segments", []),
            "tracks": diar.get("tracks", {}),
            "results": speaker_results,
        }

    def apply_intent_fusion(
        self,
        audio_path: str,
        prediction_result: dict,
        force_stt: bool = False,
    ) -> dict:
        """
        Day 18 Multimodal Fusion:
        Runs lazy offline STT + scam keyword detection on prediction_result and
        escalates borderline scores (0.35 - 0.65) with extortion keywords
        to SUSPICIOUS_THREAT.
        """
        p_synth = float(prediction_result.get("synthetic_probability", 0.0))
        acoustic_verdict = str(prediction_result.get("verdict", "UNCERTAIN / REQUIRES REVIEW"))

        if not INTENT_AVAILABLE:
            prediction_result["intent_analysis"] = {
                "p_synth": p_synth,
                "p_intent": 0.0,
                "risk_final": round(0.7 * p_synth, 4),
                "escalated_to_threat": False,
                "final_verdict": acoustic_verdict,
                "matched_keywords": [],
                "transcript": "",
                "warning_en": f"Intent engine unavailable: {INTENT_IMPORT_ERROR}",
                "warning_ml": "",
                "stt_backend": "unavailable",
            }
            return prediction_result

        detector = get_intent_detector()
        intent_out = detector.analyze_audio(
            audio_path=audio_path,
            p_synth=p_synth,
            acoustic_verdict=acoustic_verdict,
            force_stt=force_stt,
        )
        prediction_result["intent_analysis"] = intent_out

        if intent_out.get("escalated_to_threat"):
            prediction_result["verdict"] = "SUSPICIOUS_THREAT"
            prediction_result["label"] = "SUSPICIOUS_THREAT"
            prediction_result["triage_zone"] = "YELLOW"

        return prediction_result

    def compare_audios(self, file_a: str, file_b: str, language: str = "english") -> dict:
        """
        Day 4 Dual-Audio Pipeline:
        Compares two audio files side-by-side, predicts individual verdicts,
        calculates delta-SHAP feature divergence, computes acoustic biometric metric variances,
        and assigns identity tags (Real vs. Clone).
        """
        res_a = self.predict(file_a, language=language)
        res_b = self.predict(file_b, language=language)

        prob_a = res_a["synthetic_probability"]
        prob_b = res_b["synthetic_probability"]

        # 1. Identity Tag Assignment (Real vs. Clone)
        if prob_a < prob_b:
            tag_a = "Real"
            tag_b = "Clone"
        elif prob_b < prob_a:
            tag_a = "Clone"
            tag_b = "Real"
        else:
            tag_a = "Ambiguous"
            tag_b = "Ambiguous"

        # 2. Delta-SHAP Acoustic Divergence
        vec_a = np.array(res_a["raw_shap_vector"])
        vec_b = np.array(res_b["raw_shap_vector"])
        delta_shap = np.abs(vec_a - vec_b)

        expected_features = list(res_a["features"].keys())
        top_indices = np.argsort(delta_shap)[::-1][:6]
        delta_shap_top = {
            expected_features[i]: round(float(delta_shap[i]), 4)
            for i in top_indices if i < len(expected_features)
        }

        # 3. Biometric & Forensic Metric Variances
        f_a = res_a["features"]
        f_b = res_b["features"]

        metric_variances = {
            "pitch_mean_diff": round(abs(f_a.get("pitch_mean", 0.0) - f_b.get("pitch_mean", 0.0)), 2),
            "delta_var_diff": round(abs(f_a.get("delta_var", 0.0) - f_b.get("delta_var", 0.0)), 6),
            "jitter_diff": round(abs(f_a.get("jitter_local", 0.0) - f_b.get("jitter_local", 0.0)), 6),
            "shimmer_diff": round(abs(f_a.get("shimmer_local", 0.0) - f_b.get("shimmer_local", 0.0)), 6),
            "hnr_diff": round(abs(f_a.get("hnr_mean", 0.0) - f_b.get("hnr_mean", 0.0)), 2),
        }

        return {
            "sample_a": {
                "file_path": str(file_a),
                "verdict": res_a["verdict"],
                "confidence": res_a["confidence"],
                "synthetic_probability": prob_a,
                "identity_tag": tag_a,
                "probabilities": res_a["probabilities"],
                "acoustic_integrity": res_a.get("acoustic_integrity", {}),
            },
            "sample_b": {
                "file_path": str(file_b),
                "verdict": res_b["verdict"],
                "confidence": res_b["confidence"],
                "synthetic_probability": prob_b,
                "identity_tag": tag_b,
                "probabilities": res_b["probabilities"],
                "acoustic_integrity": res_b.get("acoustic_integrity", {}),
            },
            "delta_shap_top": delta_shap_top,
            "metric_variances": metric_variances,
        }


# Global aliases to prevent import breakages across existing scripts
VoxTraceInference = ForensicInferenceEngine
InferenceEngine = ForensicInferenceEngine
