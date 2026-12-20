"""
VoxTrace Day 18: Multimodal Fusion (Acoustic + Scam Intent Triage Engine)
Location: src/ml/intent_detector.py

Combines acoustic deepfake probability (P_synth) with offline speech-to-text
scam/extortion keyword detection (P_intent) using:
    Risk_final = 0.7 * P_synth + 0.3 * P_intent

Features:
  - Lazy, cached offline STT loading (Vosk or Whisper-tiny)
  - Indexed English & transliterated Malayalam keyword dictionary
  - Phonetic variants + lightweight fuzzy matching (difflib)
  - Automatic escalation of borderline scores (0.35 - 0.65) with scam keywords
    to SUSPICIOUS_THREAT
  - Plain-language bilingual (EN / ML) Trigger Words alert card
"""

from __future__ import annotations

import difflib
import json
import os
import re
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Borderline acoustic range for automatic scam-intent escalation
BORDERLINE_LOW = 0.35
BORDERLINE_HIGH = 0.65

# High-risk extortion / scam keyword dictionary
# Weight represents severity contribution to P_intent (0.0 - 1.0)
SCAM_KEYWORD_WEIGHTS: Dict[str, float] = {
    # --- High-Severity Extortion & Digital Arrest (English) ---
    "digital arrest": 0.95,
    "arrest warrant": 0.90,
    "police custody": 0.90,
    "cbi": 0.85,
    "cyber crime": 0.85,
    "cyber police": 0.85,
    "narcotics": 0.85,
    "customs": 0.70,
    "money laundering": 0.90,
    "supreme court": 0.75,
    "video call investigation": 0.90,
    "do not hang up": 0.80,
    "urgent transfer": 0.85,
    "safe account": 0.85,
    "freeze account": 0.80,
    "account blocked": 0.75,
    "legal action": 0.70,
    "police station": 0.65,
    "court case": 0.70,
    "fir": 0.70,
    # --- Financial / Credential Phishing (English) ---
    "otp": 0.85,
    "one time password": 0.85,
    "upi": 0.75,
    "pin number": 0.80,
    "cvv": 0.85,
    "bank account": 0.60,
    "kyc": 0.65,
    "send money": 0.80,
    "transfer money": 0.80,
    "google pay": 0.65,
    "phonepe": 0.65,
    # --- Emergency / Panic Impersonation (English) ---
    "accident": 0.75,
    "hospital": 0.65,
    "emergency": 0.60,
    "kidnapped": 0.95,
    "ransom": 0.95,
    "bail money": 0.90,
    "injured": 0.60,
    # --- Transliterated Malayalam Scam Triggers ---
    "police pidichu": 0.90,
    "arrest cheyyum": 0.90,
    "case aakum": 0.80,
    "apakatam": 0.75,       # accident
    "apagadham": 0.75,
    "ashupathri": 0.65,     # hospital
    "paisa ayakkuka": 0.85, # send money
    "paisa ayakku": 0.85,
    "cash ayakkuka": 0.85,
    "otp parayu": 0.90,     # tell OTP
    "otp number": 0.85,
    "account block": 0.80,
    "cyber cell": 0.85,
    "veetil parayaruth": 0.85,  # don't tell family at home
    "aarodum parayaruth": 0.85, # don't tell anyone
}

# Common STT mis-transcriptions / spaced acronyms mapped to canonical keyword
PHONETIC_VARIANTS: Dict[str, str] = {
    "o t p": "otp",
    "o.t.p": "otp",
    "oh tee pee": "otp",
    "u p i": "upi",
    "u.p.i": "upi",
    "c b i": "cbi",
    "c.b.i": "cbi",
    "see bee eye": "cbi",
    "k y c": "kyc",
    "c v v": "cvv",
    "f i r": "fir",
    "digital a rest": "digital arrest",
    "police custard": "police custody",
    "phone pay": "phonepe",
    "g pay": "google pay",
    "gpay": "google pay",
    "arrest warrent": "arrest warrant",
}


class IntentDetector:
    """
    Offline speech-to-text + scam keyword intent detector with lazy model caching.
    """

    def __init__(
        self,
        backend: str = "auto",
        vosk_model_path: Optional[str] = None,
        whisper_model_name: str = "tiny",
        fuzzy_threshold: float = 0.84,
    ):
        self.backend = backend
        self.whisper_model_name = whisper_model_name
        self.fuzzy_threshold = fuzzy_threshold

        # Default location for Vosk offline model
        root_dir = Path(__file__).resolve().parent.parent.parent
        self.vosk_model_path = Path(
            vosk_model_path
            or root_dir / "src" / "ml" / "models" / "vosk-model-small-en-in-0.4"
        )

        # Lazy-loaded model handles (cached in memory across calls)
        self._vosk_model = None
        self._whisper_model = None
        self._active_backend: Optional[str] = None
        self._load_error: Optional[str] = None

    def _normalize_text(self, text: str) -> str:
        """Lowercases, strips punctuation, and resolves common STT acronym splits."""
        cleaned = (text or "").lower()
        cleaned = re.sub(r"[^a-z0-9\s\.]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        for variant, canonical in PHONETIC_VARIANTS.items():
            cleaned = cleaned.replace(variant, canonical)
        return cleaned

    def _ensure_stt_loaded(self) -> Optional[str]:
        """Loads and caches an offline STT backend only when actually needed."""
        if self._active_backend is not None:
            return self._active_backend

        try_order = (
            ["vosk", "whisper"]
            if self.backend == "auto"
            else [self.backend.lower()]
        )

        for candidate in try_order:
            if candidate == "vosk":
                try:
                    from vosk import Model  # type: ignore

                    if self.vosk_model_path.exists():
                        self._vosk_model = Model(str(self.vosk_model_path))
                        self._active_backend = "vosk"
                        return "vosk"
                except Exception as exc:
                    self._load_error = f"Vosk unavailable: {exc}"

            elif candidate == "whisper":
                try:
                    import whisper  # type: ignore

                    self._whisper_model = whisper.load_model(self.whisper_model_name)
                    self._active_backend = "whisper"
                    return "whisper"
                except Exception as exc:
                    self._load_error = f"Whisper unavailable: {exc}"

        return None

    def transcribe_audio(self, audio_path: str) -> Tuple[str, str]:
        """
        Transcribes an audio file offline.
        Returns (transcript_text, backend_used_or_status).
        """
        backend = self._ensure_stt_loaded()
        if backend is None:
            return "", f"stt_unavailable ({self._load_error or 'no offline model installed'})"

        try:
            if backend == "vosk" and self._vosk_model is not None:
                from vosk import KaldiRecognizer  # type: ignore

                with wave.open(str(audio_path), "rb") as wf:
                    rec = KaldiRecognizer(self._vosk_model, wf.getframerate())
                    rec.SetWords(False)
                    parts: List[str] = []
                    while True:
                        data = wf.readframes(4000)
                        if len(data) == 0:
                            break
                        if rec.AcceptWaveform(data):
                            chunk = json.loads(rec.Result()).get("text", "")
                            if chunk:
                                parts.append(chunk)
                    final_chunk = json.loads(rec.FinalResult()).get("text", "")
                    if final_chunk:
                        parts.append(final_chunk)
                    return " ".join(parts).strip(), "vosk"

            if backend == "whisper" and self._whisper_model is not None:
                res = self._whisper_model.transcribe(str(audio_path), fp16=False)
                return str(res.get("text", "")).strip(), f"whisper-{self.whisper_model_name}"

        except Exception as exc:
            return "", f"stt_error ({exc})"

        return "", "stt_unavailable"

    def score_transcript(self, transcript: str) -> Dict:
        """
        Scans a transcript against the English + transliterated Malayalam
        scam dictionary with phonetic normalization and fuzzy matching.
        """
        normalized = self._normalize_text(transcript)
        if not normalized:
            return {
                "intent_probability": 0.0,
                "matched_keywords": [],
                "fuzzy_matches": [],
            }

        matched_keywords: List[str] = []
        fuzzy_matches: List[Dict[str, object]] = []
        matched_weights: List[float] = []

        words = normalized.split()

        for keyword, weight in SCAM_KEYWORD_WEIGHTS.items():
            # 1. Exact phrase / word-boundary match
            pattern = r"\b" + re.escape(keyword) + r"\b"
            if re.search(pattern, normalized):
                matched_keywords.append(keyword)
                matched_weights.append(weight)
                continue

            # 2. Lightweight fuzzy n-gram match for STT typos
            kw_tokens = keyword.split()
            n = len(kw_tokens)
            if len(words) < n:
                continue

            best_ratio = 0.0
            best_phrase = ""
            for i in range(len(words) - n + 1):
                candidate = " ".join(words[i : i + n])
                # Skip fuzzy matching on very short acronyms (e.g. 'otp', 'upi', 'cbi')
                if len(keyword) <= 4:
                    continue
                ratio = difflib.SequenceMatcher(None, keyword, candidate).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_phrase = candidate

            if best_ratio >= self.fuzzy_threshold:
                matched_keywords.append(keyword)
                matched_weights.append(weight * 0.90)  # Slight discount for fuzzy hit
                fuzzy_matches.append({
                    "keyword": keyword,
                    "heard_as": best_phrase,
                    "similarity": round(best_ratio, 2),
                })

        if not matched_weights:
            p_intent = 0.0
        else:
            # Combine top match + diminishing boost for multiple distinct triggers
            sorted_w = sorted(matched_weights, reverse=True)
            p_intent = sorted_w[0] + 0.10 * (len(sorted_w) - 1)
            p_intent = min(1.0, p_intent)

        return {
            "intent_probability": round(p_intent, 4),
            "matched_keywords": sorted(set(matched_keywords)),
            "fuzzy_matches": fuzzy_matches,
        }

    def fuse_scores(
        self,
        p_synth: float,
        transcript: str,
        acoustic_verdict: str = "UNCERTAIN / REQUIRES REVIEW",
    ) -> Dict:
        """
        Applies the Day 18 composite risk formula:
            Risk_final = 0.7 * P_synth + 0.3 * P_intent

        Escalates borderline acoustic scores (0.35 - 0.65) paired with
        extortion/scam keywords to SUSPICIOUS_THREAT.
        """
        p_synth_clamped = max(0.0, min(1.0, float(p_synth)))
        intent_info = self.score_transcript(transcript)
        p_intent = intent_info["intent_probability"]
        matched = intent_info["matched_keywords"]

        risk_final = round((0.7 * p_synth_clamped) + (0.3 * p_intent), 4)
        is_borderline = BORDERLINE_LOW <= p_synth_clamped <= BORDERLINE_HIGH
        has_keywords = len(matched) > 0

        escalated = False
        if is_borderline and has_keywords:
            final_verdict = "SUSPICIOUS_THREAT"
            escalated = True
        elif risk_final >= BORDERLINE_HIGH:
            final_verdict = "SYNTHETIC"
        elif risk_final <= BORDERLINE_LOW and not has_keywords:
            final_verdict = "REAL"
        elif has_keywords and p_intent >= 0.75:
            final_verdict = "SUSPICIOUS_THREAT"
            escalated = True
        else:
            final_verdict = acoustic_verdict

        # Plain-language Trigger Words Card (English & Malayalam)
        if matched:
            kw_display = ", ".join(f"'{k.title()}'" for k in matched)
            warning_en = (
                f"Threat keyword(s) detected: {kw_display}. "
                "Do not share OTP, bank details, or transfer money."
            )
            warning_ml = (
                f"തട്ടിപ്പ് സൂചനയുള്ള വാക്കുകൾ കണ്ടെത്തി: {kw_display}. "
                "OTP, ബാങ്ക് വിവരങ്ങൾ എന്നിവ പങ്കിടുകയോ പണം അയക്കുകയോ ചെയ്യരുത്."
            )
        else:
            warning_en = "No high-risk scam or extortion keywords detected in speech."
            warning_ml = "സംഭാഷണത്തിൽ തട്ടിപ്പ് സൂചനയുള്ള വാക്കുകൾ കണ്ടെത്തിയില്ല."

        return {
            "p_synth": round(p_synth_clamped, 4),
            "p_intent": round(p_intent, 4),
            "risk_final": risk_final,
            "formula": "0.7 * P_synth + 0.3 * P_intent",
            "borderline_acoustic": is_borderline,
            "escalated_to_threat": escalated,
            "final_verdict": final_verdict,
            "matched_keywords": matched,
            "fuzzy_matches": intent_info["fuzzy_matches"],
            "transcript": transcript,
            "warning_en": warning_en,
            "warning_ml": warning_ml,
        }

    def analyze_audio(
        self,
        audio_path: str,
        p_synth: float,
        acoustic_verdict: str = "UNCERTAIN / REQUIRES REVIEW",
        force_stt: bool = False,
    ) -> Dict:
        """
        Two-stage lazy STT evaluation:
        Runs offline STT only if acoustic score is borderline/elevated
        (P_synth >= 0.35) or if force_stt=True.
        """
        if not force_stt and p_synth < BORDERLINE_LOW:
            result = self.fuse_scores(
                p_synth=p_synth,
                transcript="",
                acoustic_verdict=acoustic_verdict,
            )
            result["stt_backend"] = "skipped_low_risk_fast_path"
            return result

        transcript, backend_status = self.transcribe_audio(audio_path)
        result = self.fuse_scores(
            p_synth=p_synth,
            transcript=transcript,
            acoustic_verdict=acoustic_verdict,
        )
        result["stt_backend"] = backend_status
        return result


# Reusable singleton cache for performance across Streamlit reruns / API calls
_DEFAULT_DETECTOR: Optional[IntentDetector] = None


def get_intent_detector() -> IntentDetector:
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = IntentDetector()
    return _DEFAULT_DETECTOR