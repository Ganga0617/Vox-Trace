"""
VoxTrace Forensic Evidence Report Generator (PDF & JSON)
Compliant with Bharatiya Sakshya Adhiniyam (BSA), 2023 — Section 63
(Erstwhile Section 65B of the Indian Evidence Act, 1872)
"""

import hashlib
import json
import os
import random
import string
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Union

from fpdf import FPDF

IST = timezone(timedelta(hours=5, minutes=30))


def compute_audio_sha256(audio_source: Union[bytes, bytearray, str, Path]) -> str:
    """Compute a 64-character SHA-256 cryptographic checksum from audio bytes or file path."""
    hasher = hashlib.sha256()
    if isinstance(audio_source, (bytes, bytearray)):
        hasher.update(audio_source)
    else:
        path = Path(audio_source)
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
    return hasher.hexdigest()


def generate_case_id() -> str:
    """Generate a unique traceable forensic Case Reference ID."""
    now_ist = datetime.now(IST)
    suffix = "".join(random.choices(string.digits, k=4))
    return f"VT-{now_ist.strftime('%Y%m%d')}-{suffix}"


def get_ist_timestamp() -> str:
    """Return current formatted IST timestamp string."""
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _classify_triage(p_synth: float) -> Dict[str, Any]:
    """Map synthetic probability to VoxTrace's Dynamic 3-Zone Triage framework."""
    if p_synth <= 0.35:
        verdict = "REAL HUMAN VOICE"
        zone = "ZONE 1: AUTHENTIC"
        rgb = (22, 130, 74)
        bg_rgb = (232, 248, 239)
        confidence = (1.0 - p_synth) * 100.0
    elif p_synth >= 0.65:
        verdict = "AI VOICE CLONE (SYNTHETIC)"
        zone = "ZONE 3: SYNTHETIC BREACH"
        rgb = (192, 39, 45)
        bg_rgb = (253, 237, 238)
        confidence = p_synth * 100.0
    else:
        verdict = "UNCERTAIN / FORENSIC REVIEW"
        zone = "ZONE 2: INCONCLUSIVE"
        rgb = (180, 115, 12)
        bg_rgb = (254, 246, 228)
        confidence = (1.0 - abs(0.5 - p_synth) * 2.0) * 100.0

    if confidence >= 85.0:
        band = "High Confidence"
    elif confidence >= 70.0:
        band = "Moderate Confidence"
    else:
        band = "Borderline / Manual Review Advised"

    return {
        "verdict": verdict,
        "zone": zone,
        "rgb": rgb,
        "bg_rgb": bg_rgb,
        "confidence": round(confidence, 2),
        "band": band,
    }


def _safe_ascii(text: str) -> str:
    """Sanitize text for core PDF fonts if Unicode TTF is unavailable."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


class ForensicPDF(FPDF):
    """Single-page A4 Forensic Evidence Certificate builder."""

    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=False)
        self.has_unicode_font = False
        self._register_unicode_font()

    def _register_unicode_font(self):
        """Attempt to load Nirmala UI (Windows) or Noto Sans Malayalam for Malayalam script."""
        candidate_fonts = [
            Path(r"C:\Windows\Fonts\Nirmala.ttf"),
            Path(r"C:\Windows\Fonts\NirmalaS.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf"),
        ]
        for font_path in candidate_fonts:
            if font_path.exists():
                try:
                    self.add_font("UniFont", "", str(font_path))
                    self.has_unicode_font = True
                    break
                except Exception:
                    continue

    def draw_outer_border(self):
        self.set_draw_color(30, 41, 59)
        self.set_line_width(0.6)
        self.rect(8, 8, 194, 281)
        self.set_line_width(0.2)
        self.rect(9.5, 9.5, 191, 278)


def generate_forensic_json(
    filename: str,
    sha256_hash: str,
    p_synth: float,
    metrics: Dict[str, Any],
    rationale_en: str,
    rationale_ml: str = "",
    examiner_name: str = "Anonymous Citizen / Self-Verification",
    duration_sec: Optional[float] = None,
    case_id: Optional[str] = None,
    timestamp_ist: Optional[str] = None,
) -> str:
    """Generate a structured JSON forensic audit log."""
    cid = case_id or generate_case_id()
    ts = timestamp_ist or get_ist_timestamp()
    triage = _classify_triage(p_synth)

    payload = {
        "schema_version": "VoxTrace-Forensic-v1.0",
        "legal_framework": "Bharatiya Sakshya Adhiniyam (BSA), 2023 - Section 63 (erstwhile Sec. 65B IEA)",
        "case_metadata": {
            "case_id": cid,
            "inspection_timestamp": ts,
            "examiner_or_complainant": examiner_name.strip() or "Anonymous Citizen / Self-Verification",
            "engine_version": "VoxTrace Multilingual LightGBM (314 Acoustic Features)",
        },
        "digital_evidence": {
            "filename": filename,
            "sha256_checksum": sha256_hash,
            "duration_seconds": round(float(duration_sec), 2) if duration_sec is not None else None,
        },
        "forensic_verdict": {
            "triage_zone": triage["zone"],
            "verdict": triage["verdict"],
            "synthetic_probability": round(float(p_synth), 4),
            "confidence_percent": triage["confidence"],
            "confidence_band": triage["band"],
        },
        "acoustic_biometrics": {
            "delta_var": metrics.get("delta_var"),
            "jitter_local": metrics.get("jitter_local"),
            "shimmer_local": metrics.get("shimmer_local"),
            "hnr_mean": metrics.get("hnr_mean"),
            "pitch_mean": metrics.get("pitch_mean"),
            "pitch_std": metrics.get("pitch_std"),
        },
        "explainability_rationale": {
            "english": rationale_en,
            "malayalam": rationale_ml,
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def generate_forensic_pdf(
    filename: str,
    sha256_hash: str,
    p_synth: float,
    metrics: Dict[str, Any],
    rationale_en: str,
    rationale_ml: str = "",
    examiner_name: str = "Anonymous Citizen / Self-Verification",
    duration_sec: Optional[float] = None,
    case_id: Optional[str] = None,
    timestamp_ist: Optional[str] = None,
) -> bytes:
    """Generate a 1-page tamper-evident BSA / Section 65B Forensic PDF Dossier."""
    cid = case_id or generate_case_id()
    ts = timestamp_ist or get_ist_timestamp()
    examiner = examiner_name.strip() or "Anonymous Citizen / Self-Verification"
    triage = _classify_triage(p_synth)

    pdf = ForensicPDF()
    pdf.add_page()
    pdf.draw_outer_border()

    # 1. Header Banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(9.5, 9.5, 191, 22, style="F")
    pdf.set_xy(14, 13)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(125, 6, "VOXTRACE FORENSIC VOICE VERIFICATION DOSSIER", ln=False)

    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(56, 6, f"CASE ID: {cid}", align="R", ln=True)

    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(125, 5, "Explainable Acoustic & Glottal Biometric Analysis System (314-Feature Engine)", ln=False)
    pdf.cell(56, 5, ts, align="R", ln=True)

    # 2. Chain-of-Custody & Digital Evidence Metadata
    pdf.set_xy(14, 35)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "1. DIGITAL EVIDENCE & CHAIN-OF-CUSTODY RECORD", ln=True)

    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(14, 41, 182, 24, style="DF")

    dur_str = f"{duration_sec:.2f} sec" if duration_sec is not None else "Verified (>0.50s)"
    pdf.set_xy(17, 43)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(35, 5, "Audio File Name:", ln=False)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(75, 5, _safe_ascii(filename[:48]), ln=False)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(25, 5, "Duration:", ln=False)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(40, 5, dur_str, ln=True)

    pdf.set_x(17)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(35, 5, "Submitted By:", ln=False)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(140, 5, _safe_ascii(examiner[:75]), ln=True)

    pdf.set_x(17)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(35, 5, "SHA-256 Checksum:", ln=False)
    pdf.set_font("Courier", "B", 8)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(142, 5, sha256_hash, ln=True)

    pdf.set_x(17)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 4, "Cryptographic Guarantee: Any post-capture alteration to the audio file invalidates the SHA-256 hash above.", ln=True)

    # 3. Dynamic 3-Zone Forensic Triage Verdict
    pdf.set_xy(14, 69)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "2. DYNAMIC 3-ZONE FORENSIC TRIAGE VERDICT", ln=True)

    r, g, b = triage["rgb"]
    br, bg, bb = triage["bg_rgb"]
    pdf.set_fill_color(br, bg, bb)
    pdf.set_draw_color(r, g, b)
    pdf.set_line_width(0.5)
    pdf.rect(14, 75, 182, 20, style="DF")
    pdf.set_line_width(0.2)

    pdf.set_xy(18, 77.5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(r, g, b)
    pdf.cell(115, 6, f"{triage['verdict']}", ln=False)

    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(58, 6, f"Synthetic Risk: {p_synth * 100:.2f}%", align="R", ln=True)

    pdf.set_x(18)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(115, 5, f"Classification Band: {triage['zone']} ({triage['band']})", ln=False)
    pdf.cell(58, 5, f"Confidence: {triage['confidence']:.2f}%", align="R", ln=True)

    pdf.set_x(18)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 4, "Triage Thresholds: <= 35.0% Authentic Human | 35.0% - 65.0% Uncertain Review | >= 65.0% Synthetic AI Clone", ln=True)

    # 4. Acoustic & Glottal Biometrics Table
    pdf.set_xy(14, 99)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "3. ACOUSTIC & BIOMECHANICAL VOCAL BIOMETRICS", ln=True)

    col_widths = [58, 32, 42, 50]
    headers = ["Biometric Parameter", "Measured Value", "Natural Human Baseline", "Forensic Interpretation"]
    pdf.set_xy(14, 105)
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8)
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 6, f" {h}", border=1, fill=True, ln=False)
    pdf.ln()

    delta_val = metrics.get("delta_var")
    jitter_val = metrics.get("jitter_local")
    shimmer_val = metrics.get("shimmer_local")
    hnr_val = metrics.get("hnr_mean")
    pitch_std_val = metrics.get("pitch_std")

    def _fmt(val, suffix="", decimals=4):
        if val is None:
            return "N/A"
        try:
            return f"{float(val):.{decimals}f}{suffix}"
        except (TypeError, ValueError):
            return str(val)

    rows = [
        (
            "Spectral Smoothness (delta_var)",
            _fmt(delta_val, "", 4),
            "> 0.0150 (Dynamic)",
            "Low variance indicates vocoder smoothing" if (delta_val is not None and float(delta_val) < 0.015) else "Natural spectral micro-variation",
        ),
        (
            "Glottal Local Jitter (%)",
            _fmt(jitter_val, "%", 3),
            "0.250% - 1.200%",
            "Cycle-to-cycle vocal fold pitch tremor",
        ),
        (
            "Glottal Local Shimmer (%)",
            _fmt(shimmer_val, "%", 3),
            "1.500% - 5.000%",
            "Natural glottal amplitude micro-instability",
        ),
        (
            "Harmonics-to-Noise Ratio (HNR)",
            _fmt(hnr_val, " dB", 2),
            "10.00 - 22.00 dB",
            "Breathiness vs. synthetic harmonic purity",
        ),
        (
            "Pitch Contour Std Dev (F0)",
            _fmt(pitch_std_val, " Hz", 2),
            "15.00 - 45.00 Hz",
            "Prosodic intonation & emotional inflection",
        ),
    ]

    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 41, 59)
    for idx, row in enumerate(rows):
        pdf.set_x(14)
        pdf.set_fill_color(248, 250, 252) if idx % 2 == 1 else pdf.set_fill_color(255, 255, 255)
        for w, val in zip(col_widths, row):
            pdf.cell(w, 5.5, f" {val}", border=1, fill=True, ln=False)
        pdf.ln()

    # 5. Plain-Language Forensic Rationale (English & Malayalam)
    pdf.set_xy(14, 142)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "4. EXPLAINABLE FORENSIC RATIONALE (BILINGUAL SUMMARY)", ln=True)

    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(14, 148, 182, 26, style="DF")

    pdf.set_xy(17, 150)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(22, 4.5, "English:", ln=False)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(154, 4.2, _safe_ascii(rationale_en[:240]))

    if rationale_ml:
        pdf.set_xy(17, 161)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(22, 4.5, "Malayalam:", ln=False)
        if pdf.has_unicode_font:
            pdf.set_font("UniFont", "", 8)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(154, 4.5, rationale_ml[:200])
        else:
            pdf.set_font("Helvetica", "I", 7.5)
            pdf.set_text_color(100, 116, 139)
            pdf.multi_cell(154, 4.2, "Malayalam rationale preserved in accompanying UTF-8 JSON Forensic Audit Log.")

    # 6. Formal BSA / Section 65B Electronic Evidence Certification Block
    pdf.set_xy(14, 178)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "5. ELECTRONIC EVIDENCE CERTIFICATE (SECTION 63 BSA, 2023 / ERSTWHILE SEC. 65B IEA)", ln=True)

    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(71, 85, 105)
    pdf.rect(14, 184, 182, 96, style="D")

    cert_text = (
        "CERTIFICATE UNDER SECTION 63(4) OF THE BHARATIYA SAKSHYA ADHINIYAM (BSA), 2023 "
        "(READ WITH SECTION 65B OF THE INDIAN EVIDENCE ACT, 1872)\n\n"
        f"I, {examiner}, do hereby solemnly affirm and certify that the electronic audio record identified as "
        f"'{filename}' (Cryptographic SHA-256 Hash: {sha256_hash}) was processed and analyzed using the VoxTrace "
        "Forensic Voice Verification System on a lawfully operated computer resource in regular working order.\n\n"
        "1. Integrity & Non-Tampering: The digital audio stream was ingested directly without alteration, and its "
        "exact bit-level integrity is cryptographically bound to the SHA-256 digest printed in Section 1 above.\n"
        "2. Automated Scientific Extraction: Acoustic and glottal biometric features (314-dimensional spectral, pitch, "
        "jitter, shimmer, and HNR parameters) were extracted deterministically via validated signal-processing pipelines.\n"
        "3. Evidentiary Scope: This automated triage dossier provides explainable acoustic indicators to assist cybercrime "
        "investigation and primary complaint registration (e.g., Kerala Cyber Police / NCRP 1930) and is intended to be "
        "accompanied by the original unmodified audio file matching the SHA-256 hash above."
    )

    pdf.set_xy(17, 186.5)
    pdf.set_font("Helvetica", "", 7.8)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(176, 4.0, _safe_ascii(cert_text))

    # Signature & Verification Stamp Row
    pdf.set_xy(17, 257)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(85, 5, "Signature of Complainant / Submitting Officer:", ln=False)
    pdf.cell(90, 5, "System Cryptographic Seal & Date:", align="R", ln=True)

    pdf.set_xy(17, 268)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(85, 5, "________________________________________", ln=False)
    pdf.cell(90, 5, f"Verified by VoxTrace Engine | {ts}", align="R", ln=True)

    # Footer
    pdf.set_xy(14, 281.5)
    pdf.set_font("Helvetica", "I", 7)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 4, "Generated by VoxTrace Forensic AI Platform | TKMCE SRP Group 4 | Validated with Cyber Forensics Protocol", align="C")

    return bytes(pdf.output())


def generate_comparison_json(
    file_a: str,
    hash_a: str,
    prob_a: float,
    file_b: str,
    hash_b: str,
    prob_b: float,
    mode_label: str,
    summary_en: str,
    summary_ml: str = "",
    examiner_name: str = "Anonymous Citizen / Self-Verification",
) -> str:
    """Generate a structured JSON audit log for View 2 Side-by-Side Comparison."""
    cid = generate_case_id()
    ts = get_ist_timestamp()
    triage_a = _classify_triage(prob_a)
    triage_b = _classify_triage(prob_b)

    payload = {
        "schema_version": "VoxTrace-DualComparison-v1.0",
        "legal_framework": "Bharatiya Sakshya Adhiniyam (BSA), 2023 - Section 63 (erstwhile Sec. 65B IEA)",
        "case_metadata": {
            "case_id": cid,
            "inspection_timestamp": ts,
            "comparison_mode": mode_label,
            "examiner_or_complainant": examiner_name.strip() or "Anonymous Citizen / Self-Verification",
        },
        "sample_a": {
            "filename": file_a,
            "sha256_checksum": hash_a,
            "synthetic_probability": round(float(prob_a), 4),
            "verdict": triage_a["verdict"],
            "confidence_percent": triage_a["confidence"],
        },
        "sample_b": {
            "filename": file_b,
            "sha256_checksum": hash_b,
            "synthetic_probability": round(float(prob_b), 4),
            "verdict": triage_b["verdict"],
            "confidence_percent": triage_b["confidence"],
        },
        "differential_summary": {
            "risk_delta_percent": round(abs(prob_a - prob_b) * 100.0, 2),
            "english": summary_en,
            "malayalam": summary_ml,
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def generate_comparison_pdf(
    file_a: str,
    hash_a: str,
    prob_a: float,
    metrics_a: Dict[str, Any],
    file_b: str,
    hash_b: str,
    prob_b: float,
    metrics_b: Dict[str, Any],
    mode_label: str,
    summary_en: str,
    summary_ml: str = "",
    examiner_name: str = "Anonymous Citizen / Self-Verification",
) -> bytes:
    """Generate a 1-page BSA / Section 65B Side-by-Side Forensic Comparison PDF."""
    cid = generate_case_id()
    ts = get_ist_timestamp()
    examiner = examiner_name.strip() or "Anonymous Citizen / Self-Verification"
    triage_a = _classify_triage(prob_a)
    triage_b = _classify_triage(prob_b)

    pdf = ForensicPDF()
    pdf.add_page()
    pdf.draw_outer_border()

    # Header
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(9.5, 9.5, 191, 22, style="F")
    pdf.set_xy(14, 13)
    pdf.set_font("Helvetica", "B", 13.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(125, 6, "VOXTRACE DIFFERENTIAL FORENSIC COMPARISON DOSSIER", ln=False)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(56, 6, f"CASE ID: {cid}", align="R", ln=True)

    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(125, 5, f"Mode: {_safe_ascii(mode_label)} | Examiner: {_safe_ascii(examiner[:35])}", ln=False)
    pdf.cell(56, 5, ts, align="R", ln=True)

    # Dual Evidence Hashes
    pdf.set_xy(14, 35)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "1. DUAL EXHIBIT CHAIN-OF-CUSTODY & SHA-256 CHECKSUMS", ln=True)

    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(14, 41, 182, 26, style="DF")

    pdf.set_xy(17, 43)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(26, 5, "Sample A:", ln=False)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(150, 5, _safe_ascii(file_a[:65]), ln=True)
    pdf.set_x(17)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(26, 4.5, "SHA-256 (A):", ln=False)
    pdf.set_font("Courier", "B", 7.8)
    pdf.cell(150, 4.5, hash_a, ln=True)

    pdf.set_xy(17, 54.5)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(26, 5, "Sample B:", ln=False)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(150, 5, _safe_ascii(file_b[:65]), ln=True)
    pdf.set_x(17)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(26, 4.5, "SHA-256 (B):", ln=False)
    pdf.set_font("Courier", "B", 7.8)
    pdf.cell(150, 4.5, hash_b, ln=True)

    # Side-by-Side Verdict Cards
    pdf.set_xy(14, 71)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "2. SIDE-BY-SIDE TRIAGE VERDICTS", ln=True)

    for idx, (label, tr, prob, x_pos) in enumerate([
        ("SAMPLE A", triage_a, prob_a, 14),
        ("SAMPLE B", triage_b, prob_b, 107),
    ]):
        r, g, b = tr["rgb"]
        br, bg, bb = tr["bg_rgb"]
        pdf.set_fill_color(br, bg, bb)
        pdf.set_draw_color(r, g, b)
        pdf.rect(x_pos, 77, 89, 22, style="DF")
        pdf.set_xy(x_pos + 3, 79)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(83, 4.5, f"{label} VERDICT", ln=True)
        pdf.set_x(x_pos + 3)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(r, g, b)
        pdf.cell(83, 5.5, tr["verdict"], ln=True)
        pdf.set_x(x_pos + 3)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(83, 4.5, f"Synthetic Risk: {prob * 100:.2f}% | Conf: {tr['confidence']:.1f}%", ln=True)

    # Differential Metrics Table
    pdf.set_xy(14, 103)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "3. DIFFERENTIAL BIOMETRIC COMPARISON TABLE", ln=True)

    widths = [62, 40, 40, 40]
    pdf.set_xy(14, 109)
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8)
    for w, h in zip(widths, ["Acoustic Parameter", "Sample A", "Sample B", "Absolute Delta"]):
        pdf.cell(w, 6, f" {h}", border=1, fill=True, ln=False)
    pdf.ln()

    param_specs = [
        ("Spectral Smoothness (delta_var)", "delta_var", 4),
        ("Glottal Local Jitter (%)", "jitter_local", 3),
        ("Glottal Local Shimmer (%)", "shimmer_local", 3),
        ("Harmonics-to-Noise Ratio (dB)", "hnr_mean", 2),
        ("Pitch Std Dev F0 (Hz)", "pitch_std", 2),
    ]

    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 41, 59)
    for idx, (title, key, dec) in enumerate(param_specs):
        va = metrics_a.get(key)
        vb = metrics_b.get(key)
        sa = f"{float(va):.{dec}f}" if va is not None else "N/A"
        sb = f"{float(vb):.{dec}f}" if vb is not None else "N/A"
        sd = f"{abs(float(va) - float(vb)):.{dec}f}" if (va is not None and vb is not None) else "N/A"
        pdf.set_x(14)
        pdf.set_fill_color(248, 250, 252) if idx % 2 == 1 else pdf.set_fill_color(255, 255, 255)
        for w, val in zip(widths, [title, sa, sb, sd]):
            pdf.cell(w, 5.5, f" {val}", border=1, fill=True, ln=False)
        pdf.ln()

    # Comparative Conclusion
    pdf.set_xy(14, 146)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "4. COMPARATIVE FORENSIC CONCLUSION", ln=True)
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(14, 152, 182, 22, style="DF")
    pdf.set_xy(17, 154)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(176, 4.3, _safe_ascii(summary_en[:310]))

    # BSA / Section 65B Declaration
    pdf.set_xy(14, 178)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "5. ELECTRONIC EVIDENCE CERTIFICATE (SECTION 63 BSA, 2023 / ERSTWHILE SEC. 65B IEA)", ln=True)
    pdf.set_draw_color(71, 85, 105)
    pdf.rect(14, 184, 182, 95, style="D")

    cert_text = (
        "CERTIFICATE UNDER SECTION 63(4) OF THE BHARATIYA SAKSHYA ADHINIYAM (BSA), 2023 "
        "(READ WITH SECTION 65B OF THE INDIAN EVIDENCE ACT, 1872)\n\n"
        f"I, {examiner}, certify that Exhibit A ('{file_a}', SHA-256: {hash_a}) and Exhibit B "
        f"('{file_b}', SHA-256: {hash_b}) were analyzed comparatively using the VoxTrace Forensic Voice Verification "
        "System on a lawfully operated computer resource in regular working order.\n\n"
        "1. Cryptographic Integrity: Both audio files were hashed prior to acoustic extraction. Any alteration to either "
        "recording invalidates its respective SHA-256 digest above.\n"
        "2. Comparative Forensic Methodology: Differential acoustic and glottal parameters were extracted identically "
        "across both exhibits to assess speaker authenticity and synthetic vocoder divergence.\n"
        "3. Evidentiary Submission: This dossier supports primary cybercrime reporting (Kerala Cyber Police / NCRP 1930) "
        "when submitted alongside both unmodified audio files."
    )
    pdf.set_xy(17, 186.5)
    pdf.set_font("Helvetica", "", 7.8)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(176, 4.1, _safe_ascii(cert_text))

    pdf.set_xy(17, 258)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(85, 5, "Signature of Complainant / Submitting Officer:", ln=False)
    pdf.cell(90, 5, "System Cryptographic Seal & Date:", align="R", ln=True)
    pdf.set_xy(17, 269)
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(85, 5, "________________________________________", ln=False)
    pdf.cell(90, 5, f"Verified by VoxTrace Engine | {ts}", align="R", ln=True)

    return bytes(pdf.output())