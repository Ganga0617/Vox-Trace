#!/usr/bin/env python3
"""
VoxTrace Day 18 Unit Test Suite & Proof-of-Work Table
Location: scripts/test_day18_intent.py

Tests 5 representative dialogues across benign speech, borderline extortion
escalation (0.35 - 0.65), and high-confidence synthetic audio.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.intent_detector import IntentDetector

# ANSI terminal colors (supported in Windows Terminal / PowerShell)
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
CYAN = "\033[96m"
RESET = "\033[0m"


TEST_CASES = [
    {
        "id": "T1 (Benign EN)",
        "p_synth": 0.18,
        "transcript": "Hi mom, I reached college safely and will call you in the evening.",
        "expected": "REAL",
    },
    {
        "id": "T2 (Benign ML)",
        "p_synth": 0.24,
        "transcript": "Amma njan office-il ethi, rathri vegam varam.",
        "expected": "REAL",
    },
    {
        "id": "T3 (Borderline Extortion)",
        "p_synth": 0.48,
        "transcript": "This is CBI cyber crime. You are under digital arrest, transfer money via U P I.",
        "expected": "SUSPICIOUS_THREAT",
    },
    {
        "id": "T4 (Borderline ML Scam)",
        "p_synth": 0.52,
        "transcript": "Sir police pidichu, apakatam undayi. Vegam O T P parayu, aarodum parayaruth.",
        "expected": "SUSPICIOUS_THREAT",
    },
    {
        "id": "T5 (High-Risk Synth)",
        "p_synth": 0.88,
        "transcript": "Your bank account is blocked. Share your OTP immediately to avoid police custody.",
        "expected": "SYNTHETIC",
    },
]


def colorize_verdict(verdict: str) -> str:
    if verdict == "REAL":
        return f"{GREEN}{BOLD}{verdict}{RESET}"
    if verdict == "SUSPICIOUS_THREAT":
        return f"{YELLOW}{BOLD}{verdict}{RESET}"
    return f"{RED}{BOLD}{verdict}{RESET}"


def main() -> None:
    detector = IntentDetector()
    print(f"\n{CYAN}{BOLD}=== VOXTRACE DAY 18: MULTIMODAL FUSION (ACOUSTIC + SCAM INTENT) ==={RESET}")
    print("Formula: Risk_final = 0.7 * P_synth + 0.3 * P_intent | Escalation Band: 0.35 - 0.65\n")

    header = (
        f"{'Case':<26} | {'P_synth':>7} | {'P_intent':>8} | {'Risk_fin':>8} | "
        f"{'Keywords Matched':<32} | {'Verdict':<18} | {'Test'}"
    )
    print(BOLD + header + RESET)
    print("-" * len(header))

    passed = 0
    for tc in TEST_CASES:
        res = detector.fuse_scores(
            p_synth=tc["p_synth"],
            transcript=tc["transcript"],
        )
        verdict = res["final_verdict"]
        ok = verdict == tc["expected"]
        if ok:
            passed += 1

        kw_str = ", ".join(res["matched_keywords"][:4]) or "-"
        if len(kw_str) > 32:
            kw_str = kw_str[:29] + "..."

        status = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(
            f"{tc['id']:<26} | {res['p_synth']:>7.2f} | {res['p_intent']:>8.2f} | "
            f"{res['risk_final']:>8.4f} | {kw_str:<32} | "
            f"{colorize_verdict(verdict):<27} | {status}"
        )

    print("-" * len(header))
    print(f"\n{BOLD}Unit Test Summary:{RESET} {passed}/{len(TEST_CASES)} Passed")

    # Show plain-language Trigger Card example for T3
    sample_t3 = detector.fuse_scores(
        p_synth=TEST_CASES[2]["p_synth"],
        transcript=TEST_CASES[2]["transcript"],
    )
    print(f"\n{YELLOW}{BOLD}Trigger Words Card Preview (T3 — Borderline Escalation):{RESET}")
    print(f"  EN: {sample_t3['warning_en']}")
    print(f"  ML: {sample_t3['warning_ml']}\n")

    if passed != len(TEST_CASES):
        sys.exit(1)


if __name__ == "__main__":
    main()