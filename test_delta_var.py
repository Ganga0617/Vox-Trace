import sys
from pathlib import Path
import os

# 1. Setup Base Directory (Ensures paths work no matter where you run the terminal from)
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.ml.extractor import ForensicExtractor

# ==========================================
# 2. File Paths (Automatically points to the folder where this script lives)
# ==========================================
REAL_AUDIO_FILE = BASE_DIR / "real_test.wav"      
SYNTH_AUDIO_FILE = BASE_DIR / "synth_test.wav"    

def main():
    print(" Starting delta_var Verification Test...\n")
    
    # 3. Safety Check: Do the files actually exist?
    if not REAL_AUDIO_FILE.exists():
        print(f"❌ ERROR: '{REAL_AUDIO_FILE.name}' not found in {BASE_DIR}")
        return
    if not SYNTH_AUDIO_FILE.exists():
        print(f"❌ ERROR: '{SYNTH_AUDIO_FILE.name}' not found in {BASE_DIR}")
        return

    # 4. Initialize the extractor
    extractor = ForensicExtractor()
    
    # 5. Test Real Voice
    print(f"🔍 Testing REAL voice: {REAL_AUDIO_FILE.name}")
    real_features = extractor.compute_features(str(REAL_AUDIO_FILE))
    if real_features:
        print(f"   ✅ Real voice delta_var: {real_features['delta_var']:.6f}")
        print(f"   (Bonus check) pitch_mean: {real_features.get('pitch_mean', 0):.2f}")
    else:
        print("   ❌ Failed to extract features. Is the file > 2 seconds or corrupted?")
        
    print("-" * 60)
    
    # 6. Test Synthetic Voice
    print(f"🔍 Testing SYNTHETIC voice: {SYNTH_AUDIO_FILE.name}")
    synth_features = extractor.compute_features(str(SYNTH_AUDIO_FILE))
    if synth_features:
        print(f"   ✅ Synthetic voice delta_var: {synth_features['delta_var']:.6f}")
        print(f"   (Bonus check) pitch_mean: {synth_features.get('pitch_mean', 0):.2f}")
    else:
        print("   ❌ Failed to extract features. Is the file > 2 seconds or corrupted?")
        
    print("-" * 60)
    
    # 7. Compare Results
    if real_features and synth_features:
        real_val = real_features['delta_var']
        synth_val = synth_features['delta_var']
        
        print("📊 FINAL VERDICT:")
        if real_val > synth_val:
            print(f"   ✅ SUCCESS! Real ({real_val:.6f}) > Synthetic ({synth_val:.6f})")
            print("   🎉 Your extractor is correctly capturing the 'smoothness artifact'!")
        else:
            print(f"   ⚠️ WARNING: Synthetic ({synth_val:.6f}) >= Real ({real_val:.6f})")
            print("   💡 The model might struggle to separate them using ONLY delta_var.")
            print("   💡 Fix: Ensure audio is clean, >3 seconds, and not heavily compressed (no WhatsApp audio).")

if __name__ == "__main__":
    main()