import os
import io
import time
import soundfile as sf
from datasets import load_dataset, Audio
from tqdm import tqdm

# Desktop location setup
DESKTOP_DIR = os.path.join(os.path.expanduser("~"), "Desktop")
BASE_DIR = os.path.join(DESKTOP_DIR, "VoxTrace_Dataset", "raw", "for_norm")
REAL_DIR = os.path.join(BASE_DIR, "real")
SYNTH_DIR = os.path.join(BASE_DIR, "synthetic")

os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(SYNTH_DIR, exist_ok=True)

print(f"Target Directory: {BASE_DIR}")
print("Connecting to Hugging Face...")

# 1. Load dataset in streaming mode
dataset = load_dataset(
    "ArissBandoss/fake_or_real_dataset_for_norm", 
    split="train", 
    streaming=True
)

# 2. DISABLE automatic torchcodec audio decoding
dataset = dataset.cast_column("audio", Audio(decode=False))

real_count = 0
synth_count = 0
MAX_PER_CLASS = 7000

for attempt in range(5):
    try:
        for sample in tqdm(dataset, desc="Downloading FoR dataset"):
            if real_count >= MAX_PER_CLASS and synth_count >= MAX_PER_CLASS:
                break
                
            audio_data = sample["audio"]
            label = sample.get("label")
            is_real = (label in [0, "0", "real", "human", "bonafide"])
            
            # Read raw bytes directly using soundfile to bypass torchcodec DLL requirements
            audio_bytes = audio_data["bytes"]
            data, sample_rate = sf.read(io.BytesIO(audio_bytes))
            
            if is_real and real_count < MAX_PER_CLASS:
                out_path = os.path.join(REAL_DIR, f"for_real_{real_count:05d}.wav")
                sf.write(out_path, data, sample_rate)
                real_count += 1
            elif not is_real and synth_count < MAX_PER_CLASS:
                out_path = os.path.join(SYNTH_DIR, f"for_synth_{synth_count:05d}.wav")
                sf.write(out_path, data, sample_rate)
                synth_count += 1

        break  # Exit loop when completed successfully

    except Exception as e:
        print(f"\n[Warning] Connection reset or stream delay: {e}")
        print("Retrying stream in 3 seconds...")
        time.sleep(3)

print(f"\nFinished! Saved {real_count} REAL files and {synth_count} SYNTHETIC files.")