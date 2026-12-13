import os
import io
import soundfile as sf
import pandas as pd
from tqdm import tqdm
from huggingface_hub import HfFileSystem

# 1. PATHS & AUTHENTICATION
DESKTOP_DIR = os.path.join(os.path.expanduser("~"), "Desktop")
BASE_DIR = os.path.join(DESKTOP_DIR, "VoxTrace_Dataset", "raw", "mlaad")
SYNTH_DIR = os.path.join(BASE_DIR, "synthetic")
os.makedirs(SYNTH_DIR, exist_ok=True)

HF_TOKEN = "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"
MAX_SAMPLES = 2000

existing_files = [f for f in os.listdir(SYNTH_DIR) if f.endswith('.wav')]
synth_count = len(existing_files)

print(f"Target Directory: {SYNTH_DIR}")
print(f"Already saved: {synth_count}/{MAX_SAMPLES} files")

if synth_count >= MAX_SAMPLES:
    print("All 2,000 synthetic audio files are already downloaded!")
    exit(0)

# 2. DYNAMICALLY RESOLVE PARQUET FILES VIA HF FILESYSTEM
print("\nScanning MLAAD repository for valid data files...")
fs = HfFileSystem(token=HF_TOKEN)

# Find all actual .parquet files regardless of internal subfolder structures
all_parquet_files = fs.glob("datasets/mueller91/MLAAD/**/*.parquet")

if not all_parquet_files:
    print("[Error] No parquet files found in the dataset repository.")
    exit(1)

print(f"Found {len(all_parquet_files)} remote partition files. Starting extraction...")

# 3. STREAM & EXTRACT WAV FILES
pbar = tqdm(total=MAX_SAMPLES, initial=synth_count, desc="Extracting Audio Clips")

for remote_path in all_parquet_files:
    if synth_count >= MAX_SAMPLES:
        break

    try:
        # Read file directly into pandas dataframe via Hugging Face Filesystem
        with fs.open(remote_path, "rb") as f:
            df = pd.read_parquet(f)

        for idx, row in df.iterrows():
            if synth_count >= MAX_SAMPLES:
                break

            out_path = os.path.join(SYNTH_DIR, f"mlaad_synth_{synth_count:05d}.wav")

            if not os.path.exists(out_path):
                audio_dict = row["audio"]
                audio_bytes = audio_dict["bytes"]

                # Extract audio payload to disk
                data, sample_rate = sf.read(io.BytesIO(audio_bytes))
                sf.write(out_path, data, sample_rate)

            synth_count += 1
            pbar.update(1)

    except Exception as e:
        print(f"\n[Warning] Skipped partition due to read error: {e}")
        continue

pbar.close()

print(f"\nSuccess! Successfully saved {synth_count} synthetic WAV samples.")
print(f"Folder location: {SYNTH_DIR}")