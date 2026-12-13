import os
import pandas as pd
from src.ml.extractor import ForensicExtractor

def generate_dataset_csv(audio_dir, output_csv):
    extractor = ForensicExtractor()
    data = []
    
    # Assuming your dataset folder has two subfolders: 'real' and 'synthetic'
    for label in ['real', 'synthetic']:
        folder_path = os.path.join(audio_dir, label)
        if not os.path.exists(folder_path):
            print(f"⚠️ Warning: Folder '{folder_path}' not found. Skipping.")
            continue
            
        files = [f for f in os.listdir(folder_path) if f.endswith(('.wav', '.mp3', '.flac'))]
        print(f"\n🎧 Processing {len(files)} files for class: {label}")
        
        for i, file in enumerate(files):
            file_path = os.path.join(folder_path, file)
            features = extractor.compute_features(file_path)
            
            if features:
                features['label'] = label # Add the target label
                data.append(features)
                
            # Print progress every 50 files
            if (i + 1) % 50 == 0:
                print(f"   ✅ Processed {i + 1}/{len(files)} files...")
                
    if not data:
        print("❌ No features extracted. Check your dataset path and audio files.")
        return

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"\n🎉 Success! Feature matrix saved to {output_csv}")
    print(f"   Rows: {len(df)} | Columns: {len(df.columns)}")

if __name__ == "__main__":
    # 👇 CHANGE THIS to the path of your raw audio dataset folder
    DATASET_PATH = "./dataset" 
    
    # 👇 This is where the new CSV will be saved
    OUTPUT_CSV = "./dataset/features_v2.csv" 
    
    generate_dataset_csv(DATASET_PATH, OUTPUT_CSV)