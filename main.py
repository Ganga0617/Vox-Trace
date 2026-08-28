from extractor import ForensicExtractor
from trainer import ForensicTrainer

def run_mvp():
    extractor=ForensicExtractor()
    trainer=ForensicTrainer(extractor)

    dataset=trainer.load_dataset()

    if dataset.empty:
        print("\n[!!!] No data found. Please add audio files to data/real and data/synthetic.")
        return

    dataset.to_csv("forensic_features_backup.csv", index=False)
    print("\n[SUCCESS] Features saved to forensic_features_backup.csv")

    feature_names,accuracy = trainer.train(dataset)

    trainer.save_model("forensic_model.joblib")
    
    print("\n" + "=" * 30)
    print("   FORENSIC ANALYSIS REPORT")
    print("=" * 30)
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")
    print("\nTop Forensic Cues (Why it flagged the audio):")

    importance_list=trainer.get_important(feature_names)
    for name,score in importance_list:
        print(f" - {name:12}: {score:.4f}")
        print("=" * 30)

if __name__ == "__main__":
    run_mvp()
