import sys
import os
import logging
import argparse

# -----------------------------------------------------------------------------
# 1. PATH RESOLUTION (Crucial for nested project structures)
# This ensures Python can find the 'src' folder even if you run this script 
# from a different directory.
# -----------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir) if os.path.basename(current_dir) == 'src' else current_dir
sys.path.append(root_dir)

# -----------------------------------------------------------------------------
# 2. IMPORTS & CONFIGURATION
# -----------------------------------------------------------------------------
try:
    from src.ml.extractor import ForensicExtractor
    from src.ml.trainer import ForensicTrainer
    from src.core.config import MODEL_PATH, FEATURES_BACKUP_PATH, DATASET_DIR
except ImportError as e:
    print(f"[CRITICAL] Import Error: {e}")
    print("Make sure you are running this from the root 'VoxTrace' directory.")
    sys.exit(1)

# Setup basic logging for process tracking
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 3. CORE PIPELINE LOGIC
# -----------------------------------------------------------------------------
def run_training_pipeline():
    """
    Executes the end-to-end ML pipeline: 
    Extract Features -> Save CSV -> Train Model -> Save Model -> Generate Report.
    """
    logger.info("="*50)
    logger.info("Starting VoxTrace Forensic Training Pipeline...")
    logger.info("="*50)

    try:
        # Step 1: Initialize components
        logger.info("Initializing Forensic Extractor and Trainer...")
        extractor = ForensicExtractor()
        trainer = ForensicTrainer(extractor)

        # Step 2: Load and Extract Data
        logger.info(f"Loading dataset from: {DATASET_DIR}")
        dataset = trainer.load_dataset()

        if dataset.empty:
            logger.error(f"No data found in {DATASET_DIR}. Please add audio files to data/real and data/synthetic.")
            return

        # Step 3: Save Extracted Features (Backup)
        logger.info(f"Saving extracted features to {FEATURES_BACKUP_PATH}...")
        os.makedirs(os.path.dirname(FEATURES_BACKUP_PATH), exist_ok=True)
        dataset.to_csv(FEATURES_BACKUP_PATH, index=False)
        logger.info(f"Successfully saved {len(dataset)} feature rows.")

        # Step 4: Train the Model
        logger.info("Training Random Forest Classifier... (This may take a moment)")
        feature_names, accuracy = trainer.train(dataset)

        # Step 5: Save the Serialized Model
        logger.info(f"Saving trained model to {MODEL_PATH}...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        trainer.save_model(MODEL_PATH)

        # Step 6: Generate Forensic Report
        logger.info("Pipeline complete! Generating Forensic Analysis Report...")
        importance_list = trainer.get_important(feature_names)
        print_forensic_report(accuracy, importance_list)

    except Exception as e:
        logger.error(f"Pipeline failed unexpectedly: {e}", exc_info=True)

# -----------------------------------------------------------------------------
# 4. FORMATTED REPORT OUTPUT
# -----------------------------------------------------------------------------
def print_forensic_report(accuracy, importance_list):
    """Prints a clean, formatted console report of the model's performance."""
    print("\n" + "=" * 50)
    print("       VOXTRACE FORENSIC ANALYSIS REPORT")
    print("=" * 50)
    print(f"Overall Detection Accuracy: {accuracy * 100:.2f}%")
    print("-" * 50)
    print("Top Forensic Cues (Feature Importance):")
    print("-" * 50)
    
    # Print top 10 features to avoid cluttering the console
    for i, (name, score) in enumerate(importance_list[:10], 1):
        print(f" {i:2}. {name:<20} : {score:.4f}")
        
    print("=" * 50)
    print("Model saved successfully. Ready for deployment in app.py!\n")

# -----------------------------------------------------------------------------
# 5. ENTRY POINT
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Optional: Add argparse here later if you want to pass CLI arguments 
    # (e.g., python main.py --dataset ./custom_data/)
    run_training_pipeline()