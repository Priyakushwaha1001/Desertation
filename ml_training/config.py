"""Central configuration for the currency recognition training pipeline."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "saved_models"
LOGS_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

# Create dirs
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Kaggle dataset slugs
DATASETS = {
    "multi_country": "cashcoin/currency-recognition",
    "euro":          "dnlbrky/euro-banknotes",
    "indian":        "harshsinha07/indian-currency-notes-dataset",
}

# Image settings
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Training hyper-parameters
BATCH_SIZE      = 32
NUM_EPOCHS      = 30
LEARNING_RATE   = 1e-4
WEIGHT_DECAY    = 1e-4
DROPOUT_RATE    = 0.4
PATIENCE        = 7            # early-stopping patience
SCHEDULER_STEP  = 7
SCHEDULER_GAMMA = 0.5

# Accuracy threshold below which fallback model is loaded
MIN_ACCURACY_THRESHOLD = 0.75

# Train / val / test split
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Model names
MODEL_NAMES = ["baseline_cnn", "resnet50", "mobilenetv3"]
BEST_MODEL_NAME = "best_model.pth"

# Flask API
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5001
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# Fallback pre-trained model (HuggingFace Hub)
FALLBACK_MODEL_REPO   = "google/mobilenet_v3_large_100_224"
FALLBACK_MODEL_FILE   = MODELS_DIR / "fallback_mobilenetv3.pth"
