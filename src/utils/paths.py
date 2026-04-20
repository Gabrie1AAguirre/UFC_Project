# src/utils/paths.py
import os
from pathlib import Path

# Setup project root path dynamically
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Define directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
SRC_DIR = PROJECT_ROOT / "src"

# Create necessary directories if they don't exist
for dir_path in [PROCESSED_DATA_DIR, MODELS_DIR, ARTIFACTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
