
from pathlib import Path


# Root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset path
RAW_DATA_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"

# Artifact directory
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Machine learning configuration
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
TEST_SIZE = 0.20
