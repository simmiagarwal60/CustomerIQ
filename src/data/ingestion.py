
import logging
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


class DataIngestion:

    REQUIRED_COLUMNS = {
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    }

    def __init__(self, file_path: Path = RAW_DATA_PATH):
        self.file_path = Path(file_path)

    def load_data(self) -> pd.DataFrame:

        logger.info("Starting data ingestion")

        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        df = pd.read_csv(self.file_path)

        logger.info(
            "Dataset loaded: %d rows and %d columns",
            df.shape[0],
            df.shape[1]
        )

        return df

    def validate_data(self, df: pd.DataFrame) -> None:

        if df.empty:
            raise ValueError("Dataset is empty")

        missing_columns = (
            self.REQUIRED_COLUMNS - set(df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing columns: {sorted(missing_columns)}"
            )

        if df["customerID"].isna().any():
            raise ValueError("Missing customer IDs detected")

        if df["customerID"].duplicated().any():
            raise ValueError("Duplicate customer IDs detected")

        valid_labels = {"Yes", "No"}

        if not df["Churn"].isin(valid_labels).all():
            raise ValueError("Invalid target labels detected")

        logger.info("Data validation successful")

    def run(self) -> pd.DataFrame:

        df = self.load_data()

        self.validate_data(df)

        logger.info("Data ingestion completed successfully")

        return df


if __name__ == "__main__":

    ingestion = DataIngestion()

    df = ingestion.run()

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nTarget distribution:")
    print(df["Churn"].value_counts())
