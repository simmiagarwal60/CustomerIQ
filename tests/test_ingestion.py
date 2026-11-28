
import pandas as pd
import pytest

from src.data.ingestion import DataIngestion


@pytest.fixture
def sample_data():

    row = {
        column: "sample"
        for column in DataIngestion.REQUIRED_COLUMNS
    }

    row["customerID"] = "CUST-001"
    row["Churn"] = "Yes"

    return pd.DataFrame([row])


def test_valid_data(sample_data):

    ingestion = DataIngestion()
    ingestion.validate_data(sample_data)


def test_missing_columns(sample_data):

    invalid_data = sample_data.drop(columns=["Churn"])

    with pytest.raises(ValueError, match="Missing columns"):
        DataIngestion().validate_data(invalid_data)


def test_empty_dataset():

    with pytest.raises(ValueError, match="Dataset is empty"):
        DataIngestion().validate_data(pd.DataFrame())


def test_missing_file(tmp_path):

    ingestion = DataIngestion(tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError):
        ingestion.load_data()


def test_invalid_target(sample_data):

    sample_data["Churn"] = "Unknown"

    with pytest.raises(ValueError, match="Invalid target"):
        DataIngestion().validate_data(sample_data)


def test_duplicate_customer_ids(sample_data):

    duplicate_data = pd.concat(
        [sample_data, sample_data],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        DataIngestion().validate_data(duplicate_data)


def test_missing_customer_id(sample_data):

    sample_data["customerID"] = None

    with pytest.raises(ValueError, match="Missing customer"):
        DataIngestion().validate_data(sample_data)


def test_ingestion_pipeline(sample_data, tmp_path):

    file_path = tmp_path / "customers.csv"

    sample_data.to_csv(file_path, index=False)

    result = DataIngestion(file_path).run()

    pd.testing.assert_frame_equal(result, sample_data)
