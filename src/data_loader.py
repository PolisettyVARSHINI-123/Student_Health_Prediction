from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student_health_yrbs2023.csv"


def load_data(file_path: str | Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the Student Mental Health Prediction dataset.

    Args:
        file_path: Path to the CSV dataset.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the dataset is empty.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    try:
        df = pd.read_csv(file_path)
    except Exception as error:
        raise ValueError(
            f"Unable to load dataset: {error}"
        ) from error

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


if __name__ == "__main__":
    data = load_data()

    print("Dataset loaded successfully!")
    print("Shape:", data.shape)
    print("\nFirst five rows:")
    print(data.head())
