from pathlib import Path
import pandas as pd


DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "insurance.csv"


def load_data(file_path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """
    Load data from a CSV file and preprocess it by removing duplicates and missing values.

    Args:
        file_path (str | Path): The path to the CSV file.

    Returns:
        pd.DataFrame: The loaded and preprocessed data.

    """

    df = pd.read_csv(file_path, encoding="utf-8")

    df = df.drop_duplicates() # Removes duplicate rows from the DataFrame.

    df = df.dropna() # Removes rows with missing values from the DataFrame.

    return df
