"""Functions to read and preprocess CSV files for Rappi Ops Intelligence."""

import os
import glob
import pandas as pd


RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")


def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """Load a single CSV file into a DataFrame.

    Args:
        filepath: Absolute or relative path to the CSV file.
        **kwargs: Additional keyword arguments forwarded to ``pd.read_csv``.

    Returns:
        Loaded DataFrame.
    """
    return pd.read_csv(filepath, **kwargs)


def load_all_raw_csvs(**kwargs) -> dict[str, pd.DataFrame]:
    """Load every CSV file found under ``data/raw/``.

    Returns:
        A dictionary mapping the file stem (filename without extension) to its
        corresponding DataFrame.
    """
    pattern = os.path.join(RAW_DATA_DIR, "*.csv")
    files = glob.glob(pattern)
    datasets: dict[str, pd.DataFrame] = {}
    for filepath in files:
        key = os.path.splitext(os.path.basename(filepath))[0]
        datasets[key] = load_csv(filepath, **kwargs)
    return datasets


def save_processed(df: pd.DataFrame, filename: str) -> str:
    """Save a cleaned DataFrame to ``data/processed/``.

    Args:
        df: DataFrame to persist.
        filename: Destination filename (e.g. ``"orders_clean.csv"``).

    Returns:
        Full path of the saved file.
    """
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    dest = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_csv(dest, index=False)
    return dest


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply common cleaning steps to a raw DataFrame.

    Steps applied:
    - Strip whitespace from string column names.
    - Drop fully-duplicate rows.
    - Attempt to parse columns that look like dates.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df.drop_duplicates(inplace=True)

    for col in df.columns:
        if "date" in col.lower() or "fecha" in col.lower() or "time" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True)
            except (ValueError, TypeError):
                pass

    return df
