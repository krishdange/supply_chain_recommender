import pandas as pd
import os

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load dataset from a CSV file path.
    Returns a pandas DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"❌ File not found: {filepath}")

    df = pd.read_csv(filepath)

    # Logging
    print("\n📂 Dataset loaded successfully!")
    print(f"➡ Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    return df


def get_data_quality_report(df: pd.DataFrame):
    """
    Generates an enhanced data quality report for the dataset.
    Includes stats required by main.py
    """
    if df is None:
        return None

    total_rows = df.shape[0]
    total_columns = df.shape[1]
    memory_usage_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    duplicate_rows = df.duplicated().sum()

    missing_values = df.isnull().sum()
    missing_percentage = (missing_values / total_rows) * 100

    schema = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Missing Values": missing_values,
        "Missing %": missing_percentage.round(2),
        "Unique Values": df.nunique()
    })

    return {
        "schema": schema,
        "total_rows": total_rows,
        "total_columns": total_columns,
        "memory_usage_mb": memory_usage_mb,
        "duplicate_rows": duplicate_rows,
        "missing_values": missing_values.to_dict(),
        "missing_percentage": missing_percentage.to_dict()
    }
