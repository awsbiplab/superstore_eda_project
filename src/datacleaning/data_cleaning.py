import pandas as pd

UNKNOWN_COLUMNS = ["ji_lu_shu", "market2"]

def clean_column_names(df):
    """Standardize column names to lowercase snake_case."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace(".", "_", regex=False)
    )
    return df

def remove_unknown_columns(df):
    """Remove unknown/unhelpful columns if present."""
    df = df.copy()
    cols_to_drop = [col for col in UNKNOWN_COLUMNS if col in df.columns]
    return df.drop(columns=cols_to_drop), cols_to_drop

def handle_duplicates(df):
    """Remove duplicate rows."""
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    return df, before - after

def convert_dates(df):
    """Convert date columns to datetime format if present."""
    df = df.copy()
    for col in ["order_date", "ship_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def clean_data(df):
    """Full cleaning pipeline."""
    df = clean_column_names(df)
    df, dropped_cols = remove_unknown_columns(df)
    df, duplicate_count = handle_duplicates(df)
    df = convert_dates(df)

    summary = {
        "dropped_columns": dropped_cols,
        "duplicates_removed": duplicate_count,
        "missing_values": df.isnull().sum()
    }

    return df, summary
