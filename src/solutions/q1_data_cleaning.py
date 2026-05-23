import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = BASE_DIR / "data" / "raw" / "superstore.csv"
CLEANED_FILE = BASE_DIR / "data" / "processed" / "cleaned.csv"


def run_q1_data_cleaning():
    df = pd.read_csv(RAW_FILE)

    print("Q1 iv: Original shape:", df.shape)
    print("Q1 iv: Original size:", df.size)
    print("\nQ1 iv: Original datatypes:")
    print(df.dtypes)

    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace(".", "_", regex=False)
    )

    print("\nQ1 i: Missing values before cleaning:")
    print(df.isnull().sum())

    unknown_columns = [col for col in ["ji_lu_shu", "market2"] if col in df.columns]
    df = df.drop(columns=unknown_columns)
    print("\nQ1 iii: Unknown columns removed:", unknown_columns)

    for col in ["order_date", "ship_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    critical_cols = [
        col for col in ["order_id", "product_id", "customer_id", "order_date"]
        if col in df.columns
    ]
    df = df.dropna(subset=critical_cols)

    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    print("\nQ1 i: Missing values after cleaning:")
    print(df.isnull().sum())

    duplicates_before = df.duplicated().sum()
    df = df.drop_duplicates()
    duplicates_after = df.duplicated().sum()

    print("\nQ1 ii: Duplicate rows before removal:", duplicates_before)
    print("Q1 ii: Duplicate rows after removal:", duplicates_after)

    print("\nQ1 iv: Cleaned shape:", df.shape)
    print("Q1 iv: Cleaned size:", df.size)
    print("\nQ1 iv: Cleaned datatypes:")
    print(df.dtypes)

    CLEANED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED_FILE, index=False)

    print("\nCleaned CSV saved at:", CLEANED_FILE)

    return df


if __name__ == "__main__":
    run_q1_data_cleaning()