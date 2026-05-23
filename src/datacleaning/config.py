from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

RAW_FILE = RAW_DATA_DIR / "superstore.csv"
CLEANED_FILE = PROCESSED_DATA_DIR / "superstore_cleaned.csv"
