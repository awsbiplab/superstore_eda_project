import pandas as pd
from src.config import RAW_FILE

def load_data(path=RAW_FILE):
    """Load the raw Superstore CSV dataset."""
    return pd.read_csv(path)
