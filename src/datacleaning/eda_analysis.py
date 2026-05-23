def dataset_overview(df):
    """Return basic dataset overview."""
    return {
        "shape": df.shape,
        "size": df.size,
        "columns": list(df.columns),
        "dtypes": df.dtypes
    }

def numerical_features(df):
    return df.select_dtypes(include="number").columns.tolist()

def categorical_features(df):
    return df.select_dtypes(include="object").columns.tolist()
