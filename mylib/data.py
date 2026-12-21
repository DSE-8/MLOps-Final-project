"""
Shared dataset loading and splitting helpers.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

SEED = 42
RAW_DATA_PATH = "data/raw/healthcare-dataset-stroke-data.csv"
DEVICE = "cpu"  # "cuda" if torch.cuda.is_available() else "cpu"


def get_splits(
    csv_path: str = RAW_DATA_PATH, label_col: str = "stroke", test_size: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate stratified train and validation/test splits."""

    df = pd.read_csv(csv_path)

    y_ser = df[label_col]

    # Split
    X_train_df, X_val_df, y_train_ser, y_val_ser = train_test_split(
        df.drop(columns=[label_col, "id"]),
        y_ser,
        test_size=test_size,
        stratify=y_ser,
        random_state=SEED,
    )

    return (
        X_train_df,
        np.ascontiguousarray(y_train_ser.to_numpy(dtype=np.int64)),
        X_val_df,
        np.ascontiguousarray(y_val_ser.to_numpy(dtype=np.int64)),
    )


def build_pipeline(X_sample: pd.DataFrame, model) -> Pipeline:
    cat_cols = X_sample.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    num_cols = X_sample.select_dtypes(
        exclude=["object", "category", "string"]
    ).columns.tolist()

    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )
