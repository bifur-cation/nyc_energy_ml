"""
features.py — scikit-learn ColumnTransformer pipeline for the NYC energy dataset.

Encapsulates all transforms so they can be:
  - fit on train, applied to test (no leakage)
  - serialized with the model via joblib / MLflow
  - extended without touching train.py
"""

import polars as pl
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COL, ALL_FEATURES


def polars_to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """Convert Polars → Pandas for scikit-learn compatibility."""
    return df.to_pandas()


def build_preprocessor() -> ColumnTransformer:
    """
    Returns an unfitted ColumnTransformer that handles:
      - numeric: median imputation → standard scaling
      - categorical: mode imputation → ordinal encoding (handles unseen via -1)

    OrdinalEncoder is preferred over OneHotEncoder for tree models (XGBoost,
    LightGBM) — they handle integer-coded categoricals natively and it avoids
    high-cardinality dimensionality explosion.
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",      # drop columns not listed (e.g. property_name)
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return ordered feature names after fitting (useful for SHAP)."""
    return list(preprocessor.get_feature_names_out())


def prepare_Xy(
    df: pl.DataFrame | pd.DataFrame,
    feature_cols: list[str] = ALL_FEATURES,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split a DataFrame into X (features) and y (target).
    Filters to only the columns that actually exist in df.
    """
    if isinstance(df, pl.DataFrame):
        df = polars_to_pandas(df)

    available_features = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(available_features)
    if missing:
        print(f"[features] Warning: missing columns will be skipped: {missing}")

    X = df[available_features].copy()
    y = df[target_col].copy()
    return X, y


def engineer_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optional: add hand-crafted features on top of the base set.
    Call before prepare_Xy if you want these included.
    """
    df = df.copy()

    # Log floor area (compresses right skew)
    if "gross_floor_area" in df.columns:
        df["log_floor_area"] = np.log1p(df["gross_floor_area"])

    # Decade built — coarser than year, sometimes improves generalization
    if "year_built" in df.columns:
        df["decade_built"] = (df["year_built"] // 10) * 10

    return df
