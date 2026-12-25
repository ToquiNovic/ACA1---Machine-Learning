"""Data loading, feature engineering, and leak-free preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATASET_PATH,
    LEAKAGE_COLUMN,
    NUMERIC_FEATURES,
    PDAYS_SENTINEL,
    RANDOM_STATE,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class PreparedSplits:
    """Container for raw and transformed train/validation/test splits."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: list[str]
    duplicates_removed: int


def load_raw_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the Bank Marketing CSV dataset using semicolon delimiter."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    return pd.read_csv(dataset_path, sep=";")


def engineer_features(
    df: pd.DataFrame,
    *,
    include_duration: bool = False,
    unknown_as_missing: bool = False,
) -> pd.DataFrame:
    """Apply deterministic feature transformations shared across training and inference.

    Args:
        df: Input DataFrame with raw feature columns.
        include_duration: Keep ``duration`` when True (benchmark only); drop by default
            to avoid pre-call target leakage.
        unknown_as_missing: Convert literal ``"unknown"`` strings to ``NaN`` so the
            categorical imputer replaces them with the training mode.

    Returns:
        Transformed DataFrame ready for the scikit-learn ColumnTransformer.
    """
    out = df.copy()

    if not include_duration and LEAKAGE_COLUMN in out.columns:
        out = out.drop(columns=[LEAKAGE_COLUMN])

    if "pdays" in out.columns:
        pdays_numeric = pd.to_numeric(out["pdays"], errors="coerce")
        out["was_previously_contacted"] = (
            pdays_numeric.notna() & (pdays_numeric != PDAYS_SENTINEL)
        ).astype(int)
        out["pdays"] = pdays_numeric.replace(PDAYS_SENTINEL, np.nan)

    if unknown_as_missing:
        for col in CATEGORICAL_FEATURES:
            if col in out.columns:
                out[col] = out[col].replace("unknown", np.nan)

    return out


def build_preprocessor(include_duration: bool = False) -> ColumnTransformer:
    """Create the scikit-learn preprocessing pipeline for numeric and categorical columns."""
    numeric_cols = list(NUMERIC_FEATURES)
    if include_duration:
        numeric_cols.append(LEAKAGE_COLUMN)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def prepare_splits(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    include_duration: bool = False,
    unknown_as_missing: bool = False,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> PreparedSplits:
    """Load, clean, split (stratified), and fit preprocessing exclusively on training data."""
    raw_df = load_raw_dataset(dataset_path)
    initial_rows = len(raw_df)
    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(clean_df)

    y = (clean_df[TARGET_COLUMN].str.strip().str.lower() == "yes").astype(np.int32).to_numpy()
    X_raw = clean_df.drop(columns=[TARGET_COLUMN])
    X_engineered = engineer_features(
        X_raw,
        include_duration=include_duration,
        unknown_as_missing=unknown_as_missing,
    )

    X_train_val, X_test_df, y_train_val, y_test = train_test_split(
        X_engineered,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    relative_val_size = val_size / (1.0 - test_size)
    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    preprocessor = build_preprocessor(include_duration=include_duration)
    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_val = preprocessor.transform(X_val_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    return PreparedSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        preprocessor=preprocessor,
        feature_names=feature_names,
        duplicates_removed=duplicates_removed,
    )
