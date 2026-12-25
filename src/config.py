"""Centralized configuration for paths, features, and training defaults."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = (
    PROJECT_ROOT / "dataset" / "bank-additional" / "bank-additional" / "bank-additional-full.csv"
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
LOGISTIC_MODEL_PATH = ARTIFACTS_DIR / "bank_logistic_tf.keras"
MLP_MODEL_PATH = ARTIFACTS_DIR / "bank_mlp_tf.keras"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FRONTEND_DATA_PATH = PROJECT_ROOT / "frontend" / "src" / "data" / "reportData.json"

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def get_cors_origins() -> list[str]:
    """Read comma-separated CORS origins from CORS_ORIGINS env var or return local defaults."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]

TARGET_COLUMN = "y"
LEAKAGE_COLUMN = "duration"
PDAYS_SENTINEL = 999
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "was_previously_contacted",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
