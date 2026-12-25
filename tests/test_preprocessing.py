"""Unit tests for feature engineering and leak-free preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.preprocessing import engineer_features, prepare_splits


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "age": 35,
                "job": "technician",
                "marital": "single",
                "education": "university.degree",
                "default": "no",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "may",
                "day_of_week": "mon",
                "duration": 250,
                "campaign": 1,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp.var.rate": -1.8,
                "cons.price.idx": 92.893,
                "cons.conf.idx": -46.2,
                "euribor3m": 1.299,
                "nr.employed": 5099.1,
                "y": "no",
            },
            {
                "age": 52,
                "job": "unknown",
                "marital": "married",
                "education": "high.school",
                "default": "unknown",
                "housing": "no",
                "loan": "no",
                "contact": "telephone",
                "month": "jun",
                "day_of_week": "thu",
                "duration": 410,
                "campaign": 2,
                "pdays": 6,
                "previous": 1,
                "poutcome": "success",
                "emp.var.rate": -2.9,
                "cons.price.idx": 92.201,
                "cons.conf.idx": -31.4,
                "euribor3m": 0.884,
                "nr.employed": 5076.2,
                "y": "yes",
            },
        ]
    )


def test_engineer_features_drops_duration_and_handles_pdays() -> None:
    df = _make_sample_df().drop(columns=["y"])
    out = engineer_features(df, include_duration=False)

    assert "duration" not in out.columns
    assert out["was_previously_contacted"].tolist() == [0, 1]
    assert np.isnan(out.loc[0, "pdays"])
    assert out.loc[1, "pdays"] == 6.0
    assert out.loc[0, "job"] == "technician"
    assert out.loc[1, "job"] == "unknown"


def test_engineer_features_unknown_as_missing() -> None:
    df = _make_sample_df().drop(columns=["y"])
    out = engineer_features(df, unknown_as_missing=True)
    assert pd.isna(out.loc[1, "job"])
    assert pd.isna(out.loc[1, "default"])


def test_prepare_splits_deduplicates_and_prevents_leakage(tmp_path: Path) -> None:
    base = _make_sample_df()
    # Build 40 rows (20 'no', 20 'yes' with slight variations + 1 exact duplicate)
    rows = []
    for idx in range(20):
        r0 = base.iloc[0].to_dict()
        r0["age"] = 25 + idx
        r1 = base.iloc[1].to_dict()
        r1["age"] = 40 + idx
        rows.extend([r0, r1])
    rows.append(rows[0].copy())  # exact duplicate

    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, sep=";", index=False)

    splits = prepare_splits(csv_path, include_duration=False)

    assert splits.duplicates_removed == 1
    assert not any("duration" in name for name in splits.feature_names)
    assert splits.X_train.shape[0] + splits.X_val.shape[0] + splits.X_test.shape[0] == 40
    assert splits.X_train.dtype == np.float32
    assert set(np.unique(splits.y_test)).issubset({0, 1})
