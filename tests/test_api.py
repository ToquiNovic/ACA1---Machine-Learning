"""Integration tests for the FastAPI + Uvicorn inference service."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.ml.train import run_training


def _build_synthetic_csv(csv_path: Path) -> None:
    rows = []
    for idx in range(30):
        rows.append(
            {
                "age": 24 + (idx % 30),
                "job": "technician" if idx % 2 == 0 else "admin.",
                "marital": "married" if idx % 3 == 0 else "single",
                "education": "university.degree",
                "default": "no",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "may",
                "day_of_week": "thu",
                "duration": 120 + idx * 10,
                "campaign": 1 + (idx % 3),
                "pdays": 999 if idx % 4 != 0 else 5,
                "previous": 0 if idx % 4 != 0 else 1,
                "poutcome": "nonexistent" if idx % 4 != 0 else "success",
                "emp.var.rate": -1.8 if idx % 2 == 0 else 1.1,
                "cons.price.idx": 92.893,
                "cons.conf.idx": -46.2,
                "euribor3m": 1.299 if idx % 2 == 0 else 4.857,
                "nr.employed": 5099.1 if idx % 2 == 0 else 5191.0,
                "y": "yes" if idx % 4 == 0 else "no",
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, sep=";", index=False)


def _valid_payload() -> dict[str, object]:
    return {
        "age": 42,
        "job": "technician",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "thu",
        "campaign": 1,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp.var.rate": -1.8,
        "cons.price.idx": 92.893,
        "cons.conf.idx": -46.2,
        "euribor3m": 1.299,
        "nr.employed": 5099.1,
    }


def test_health_and_predict_endpoints(tmp_path: Path) -> None:
    csv_path = tmp_path / "bank.csv"
    artifacts_dir = tmp_path / "artifacts"
    _build_synthetic_csv(csv_path)

    run_training(dataset_path=csv_path, artifacts_dir=artifacts_dir, epochs=2, batch_size=8)

    app = create_app(artifacts_dir=artifacts_dir)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True

        pred_resp = client.post("/predict", json=_valid_payload())
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert 0.0 <= pred_data["probability"] <= 1.0
        assert pred_data["predicted_label"] in {"yes", "no"}
        assert pred_data["propensity_segment"] in {"low", "medium", "high"}

        batch_resp = client.post(
            "/predict/batch",
            json={"clients": [_valid_payload(), _valid_payload()]},
        )
        assert batch_resp.status_code == 200
        assert len(batch_resp.json()["predictions"]) == 2

        invalid_payload = _valid_payload()
        invalid_payload["age"] = 10  # below ge=18
        bad_resp = client.post("/predict", json=invalid_payload)
        assert bad_resp.status_code == 422

        cors_resp = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
