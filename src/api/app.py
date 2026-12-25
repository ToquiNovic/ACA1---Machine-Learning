"""FastAPI application serving the TensorFlow Bank Marketing model via Uvicorn."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ClientFeaturesRequest,
    HealthResponse,
    PredictionResponse,
)
from src.config import ARTIFACTS_DIR, METRICS_PATH, PREPROCESSOR_PATH, get_cors_origins
from src.ml.preprocessing import engineer_features


@dataclass
class ModelBundle:
    """Loaded preprocessing pipeline, TensorFlow model, and metadata."""

    preprocessor: Any
    model: tf.keras.Model
    model_name: str
    threshold: float
    test_metrics: dict[str, Any]


def load_model_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> ModelBundle:
    """Load persisted preprocessor, TensorFlow model, and metrics metadata."""
    metrics_path = artifacts_dir / METRICS_PATH.name
    preprocessor_path = artifacts_dir / PREPROCESSOR_PATH.name

    if not metrics_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(
            "Missing model artifacts. Run `uv run python -m src.ml.train` first."
        )

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    active = metrics_data["active_serving_model"]
    model_path = artifacts_dir / active["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Active TensorFlow model file not found: {model_path}")

    preprocessor = joblib.load(preprocessor_path)
    model = tf.keras.models.load_model(model_path)

    return ModelBundle(
        preprocessor=preprocessor,
        model=model,
        model_name=str(active["name"]),
        threshold=float(active["threshold"]),
        test_metrics=dict(active["test_metrics"]),
    )


def _classify_propensity(probability: float) -> str:
    if probability >= 0.65:
        return "high"
    if probability >= 0.35:
        return "medium"
    return "low"


def _predict_batch(
    bundle: ModelBundle,
    items: list[ClientFeaturesRequest],
) -> list[PredictionResponse]:
    raw_df = pd.DataFrame([item.to_feature_dict() for item in items])
    engineered_df = engineer_features(raw_df, include_duration=False)
    features = bundle.preprocessor.transform(engineered_df).astype(np.float32)
    probs = bundle.model.predict(features, verbose=0).ravel()

    responses: list[PredictionResponse] = []
    for prob_raw in probs:
        prob = round(float(prob_raw), 4)
        subscribed = prob >= bundle.threshold
        responses.append(
            PredictionResponse(
                subscribed=subscribed,
                predicted_label="yes" if subscribed else "no",
                probability=prob,
                threshold_used=round(bundle.threshold, 4),
                propensity_segment=_classify_propensity(prob),
                model_name=bundle.model_name,
            )
        )
    return responses


def create_app(artifacts_dir: Path = ARTIFACTS_DIR) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.bundle = load_model_bundle(artifacts_dir)
        yield

    application = FastAPI(
        title="ACA 1 - Bank Marketing Term Deposit API",
        description=(
            "Supervised classification API built with TensorFlow and FastAPI/Uvicorn "
            "to predict term deposit subscription without pre-call duration leakage."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    cors_origins = get_cors_origins()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    def _get_bundle() -> ModelBundle:
        bundle = getattr(application.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
        return bundle

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        bundle = _get_bundle()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            active_model=bundle.model_name,
            threshold=bundle.threshold,
            test_metrics=bundle.test_metrics,
        )

    @application.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
    def predict(payload: ClientFeaturesRequest) -> PredictionResponse:
        bundle = _get_bundle()
        return _predict_batch(bundle, [payload])[0]

    @application.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["Prediction"],
    )
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        bundle = _get_bundle()
        return BatchPredictionResponse(predictions=_predict_batch(bundle, payload.clients))

    return application


app = create_app()
