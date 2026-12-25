"""End-to-end training script for TensorFlow models and comparative benchmarks."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_DATASET_PATH,
    LOGISTIC_MODEL_PATH,
    METRICS_PATH,
    MLP_MODEL_PATH,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
)
from src.ml.evaluate import evaluate_predictions, find_optimal_threshold
from src.ml.models import build_logistic_regression, build_mlp_classifier
from src.ml.preprocessing import PreparedSplits, prepare_splits


def _compute_balanced_class_weights(y_train: np.ndarray) -> dict[int, float]:
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def _train_tf_model(
    model: tf.keras.Model,
    splits: PreparedSplits,
    *,
    class_weight: dict[int, float] | None,
    epochs: int = 40,
    batch_size: int = 256,
    calibrate_threshold: bool = True,
) -> tuple[tf.keras.Model, dict[str, Any], dict[str, list[float]]]:
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        splits.X_train,
        splits.y_train,
        validation_data=(splits.X_val, splits.y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )

    val_probs = model.predict(splits.X_val, batch_size=1024, verbose=0).ravel()
    threshold = find_optimal_threshold(splits.y_val, val_probs) if calibrate_threshold else 0.50
    val_metrics = evaluate_predictions(splits.y_val, val_probs, threshold=threshold)

    test_probs = model.predict(splits.X_test, batch_size=1024, verbose=0).ravel()
    test_metrics = evaluate_predictions(splits.y_test, test_probs, threshold=threshold)
    test_metrics["val_f1_score"] = val_metrics["f1_score"]
    test_metrics["epochs_trained"] = len(history.history["loss"])

    history_serializable = {
        key: [round(float(v), 5) for v in values]
        for key, values in history.history.items()
    }
    return model, test_metrics, history_serializable


def run_training(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    *,
    epochs: int = 40,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run preprocessing, train TensorFlow models and benchmark, and persist artifacts."""
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    splits = prepare_splits(dataset_path=dataset_path, include_duration=False)
    input_dim = splits.X_train.shape[1]
    balanced_weights = _compute_balanced_class_weights(splits.y_train)

    # 1. Logistic Regression in TensorFlow (unweighted baseline, threshold 0.50)
    logistic_unweighted_model, logistic_unweighted_metrics, _ = _train_tf_model(
        build_logistic_regression(input_dim=input_dim),
        splits,
        class_weight=None,
        epochs=epochs,
        batch_size=batch_size,
        calibrate_threshold=False,
    )

    # 2. Logistic Regression in TensorFlow (balanced class weights + calibrated threshold)
    logistic_balanced_model, logistic_balanced_metrics, logistic_history = _train_tf_model(
        build_logistic_regression(input_dim=input_dim),
        splits,
        class_weight=balanced_weights,
        epochs=epochs,
        batch_size=batch_size,
        calibrate_threshold=True,
    )

    # 3. Shallow MLP Classifier in TensorFlow (balanced class weights + calibrated threshold)
    mlp_model, mlp_metrics, mlp_history = _train_tf_model(
        build_mlp_classifier(input_dim=input_dim),
        splits,
        class_weight=balanced_weights,
        epochs=epochs,
        batch_size=batch_size,
        calibrate_threshold=True,
    )

    # 4. Scikit-Learn LogisticRegression reference benchmark
    sk_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    sk_model.fit(splits.X_train, splits.y_train)
    sk_val_probs = sk_model.predict_proba(splits.X_val)[:, 1]
    sk_thr = find_optimal_threshold(splits.y_val, sk_val_probs)
    sk_test_probs = sk_model.predict_proba(splits.X_test)[:, 1]
    sk_metrics = evaluate_predictions(splits.y_test, sk_test_probs, threshold=sk_thr)

    # Persist preprocessor and TensorFlow models
    preprocessor_path = artifacts_dir / PREPROCESSOR_PATH.name
    logistic_model_path = artifacts_dir / LOGISTIC_MODEL_PATH.name
    mlp_model_path = artifacts_dir / MLP_MODEL_PATH.name
    metrics_path = artifacts_dir / METRICS_PATH.name

    joblib.dump(splits.preprocessor, preprocessor_path)
    logistic_balanced_model.save(logistic_model_path)
    mlp_model.save(mlp_model_path)

    # Select best TensorFlow model for serving based on validation F1-score
    tf_candidates = {
        "logistic_tf_balanced": (logistic_balanced_metrics, logistic_model_path.name),
        "mlp_tf_balanced": (mlp_metrics, mlp_model_path.name),
    }
    active_model_name = max(
        tf_candidates,
        key=lambda name: float(tf_candidates[name][0]["val_f1_score"]),
    )
    active_metrics, active_model_file = tf_candidates[active_model_name]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path.relative_to(dataset_path.parents[3]))
            if len(dataset_path.parents) > 3
            else dataset_path.name,
            "duplicates_removed": splits.duplicates_removed,
            "train_samples": int(len(splits.y_train)),
            "val_samples": int(len(splits.y_val)),
            "test_samples": int(len(splits.y_test)),
            "positive_rate_train": round(float(splits.y_train.mean()), 4),
            "n_transformed_features": int(input_dim),
            "include_duration": False,
        },
        "active_serving_model": {
            "name": active_model_name,
            "model_file": active_model_file,
            "threshold": active_metrics["threshold"],
            "test_metrics": active_metrics,
        },
        "models": {
            "logistic_tf_unweighted": logistic_unweighted_metrics,
            "logistic_tf_balanced": logistic_balanced_metrics,
            "mlp_tf_balanced": mlp_metrics,
            "logistic_sklearn_balanced": sk_metrics,
        },
        "histories": {
            "logistic_tf_balanced": logistic_history,
            "mlp_tf_balanced": mlp_history,
        },
    }

    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_training()
    print(json.dumps(summary["models"], indent=2))
    print(f"Active serving model: {summary['active_serving_model']['name']}")
