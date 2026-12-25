"""Export real EDA statistics, metrics, and TensorFlow weights for the static web UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DEFAULT_DATASET_PATH,
    FRONTEND_DATA_PATH,
    LOGISTIC_MODEL_PATH,
    METRICS_PATH,
    MLP_MODEL_PATH,
    NUMERIC_FEATURES,
    PDAYS_SENTINEL,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
)
from src.ml.evaluate import evaluate_predictions
from src.ml.models import build_logistic_regression
from src.ml.preprocessing import engineer_features, load_raw_dataset, prepare_splits

MONTH_ORDER = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

REFERENCE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "conservative",
        "label": "Perfil Conservador (Euribor Alto)",
        "description": "Cliente sin historial previo durante campaña con tasas Euribor elevadas (2008).",
        "payload": {
            "age": 48,
            "job": "blue-collar",
            "marital": "married",
            "education": "basic.9y",
            "default": "unknown",
            "housing": "yes",
            "loan": "no",
            "contact": "telephone",
            "month": "may",
            "day_of_week": "mon",
            "campaign": 4,
            "pdays": 999,
            "previous": 0,
            "poutcome": "nonexistent",
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191.0,
        },
    },
    {
        "id": "digital_opportunity",
        "label": "Oportunidad Digital (Euribor Bajo)",
        "description": "Contacto celular en primavera con tasas Euribor bajas y confianza moderada.",
        "payload": {
            "age": 32,
            "job": "technician",
            "marital": "single",
            "education": "university.degree",
            "default": "no",
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "month": "mar",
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
        },
    },
    {
        "id": "loyal_success",
        "label": "Cliente Fidelizado (Éxito Previo)",
        "description": "Cliente jubilado contactado recientemente con respuesta exitosa en campaña anterior.",
        "payload": {
            "age": 64,
            "job": "retired",
            "marital": "married",
            "education": "university.degree",
            "default": "no",
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "month": "oct",
            "day_of_week": "tue",
            "campaign": 1,
            "pdays": 5,
            "previous": 2,
            "poutcome": "success",
            "emp.var.rate": -3.4,
            "cons.price.idx": 92.431,
            "cons.conf.idx": -26.9,
            "euribor3m": 0.715,
            "nr.employed": 5017.5,
        },
    },
]


def _extract_dense_layers(model: tf.keras.Model) -> list[dict[str, Any]]:
    """Serialize Dense layers (weights, biases, activation) in forward-pass order."""
    layers_out: list[dict[str, Any]] = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            kernel, bias = layer.get_weights()
            activation = layer.activation.__name__
            layers_out.append(
                {
                    "name": layer.name,
                    "activation": activation,
                    "kernel": [[round(float(v), 7) for v in row] for row in kernel],
                    "bias": [round(float(v), 7) for v in bias],
                }
            )
    return layers_out


def _extract_preprocessor_bundle(preprocessor: Any) -> dict[str, Any]:
    """Extract imputer, scaler, and one-hot categories from the fitted ColumnTransformer."""
    num_pipe = preprocessor.named_transformers_["num"]
    cat_pipe = preprocessor.named_transformers_["cat"]

    num_imputer = num_pipe.named_steps["imputer"]
    num_scaler = num_pipe.named_steps["scaler"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    cat_encoder = cat_pipe.named_steps["encoder"]

    return {
        "numericColumns": list(NUMERIC_FEATURES),
        "numericMedians": [round(float(v), 7) for v in num_imputer.statistics_],
        "numericMeans": [round(float(v), 7) for v in num_scaler.mean_],
        "numericScales": [round(float(v), 7) for v in num_scaler.scale_],
        "categoricalColumns": list(CATEGORICAL_FEATURES),
        "categoricalFillValues": [str(v) for v in cat_imputer.statistics_],
        "categoricalCategories": [[str(c) for c in cats] for cats in cat_encoder.categories_],
        "pdaysSentinel": PDAYS_SENTINEL,
    }


def _compute_duration_leakage_benchmark(dataset_path: Path) -> dict[str, Any]:
    """Run a deterministic benchmark including `duration` to quantify target leakage."""
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    splits_leak = prepare_splits(dataset_path=dataset_path, include_duration=True)
    leak_model = build_logistic_regression(input_dim=splits_leak.X_train.shape[1])
    leak_model.fit(
        splits_leak.X_train,
        splits_leak.y_train,
        validation_data=(splits_leak.X_val, splits_leak.y_val),
        epochs=20,
        batch_size=256,
        verbose=0,
    )
    leak_probs = leak_model.predict(splits_leak.X_test, batch_size=1024, verbose=0).ravel()
    return evaluate_predictions(splits_leak.y_test, leak_probs, threshold=0.50)


def _compute_dataset_summary(dataset_path: Path) -> dict[str, Any]:
    """Compute real EDA summary statistics for the web dashboard."""
    raw_df = load_raw_dataset(dataset_path)
    total_rows = int(len(raw_df))
    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    unique_rows = int(len(clean_df))
    duplicates_removed = total_rows - unique_rows

    yes_count = int((clean_df["y"] == "yes").sum())
    no_count = int((clean_df["y"] == "no").sum())

    unknown_columns = []
    for col in CATEGORICAL_FEATURES:
        cnt = int((clean_df[col] == "unknown").sum())
        if cnt > 0:
            unknown_columns.append(
                {
                    "column": col,
                    "count": cnt,
                    "percentage": round(cnt / unique_rows * 100, 2),
                }
            )
    unknown_columns.sort(key=lambda item: item["count"], reverse=True)

    month_stats = []
    for m in MONTH_ORDER:
        sub = clean_df[clean_df["month"] == m]
        if len(sub) == 0:
            continue
        conv = float((sub["y"] == "yes").mean() * 100)
        month_stats.append(
            {
                "month": m,
                "contacts": int(len(sub)),
                "conversionRate": round(conv, 2),
            }
        )

    euribor_bins = [
        ("<= 1.5% (Bajo)", clean_df["euribor3m"] <= 1.5),
        ("1.5% - 3.5% (Medio)", (clean_df["euribor3m"] > 1.5) & (clean_df["euribor3m"] <= 3.5)),
        ("> 3.5% (Alto)", clean_df["euribor3m"] > 3.5),
    ]
    euribor_stats = []
    for label, mask in euribor_bins:
        sub = clean_df[mask]
        euribor_stats.append(
            {
                "bucket": label,
                "contacts": int(len(sub)),
                "conversionRate": round(float((sub["y"] == "yes").mean() * 100), 2),
            }
        )

    duration_by_class = []
    for label in ("no", "yes"):
        vals = clean_df.loc[clean_df["y"] == label, "duration"]
        duration_by_class.append(
            {
                "label": "Suscribió (yes)" if label == "yes" else "No suscribió (no)",
                "medianSeconds": round(float(vals.median()), 1),
                "meanSeconds": round(float(vals.mean()), 1),
                "p75Seconds": round(float(vals.quantile(0.75)), 1),
            }
        )

    return {
        "originalRows": total_rows,
        "duplicatesRemoved": duplicates_removed,
        "uniqueRows": unique_rows,
        "classDistribution": [
            {"label": "No suscribió (no)", "key": "no", "count": no_count, "percentage": round(no_count / unique_rows * 100, 2)},
            {"label": "Suscribió (yes)", "key": "yes", "count": yes_count, "percentage": round(yes_count / unique_rows * 100, 2)},
        ],
        "pdaysSentinelPercentage": round(float((clean_df["pdays"] == PDAYS_SENTINEL).mean() * 100), 2),
        "unknownByColumn": unknown_columns,
        "conversionByMonth": month_stats,
        "conversionByEuribor": euribor_stats,
        "durationByClass": duration_by_class,
    }


def export_web_report(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    output_path: Path = FRONTEND_DATA_PATH,
    *,
    include_duration_benchmark: bool = True,
) -> dict[str, Any]:
    """Generate the consolidated JSON bundle consumed by the Amplify React frontend."""
    metrics_path = artifacts_dir / METRICS_PATH.name
    preprocessor_path = artifacts_dir / PREPROCESSOR_PATH.name
    logistic_path = artifacts_dir / LOGISTIC_MODEL_PATH.name
    mlp_path = artifacts_dir / MLP_MODEL_PATH.name

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    preprocessor = joblib.load(preprocessor_path)
    logistic_model = tf.keras.models.load_model(logistic_path)
    mlp_model = tf.keras.models.load_model(mlp_path)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    logistic_weights = logistic_model.get_layer("logistic_output").get_weights()[0].ravel()
    coef_pairs = [
        {"feature": name.replace("num__", "").replace("cat__", ""), "weight": round(float(w), 4)}
        for name, w in zip(feature_names, logistic_weights)
    ]
    coef_pairs.sort(key=lambda item: item["weight"], reverse=True)
    top_positive = coef_pairs[:10]
    top_negative = sorted(coef_pairs[-10:], key=lambda item: item["weight"])

    # Compute exact reference predictions from Keras for vitest parity tests
    preset_df = pd.DataFrame([preset["payload"] for preset in REFERENCE_PRESETS])
    engineered_df = engineer_features(preset_df, include_duration=False)
    transformed = preprocessor.transform(engineered_df).astype(np.float32)

    logistic_probs = logistic_model.predict(transformed, verbose=0).ravel()
    mlp_probs = mlp_model.predict(transformed, verbose=0).ravel()

    reference_cases = []
    for idx, preset in enumerate(REFERENCE_PRESETS):
        reference_cases.append(
            {
                **preset,
                "expectedLogisticProbability": round(float(logistic_probs[idx]), 6),
                "expectedMlpProbability": round(float(mlp_probs[idx]), 6),
            }
        )

    duration_benchmark = (
        _compute_duration_leakage_benchmark(dataset_path)
        if include_duration_benchmark
        else None
    )

    bundle = {
        "generatedAtUtc": metrics_data["generated_at_utc"],
        "datasetMeta": metrics_data["dataset"],
        "datasetSummary": _compute_dataset_summary(dataset_path),
        "activeServingModel": metrics_data["active_serving_model"],
        "models": metrics_data["models"],
        "durationLeakageBenchmark": duration_benchmark,
        "histories": metrics_data["histories"],
        "topCoefficients": {
            "positive": top_positive,
            "negative": top_negative,
        },
        "referencePresets": reference_cases,
        "inferenceBundle": {
            "preprocessor": _extract_preprocessor_bundle(preprocessor),
            "models": {
                "mlp_tf_balanced": {
                    "name": "mlp_tf_balanced",
                    "displayName": "Red Neuronal MLP (TensorFlow)",
                    "threshold": float(metrics_data["models"]["mlp_tf_balanced"]["threshold"]),
                    "layers": _extract_dense_layers(mlp_model),
                },
                "logistic_tf_balanced": {
                    "name": "logistic_tf_balanced",
                    "displayName": "Regresión Logística (TensorFlow)",
                    "threshold": float(metrics_data["models"]["logistic_tf_balanced"]["threshold"]),
                    "layers": _extract_dense_layers(logistic_model),
                },
            },
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


if __name__ == "__main__":
    result = export_web_report()
    print(f"Exported web report bundle to {FRONTEND_DATA_PATH}")
    print(f"Reference presets exported: {len(result['referencePresets'])}")
