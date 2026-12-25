"""Tests for exporting TensorFlow artifacts and EDA summaries for the web frontend."""

from __future__ import annotations

from pathlib import Path

from src.ml.export_web import export_web_report
from src.ml.train import run_training
from tests.test_api import _build_synthetic_csv


def test_export_web_report_creates_valid_bundle(tmp_path: Path) -> None:
    csv_path = tmp_path / "bank.csv"
    artifacts_dir = tmp_path / "artifacts"
    out_json = tmp_path / "reportData.json"

    _build_synthetic_csv(csv_path)
    run_training(dataset_path=csv_path, artifacts_dir=artifacts_dir, epochs=2, batch_size=8)

    bundle = export_web_report(
        dataset_path=csv_path,
        artifacts_dir=artifacts_dir,
        output_path=out_json,
        include_duration_benchmark=False,
    )

    assert out_json.exists()
    assert bundle["datasetSummary"]["originalRows"] == 30
    assert len(bundle["referencePresets"]) == 3
    assert "mlp_tf_balanced" in bundle["inferenceBundle"]["models"]
    assert "logistic_tf_balanced" in bundle["inferenceBundle"]["models"]
    for preset in bundle["referencePresets"]:
        assert 0.0 <= preset["expectedMlpProbability"] <= 1.0
        assert 0.0 <= preset["expectedLogisticProbability"] <= 1.0
