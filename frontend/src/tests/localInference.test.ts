import { describe, expect, it } from "vitest";

import reportJson from "../data/reportData.json";
import { runExportedModelForward, transformClientFeatures } from "../lib/localInference";
import type { ReportDataBundle } from "../types/report";

const report = reportJson as unknown as ReportDataBundle;

describe("localInference numerical parity with TensorFlow", () => {
  it("produces 63 transformed features matching Python ColumnTransformer", () => {
    const preset = report.referencePresets[0];
    const vector = transformClientFeatures(preset.payload, report.inferenceBundle.preprocessor);
    expect(vector).toHaveLength(report.datasetMeta.n_transformed_features);
  });

  it("matches Keras Logistic Regression probabilities within 1e-4", () => {
    const modelSpec = report.inferenceBundle.models.logistic_tf_balanced;
    for (const preset of report.referencePresets) {
      const vector = transformClientFeatures(preset.payload, report.inferenceBundle.preprocessor);
      const prob = runExportedModelForward(vector, modelSpec);
      expect(Math.abs(prob - preset.expectedLogisticProbability)).toBeLessThan(1e-4);
    }
  });

  it("matches Keras MLP probabilities within 1e-4", () => {
    const modelSpec = report.inferenceBundle.models.mlp_tf_balanced;
    for (const preset of report.referencePresets) {
      const vector = transformClientFeatures(preset.payload, report.inferenceBundle.preprocessor);
      const prob = runExportedModelForward(vector, modelSpec);
      expect(Math.abs(prob - preset.expectedMlpProbability)).toBeLessThan(1e-4);
    }
  });
});
