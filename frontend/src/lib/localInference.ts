import type {
  ClientPayload,
  ExportedModelSpec,
  PredictionResult,
  PreprocessorSpec,
} from "../types/report";

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function applyActivation(value: number, activation: string): number {
  if (activation === "relu") {
    return value > 0 ? value : 0;
  }
  if (activation === "sigmoid") {
    return sigmoid(value);
  }
  return value;
}

export function transformClientFeatures(
  payload: ClientPayload,
  preprocessor: PreprocessorSpec,
): number[] {
  const pdaysNumeric = Number(payload.pdays);
  const wasPreviouslyContacted =
    Number.isFinite(pdaysNumeric) && pdaysNumeric !== preprocessor.pdaysSentinel ? 1 : 0;
  const cleanPdays = pdaysNumeric === preprocessor.pdaysSentinel ? Number.NaN : pdaysNumeric;

  const vector: number[] = [];

  preprocessor.numericColumns.forEach((col, index) => {
    let rawValue: number;
    if (col === "was_previously_contacted") {
      rawValue = wasPreviouslyContacted;
    } else if (col === "pdays") {
      rawValue = cleanPdays;
    } else {
      rawValue = Number(payload[col as keyof ClientPayload]);
    }

    const imputed = Number.isFinite(rawValue) ? rawValue : preprocessor.numericMedians[index];
    const scale = preprocessor.numericScales[index];
    const mean = preprocessor.numericMeans[index];
    vector.push(scale === 0 ? 0 : (imputed - mean) / scale);
  });

  preprocessor.categoricalColumns.forEach((col, index) => {
    const rawCategory = String(
      payload[col as keyof ClientPayload] ?? preprocessor.categoricalFillValues[index],
    );
    const categories = preprocessor.categoricalCategories[index];
    for (const cat of categories) {
      vector.push(cat === rawCategory ? 1 : 0);
    }
  });

  return vector;
}

export function runExportedModelForward(
  features: number[],
  modelSpec: ExportedModelSpec,
): number {
  let activations = features;

  for (const layer of modelSpec.layers) {
    const outDim = layer.bias.length;
    const next = new Array<number>(outDim);

    for (let j = 0; j < outDim; j += 1) {
      let sum = layer.bias[j];
      for (let i = 0; i < activations.length; i += 1) {
        sum += activations[i] * layer.kernel[i][j];
      }
      next[j] = applyActivation(sum, layer.activation);
    }

    activations = next;
  }

  return activations[0] ?? 0;
}

function classifyPropensity(probability: number): "low" | "medium" | "high" {
  if (probability >= 0.65) {
    return "high";
  }
  if (probability >= 0.35) {
    return "medium";
  }
  return "low";
}

export function predictLocally(
  payload: ClientPayload,
  preprocessor: PreprocessorSpec,
  modelSpec: ExportedModelSpec,
): PredictionResult {
  const features = transformClientFeatures(payload, preprocessor);
  const rawProb = runExportedModelForward(features, modelSpec);
  const probability = Number(rawProb.toFixed(4));
  const subscribed = probability >= modelSpec.threshold;

  return {
    subscribed,
    predicted_label: subscribed ? "yes" : "no",
    probability,
    threshold_used: Number(modelSpec.threshold.toFixed(4)),
    propensity_segment: classifyPropensity(probability),
    model_name: modelSpec.name,
    source: "local-tf-export",
  };
}
