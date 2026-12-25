export type JobType =
  | "admin."
  | "blue-collar"
  | "entrepreneur"
  | "housemaid"
  | "management"
  | "retired"
  | "self-employed"
  | "services"
  | "student"
  | "technician"
  | "unemployed"
  | "unknown";

export type MaritalType = "divorced" | "married" | "single" | "unknown";

export type EducationType =
  | "basic.4y"
  | "basic.6y"
  | "basic.9y"
  | "high.school"
  | "illiterate"
  | "professional.course"
  | "university.degree"
  | "unknown";

export type BinaryUnknownType = "no" | "yes" | "unknown";
export type ContactType = "cellular" | "telephone";
export type MonthType =
  | "jan"
  | "feb"
  | "mar"
  | "apr"
  | "may"
  | "jun"
  | "jul"
  | "aug"
  | "sep"
  | "oct"
  | "nov"
  | "dec";
export type DayOfWeekType = "mon" | "tue" | "wed" | "thu" | "fri";
export type POutcomeType = "failure" | "nonexistent" | "success";

export interface ClientPayload {
  age: number;
  job: JobType;
  marital: MaritalType;
  education: EducationType;
  default: BinaryUnknownType;
  housing: BinaryUnknownType;
  loan: BinaryUnknownType;
  contact: ContactType;
  month: MonthType;
  day_of_week: DayOfWeekType;
  campaign: number;
  pdays: number;
  previous: number;
  poutcome: POutcomeType;
  "emp.var.rate": number;
  "cons.price.idx": number;
  "cons.conf.idx": number;
  euribor3m: number;
  "nr.employed": number;
}

export interface ConfusionMatrixCounts {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelMetrics {
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  pr_auc: number;
  mae: number;
  rmse: number;
  confusion_matrix: ConfusionMatrixCounts;
  val_f1_score?: number;
  epochs_trained?: number;
}

export interface DenseLayerSpec {
  name: string;
  activation: "relu" | "sigmoid" | "linear" | string;
  kernel: number[][];
  bias: number[];
}

export interface ExportedModelSpec {
  name: "mlp_tf_balanced" | "logistic_tf_balanced";
  displayName: string;
  threshold: number;
  layers: DenseLayerSpec[];
}

export interface PreprocessorSpec {
  numericColumns: string[];
  numericMedians: number[];
  numericMeans: number[];
  numericScales: number[];
  categoricalColumns: string[];
  categoricalFillValues: string[];
  categoricalCategories: string[][];
  pdaysSentinel: number;
}

export interface ReferencePreset {
  id: string;
  label: string;
  description: string;
  payload: ClientPayload;
  expectedLogisticProbability: number;
  expectedMlpProbability: number;
}

export interface ReportDataBundle {
  generatedAtUtc: string;
  datasetMeta: {
    path: string;
    duplicates_removed: number;
    train_samples: number;
    val_samples: number;
    test_samples: number;
    positive_rate_train: number;
    n_transformed_features: number;
    include_duration: boolean;
  };
  datasetSummary: {
    originalRows: number;
    duplicatesRemoved: number;
    uniqueRows: number;
    classDistribution: Array<{
      label: string;
      key: "no" | "yes";
      count: number;
      percentage: number;
    }>;
    pdaysSentinelPercentage: number;
    unknownByColumn: Array<{
      column: string;
      count: number;
      percentage: number;
    }>;
    conversionByMonth: Array<{
      month: string;
      contacts: number;
      conversionRate: number;
    }>;
    conversionByEuribor: Array<{
      bucket: string;
      contacts: number;
      conversionRate: number;
    }>;
    durationByClass: Array<{
      label: string;
      medianSeconds: number;
      meanSeconds: number;
      p75Seconds: number;
    }>;
  };
  activeServingModel: {
    name: string;
    model_file: string;
    threshold: number;
    test_metrics: ModelMetrics;
  };
  models: Record<string, ModelMetrics>;
  durationLeakageBenchmark: ModelMetrics | null;
  histories: Record<string, Record<string, number[]>>;
  topCoefficients: {
    positive: Array<{ feature: string; weight: number }>;
    negative: Array<{ feature: string; weight: number }>;
  };
  referencePresets: ReferencePreset[];
  inferenceBundle: {
    preprocessor: PreprocessorSpec;
    models: {
      mlp_tf_balanced: ExportedModelSpec;
      logistic_tf_balanced: ExportedModelSpec;
    };
  };
}

export interface PredictionResult {
  subscribed: boolean;
  predicted_label: "yes" | "no";
  probability: number;
  threshold_used: number;
  propensity_segment: "low" | "medium" | "high";
  model_name: string;
  source: "uvicorn-live" | "local-tf-export";
}
