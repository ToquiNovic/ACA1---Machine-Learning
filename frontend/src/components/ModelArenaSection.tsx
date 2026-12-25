import { useState } from "react";
import { Award, GitCompare, Layers } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ReportDataBundle } from "../types/report";
import { ChartTooltip } from "./ChartTooltip";

interface ModelArenaSectionProps {
  report: ReportDataBundle;
  isDark: boolean;
}

const MODEL_META: Record<
  string,
  { title: string; subtitle: string; badge: string; takeaway: string }
> = {
  logistic_tf_unweighted: {
    title: "Regresión Logística TF (Sin Pesos)",
    subtitle: "Umbral 0.50 · 23 épocas",
    badge: "Trampa de Accuracy",
    takeaway:
      "Logra 90.08% de Accuracy diciendo casi siempre 'No', pero deja escapar el 78.88% de los compradores reales (549 falsos negativos).",
  },
  logistic_tf_balanced: {
    title: "Regresión Logística TF (Balanceada)",
    subtitle: "class_weight + Umbral 0.66 · 32 épocas",
    badge: "Interpretable",
    takeaway:
      "Multiplica x2.6 el Recall (de 21.1% a 54.7%) y empata prácticamente con Scikit-Learn (ROC-AUC 0.7992), manteniendo pesos lineales explicables.",
  },
  mlp_tf_balanced: {
    title: "Red Neuronal MLP (TensorFlow)",
    subtitle: "Dense(32)->Dropout->Dense(16) · Umbral 0.72",
    badge: "Modelo Ganador",
    takeaway:
      "Captura interacciones no lineales entre perfil y macroeconomía, alcanzando el mejor F1-Score (0.5096), ROC-AUC (0.8049) y PR-AUC (0.4718).",
  },
  logistic_sklearn_balanced: {
    title: "Regresión Logística (Scikit-Learn)",
    subtitle: "Control metodológico · Umbral 0.68",
    badge: "Referencia",
    takeaway:
      "Sirve como validación cruzada: confirma que la Regresión Logística implementada en TensorFlow converge al mismo óptimo matemático.",
  },
};

export function ModelArenaSection({ report, isDark }: ModelArenaSectionProps) {
  const modelKeys = Object.keys(report.models);
  const [selectedKey, setSelectedKey] = useState<string>(report.activeServingModel.name);

  const gridStroke = isDark ? "#1e293b" : "#e2e8f0";
  const axisStroke = isDark ? "#94a3b8" : "#64748b";
  const categoryStroke = isDark ? "#cbd5e1" : "#334155";
  const barCursor = { fill: isDark ? "rgba(148, 163, 184, 0.12)" : "rgba(15, 23, 42, 0.06)" };

  const selectedMetrics = report.models[selectedKey];
  const selectedMeta = MODEL_META[selectedKey] ?? {
    title: selectedKey,
    subtitle: "",
    badge: "Modelo",
    takeaway: "",
  };

  const comparisonData = modelKeys.map((key) => ({
    name:
      key === "logistic_tf_unweighted"
        ? "Log TF Base"
        : key === "logistic_tf_balanced"
          ? "Log TF Bal."
          : key === "mlp_tf_balanced"
            ? "MLP TF Bal."
            : "Log Sklearn",
    Accuracy: report.models[key].accuracy,
    Recall: report.models[key].recall,
    F1: report.models[key].f1_score,
    ROCAUC: report.models[key].roc_auc,
  }));

  const logisticHist = report.histories.logistic_tf_balanced?.val_roc_auc ?? [];
  const mlpHist = report.histories.mlp_tf_balanced?.val_roc_auc ?? [];
  const maxEpochs = Math.max(logisticHist.length, mlpHist.length);
  const curveData = Array.from({ length: maxEpochs }, (_, idx) => ({
    epoch: idx + 1,
    logRocAuc: logisticHist[idx] ?? null,
    mlpRocAuc: mlpHist[idx] ?? null,
  }));

  const coeffData = [
    ...report.topCoefficients.negative.slice(0, 6),
    ...report.topCoefficients.positive.slice(0, 6).reverse(),
  ];

  const cm = selectedMetrics.confusion_matrix;

  return (
    <section
      id="sec-modelos"
      className="mx-auto flex max-w-6xl scroll-mt-16 flex-col gap-6 border-t border-slate-200 px-4 py-10 sm:px-6 dark:border-slate-800/70"
    >
      <div className="flex flex-col gap-2">
        <span className="text-xs font-bold uppercase tracking-widest text-emerald-600 dark:text-emerald-400">
          Sección 2 · Implementación y Evaluación de Desempeño (45%)
        </span>
        <h2 className="flex items-center gap-2 text-2xl font-bold text-slate-900 dark:text-white">
          <GitCompare className="h-6 w-6 text-emerald-500 dark:text-emerald-400" />
          Comparativa de Modelos en TensorFlow y Métricas en Prueba
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Haz clic en cualquiera de los 4 modelos evaluados sobre los{" "}
          <strong>{report.datasetMeta.test_samples.toLocaleString("es-CO")}</strong> clientes del
          conjunto de prueba (696 positivos reales) para inspeccionar su matriz de confusión.
        </p>
      </div>

      {/* Selector de modelos */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {modelKeys.map((key) => {
          const metrics = report.models[key];
          const meta = MODEL_META[key];
          const isSelected = key === selectedKey;
          return (
            <button
              key={key}
              type="button"
              onClick={() => setSelectedKey(key)}
              className={
                isSelected
                  ? "glass-card flex flex-col justify-between rounded-2xl border-emerald-500/70 bg-emerald-500/10 p-4 text-left ring-1 ring-emerald-500/40 transition"
                  : "glass-card flex flex-col justify-between rounded-2xl p-4 text-left transition hover:border-slate-400 dark:hover:border-slate-600"
              }
            >
              <div>
                <span className="inline-block rounded-full bg-slate-200 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:bg-slate-800 dark:text-emerald-300">
                  {meta?.badge ?? key}
                </span>
                <h3 className="mt-2 text-sm font-bold text-slate-900 dark:text-white">
                  {meta?.title ?? key}
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">{meta?.subtitle}</p>
              </div>
              <div className="mt-4 flex items-baseline justify-between border-t border-slate-200 pt-2 dark:border-slate-800">
                <span className="text-xs text-slate-500 dark:text-slate-400">F1-Score</span>
                <span className="font-mono text-lg font-extrabold text-slate-900 dark:text-white">
                  {metrics.f1_score.toFixed(4)}
                </span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Detalle del modelo seleccionado + Matriz de confusión */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="glass-card flex flex-col justify-between rounded-2xl p-5">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-600 dark:text-emerald-300">
              <Award className="h-4 w-4" />
              Matriz de Confusión (Test)
            </div>
            <h3 className="mt-1 text-base font-bold text-slate-900 dark:text-white">
              {selectedMeta.title}
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              {selectedMeta.takeaway}
            </p>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2.5">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-900/90">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Verdaderos Negativos (TN)
              </p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-800 dark:text-slate-200">
                {cm.tn}
              </p>
            </div>
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3">
              <p className="text-[11px] text-amber-700 dark:text-amber-300">
                Falsos Positivos (FP)
              </p>
              <p className="mt-1 font-mono text-xl font-bold text-amber-700 dark:text-amber-200">
                {cm.fp}
              </p>
            </div>
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3">
              <p className="text-[11px] text-rose-700 dark:text-rose-300">
                Falsos Negativos (FN)
              </p>
              <p className="mt-1 font-mono text-xl font-bold text-rose-700 dark:text-rose-200">
                {cm.fn}
              </p>
            </div>
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/15 p-3">
              <p className="text-[11px] text-emerald-700 dark:text-emerald-300">
                Verdaderos Positivos (TP)
              </p>
              <p className="mt-1 font-mono text-xl font-bold text-emerald-700 dark:text-emerald-200">
                {cm.tp}
              </p>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 text-center text-xs dark:border-slate-800">
            <div>
              <p className="text-slate-500 dark:text-slate-400">Precision</p>
              <p className="font-mono font-bold text-slate-900 dark:text-white">
                {selectedMetrics.precision.toFixed(4)}
              </p>
            </div>
            <div>
              <p className="text-slate-500 dark:text-slate-400">MAE</p>
              <p className="font-mono font-bold text-slate-900 dark:text-white">
                {selectedMetrics.mae.toFixed(4)}
              </p>
            </div>
            <div>
              <p className="text-slate-500 dark:text-slate-400">RMSE</p>
              <p className="font-mono font-bold text-slate-900 dark:text-white">
                {selectedMetrics.rmse.toFixed(4)}
              </p>
            </div>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5 lg:col-span-2">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Comparativa de Métricas: Por qué Accuracy sola engaña
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Observa cómo el balanceo con <code className="font-mono">class_weight</code> sacrifica
            ~2.5% de Accuracy pero duplica con creces el Recall y el F1-Score.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis dataKey="name" stroke={categoryStroke} fontSize={12} />
                <YAxis domain={[0, 1]} stroke={axisStroke} fontSize={12} />
                <Tooltip cursor={barCursor} content={<ChartTooltip />} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="Accuracy" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Recall" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="F1" name="F1-Score" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="ROCAUC" name="ROC-AUC" fill="#a855f7" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Curvas por época + Coeficientes */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="flex items-center gap-2 text-base font-bold text-slate-900 dark:text-white">
            <Layers className="h-4 w-4 text-violet-500 dark:text-violet-400" />
            Evolución de ROC-AUC en Validación (EarlyStopping)
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            El MLP alcanza el óptimo más rápido (18 épocas) que la Regresión Logística (32 épocas).
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveData} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis dataKey="epoch" stroke={axisStroke} fontSize={12} />
                <YAxis domain={[0.74, 0.81]} stroke={axisStroke} fontSize={12} />
                <Tooltip content={<ChartTooltip />} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line
                  type="monotone"
                  dataKey="logRocAuc"
                  name="Reg. Logística TF"
                  stroke="#38bdf8"
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="mlpRocAuc"
                  name="MLP TensorFlow"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Variables más influyentes (Pesos Regresión Logística TF)
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Verde impulsa la suscripción; rojo reduce la probabilidad (log-odds estandarizados).
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={coeffData}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 25, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis type="number" stroke={axisStroke} fontSize={11} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  stroke={categoryStroke}
                  fontSize={11}
                  width={125}
                />
                <Tooltip cursor={barCursor} content={<ChartTooltip />} />
                <Bar dataKey="weight" name="Peso (log-odds)" radius={[4, 4, 4, 4]}>
                  {coeffData.map((item) => (
                    <Cell
                      key={item.feature}
                      fill={item.weight >= 0 ? "#10b981" : "#f43f5e"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Tabla formal de resultados del reporte */}
      <div className="glass-card overflow-hidden rounded-2xl">
        <div className="border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Tabla 1. Resumen Comparativo de Desempeño en Prueba (n ={" "}
            {report.datasetMeta.test_samples.toLocaleString("es-CO")})
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Incluye métricas de clasificación y error probabilístico (MAE, RMSE) solicitadas en la
            rúbrica, junto al benchmark con fuga de información.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-[11px] uppercase tracking-wider text-slate-600 dark:bg-slate-900/90 dark:text-slate-400">
              <tr>
                <th className="px-4 py-3">Modelo</th>
                <th className="px-3 py-3 text-right">Umbral</th>
                <th className="px-3 py-3 text-right">Accuracy</th>
                <th className="px-3 py-3 text-right">Precision</th>
                <th className="px-3 py-3 text-right">Recall</th>
                <th className="px-3 py-3 text-right">F1-Score</th>
                <th className="px-3 py-3 text-right">ROC-AUC</th>
                <th className="px-3 py-3 text-right">PR-AUC</th>
                <th className="px-3 py-3 text-right">MAE</th>
                <th className="px-3 py-3 text-right">RMSE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 font-mono dark:divide-slate-800/80">
              {modelKeys.map((key) => {
                const m = report.models[key];
                const isWinner = key === report.activeServingModel.name;
                return (
                  <tr
                    key={key}
                    className={
                      isWinner
                        ? "bg-emerald-500/10 text-emerald-900 dark:text-emerald-100"
                        : "text-slate-700 dark:text-slate-200"
                    }
                  >
                    <td className="px-4 py-3 font-sans font-semibold">
                      {MODEL_META[key]?.title ?? key}
                      {isWinner ? (
                        <span className="ml-2 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-bold text-emerald-700 dark:text-emerald-300">
                          Activo
                        </span>
                      ) : null}
                    </td>
                    <td className="px-3 py-3 text-right">{m.threshold.toFixed(2)}</td>
                    <td className="px-3 py-3 text-right">{m.accuracy.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.precision.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.recall.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right font-bold">{m.f1_score.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.roc_auc.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.pr_auc.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.mae.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.rmse.toFixed(4)}</td>
                  </tr>
                );
              })}
              {report.durationLeakageBenchmark ? (
                <tr className="bg-amber-500/10 text-amber-800 dark:bg-amber-500/5 dark:text-amber-200">
                  <td className="px-4 py-3 font-sans font-semibold">
                    Benchmark con <code>duration</code> (fuga de datos)
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.threshold.toFixed(2)}
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.accuracy.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.precision.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.recall.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right font-bold">
                    {report.durationLeakageBenchmark.f1_score.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right font-bold">
                    {report.durationLeakageBenchmark.roc_auc.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.pr_auc.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.mae.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right">
                    {report.durationLeakageBenchmark.rmse.toFixed(4)}
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
