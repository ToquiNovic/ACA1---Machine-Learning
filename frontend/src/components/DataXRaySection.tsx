import { useState } from "react";
import { AlertTriangle, CheckCircle2, Eye, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ReportDataBundle } from "../types/report";
import { ChartTooltip } from "./ChartTooltip";

interface DataXRaySectionProps {
  report: ReportDataBundle;
  isDark: boolean;
}

export function DataXRaySection({ report, isDark }: DataXRaySectionProps) {
  const [simulateLeakage, setSimulateLeakage] = useState(false);
  const { datasetSummary, models, durationLeakageBenchmark } = report;

  const gridStroke = isDark ? "#1e293b" : "#e2e8f0";
  const axisStroke = isDark ? "#94a3b8" : "#64748b";
  const categoryStroke = isDark ? "#cbd5e1" : "#334155";
  const barCursor = { fill: isDark ? "rgba(148, 163, 184, 0.12)" : "rgba(15, 23, 42, 0.06)" };

  const realisticModel = models.logistic_tf_unweighted;
  const activeLeakMetrics =
    simulateLeakage && durationLeakageBenchmark ? durationLeakageBenchmark : realisticModel;

  const leakageChartData = [
    {
      metric: "ROC-AUC",
      real: realisticModel.roc_auc,
      leak: durationLeakageBenchmark?.roc_auc ?? realisticModel.roc_auc,
    },
    {
      metric: "PR-AUC",
      real: realisticModel.pr_auc,
      leak: durationLeakageBenchmark?.pr_auc ?? realisticModel.pr_auc,
    },
    {
      metric: "F1-Score",
      real: realisticModel.f1_score,
      leak: durationLeakageBenchmark?.f1_score ?? realisticModel.f1_score,
    },
    {
      metric: "Recall",
      real: realisticModel.recall,
      leak: durationLeakageBenchmark?.recall ?? realisticModel.recall,
    },
  ];

  return (
    <section
      id="sec-datos"
      className="mx-auto flex max-w-6xl scroll-mt-16 flex-col gap-6 px-4 py-10 sm:px-6"
    >
      <div className="flex flex-col gap-2">
        <span className="text-xs font-bold uppercase tracking-widest text-sky-600 dark:text-sky-400">
          Sección 1 · Comprensión y Preparación de Datos (25%)
        </span>
        <h2 className="flex items-center gap-2 text-2xl font-bold text-slate-900 dark:text-white">
          <Eye className="h-6 w-6 text-sky-500 dark:text-sky-400" />
          Exploración del Dataset y Prevención de Fuga de Datos
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Antes de entrenar en TensorFlow, auditamos la calidad de{" "}
          <code className="rounded bg-slate-200 px-1.5 py-0.5 font-mono text-xs text-sky-700 dark:bg-slate-800 dark:text-sky-300">
            bank-additional-full.csv
          </code>{" "}
          (41,188 registros originales, 12 duplicados eliminados) y aplicamos transformaciones sin
          contaminar validación ni prueba.
        </p>
      </div>

      {/* Detector interactivo de Data Leakage */}
      <div className="glass-card rounded-2xl border border-amber-500/35 p-5">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="max-w-2xl">
            <div className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-600 dark:text-amber-300">
              <ShieldAlert className="h-4 w-4" />
              Experimento Interactivo · Detector de Data Leakage
            </div>
            <h3 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">
              ¿Qué ocurre si incluimos la columna{" "}
              <code className="font-mono text-amber-600 dark:text-amber-300">duration</code>?
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              La duración de la llamada solo se conoce <strong>después de colgar</strong>. Quien no
              suscribe cuelga rápido (mediana{" "}
              <span className="font-semibold text-slate-900 dark:text-white">
                {datasetSummary.durationByClass[0]?.medianSeconds}s
              </span>
              ), mientras que quien sí suscribe conversa mucho más (mediana{" "}
              <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                {datasetSummary.durationByClass[1]?.medianSeconds}s
              </span>
              ). Activa el interruptor para comprobar cómo infla artificialmente las métricas.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setSimulateLeakage((prev) => !prev)}
            className={
              simulateLeakage
                ? "inline-flex items-center gap-2 rounded-xl bg-amber-500 px-4 py-2.5 text-xs font-bold text-slate-950 shadow-lg shadow-amber-500/20 transition"
                : "inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-slate-100 px-4 py-2.5 text-xs font-semibold text-slate-800 transition hover:border-amber-500 dark:border-slate-600 dark:bg-slate-800/80 dark:text-slate-200 dark:hover:border-amber-400"
            }
          >
            {simulateLeakage ? (
              <>
                <AlertTriangle className="h-4 w-4" />
                Fuga activada (CON duration)
              </>
            ) : (
              <>
                <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
                Modo realista (SIN duration)
              </>
            )}
          </button>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={leakageChartData} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                  <XAxis dataKey="metric" stroke={axisStroke} fontSize={12} />
                  <YAxis domain={[0, 1]} stroke={axisStroke} fontSize={12} />
                  <Tooltip cursor={barCursor} content={<ChartTooltip />} />
                  <Bar
                    dataKey={simulateLeakage ? "leak" : "real"}
                    name={simulateLeakage ? "Con duration (irreal)" : "Sin duration (realista)"}
                    radius={[8, 8, 0, 0]}
                  >
                    {leakageChartData.map((entry) => (
                      <Cell key={entry.metric} fill={simulateLeakage ? "#f59e0b" : "#10b981"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="flex flex-col justify-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-900/70">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Lectura en vivo
            </p>
            <div className="flex items-baseline justify-between">
              <span className="text-sm text-slate-600 dark:text-slate-300">ROC-AUC</span>
              <span
                className={
                  simulateLeakage
                    ? "font-mono text-2xl font-extrabold text-amber-600 dark:text-amber-300"
                    : "font-mono text-2xl font-extrabold text-emerald-600 dark:text-emerald-300"
                }
              >
                {activeLeakMetrics.roc_auc.toFixed(4)}
              </span>
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-sm text-slate-600 dark:text-slate-300">PR-AUC</span>
              <span className="font-mono text-lg font-bold text-slate-900 dark:text-white">
                {activeLeakMetrics.pr_auc.toFixed(4)}
              </span>
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-sm text-slate-600 dark:text-slate-300">F1-Score</span>
              <span className="font-mono text-lg font-bold text-slate-900 dark:text-white">
                {activeLeakMetrics.f1_score.toFixed(4)}
              </span>
            </div>
            <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
              {simulateLeakage
                ? "El ROC-AUC salta artificialmente a 0.9341 porque el modelo hace trampa mirando cuánto duró la llamada ya terminada."
                : "Sin duration obtenemos una línea base honesta (~0.80 ROC-AUC) utilizable ANTES de marcar al cliente."}
            </p>
          </div>
        </div>
      </div>

      {/* Gráficas EDA */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Valores <code className="font-mono text-sky-600 dark:text-sky-300">"unknown"</code> y
            centinela <code className="font-mono text-sky-600 dark:text-sky-300">pdays = 999</code>
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            El <strong>{datasetSummary.pdaysSentinelPercentage}%</strong> de los clientes nunca había
            sido contactado (<code className="font-mono">pdays = 999</code>). Creamos la bandera{" "}
            <code className="font-mono text-emerald-600 dark:text-emerald-300">
              was_previously_contacted
            </code>{" "}
            e imputamos con mediana en train. Conservamos{" "}
            <code className="font-mono">"unknown"</code> como señal informativa.
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={datasetSummary.unknownByColumn}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis type="number" stroke={axisStroke} fontSize={12} unit="%" />
                <YAxis
                  type="category"
                  dataKey="column"
                  stroke={categoryStroke}
                  fontSize={12}
                  width={85}
                />
                <Tooltip cursor={barCursor} content={<ChartTooltip valueSuffix="%" />} />
                <Bar
                  dataKey="percentage"
                  name="Porcentaje unknown"
                  fill="#38bdf8"
                  radius={[0, 8, 8, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Estacionalidad y Macroeconomía (Conversión por Mes)
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Los meses de menor volumen como <strong>marzo, septiembre, octubre y diciembre</strong>{" "}
            disparan la conversión por encima del 40%, alineados con ciclos de Euribor bajo.
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={datasetSummary.conversionByMonth}
                margin={{ top: 5, right: 16, left: -12, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis dataKey="month" stroke={categoryStroke} fontSize={12} />
                <YAxis stroke={axisStroke} fontSize={12} unit="%" />
                <Tooltip cursor={barCursor} content={<ChartTooltip valueSuffix="%" />} />
                <Bar dataKey="conversionRate" name="Tasa de conversión" radius={[6, 6, 0, 0]}>
                  {datasetSummary.conversionByMonth.map((row) => (
                    <Cell
                      key={row.month}
                      fill={row.conversionRate >= 25 ? "#10b981" : "#6366f1"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Conversión por Euribor */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-base font-bold text-slate-900 dark:text-white">
              Efecto de las tasas Euribor a 3 meses (<code className="font-mono">euribor3m</code>)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Las 5 variables macroeconómicas explican por qué{" "}
              <code className="font-mono">bank-additional-full.csv</code> logra predecir incluso sin{" "}
              <code className="font-mono">duration</code>.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            {datasetSummary.conversionByEuribor.map((item) => (
              <div
                key={item.bucket}
                className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 dark:border-slate-800 dark:bg-slate-900/80"
              >
                <p className="text-xs text-slate-500 dark:text-slate-400">{item.bucket}</p>
                <p className="mt-0.5 text-lg font-extrabold text-emerald-600 dark:text-emerald-300">
                  {item.conversionRate}%
                </p>
                <p className="text-[11px] text-slate-500">
                  {item.contacts.toLocaleString("es-CO")} contactos
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
