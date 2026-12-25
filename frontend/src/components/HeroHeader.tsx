import { useState } from "react";
import {
  Activity,
  BookOpen,
  Cpu,
  Database,
  Monitor,
  Moon,
  Printer,
  RefreshCw,
  Sun,
  TrendingUp,
} from "lucide-react";
import type { BackendConnectionStatus } from "../lib/apiClient";
import type { ThemeMode } from "../lib/useTheme";
import type { ReportDataBundle } from "../types/report";

interface HeroHeaderProps {
  report: ReportDataBundle;
  connection: BackendConnectionStatus;
  onTestApiUrl: (url: string | null) => Promise<void>;
  themeMode: ThemeMode;
  onCycleTheme: () => void;
}

const REPORT_SECTIONS = [
  { id: "sec-datos", label: "1. Datos y Fuga" },
  { id: "sec-modelos", label: "2. Modelos y Métricas" },
  { id: "sec-conclusiones", label: "3. Análisis Crítico" },
  { id: "sec-simulador", label: "4. Simulador en Vivo" },
];

const THEME_LABELS: Record<ThemeMode, string> = {
  system: "Sistema",
  light: "Claro",
  dark: "Oscuro",
};

export function HeroHeader({
  report,
  connection,
  onTestApiUrl,
  themeMode,
  onCycleTheme,
}: HeroHeaderProps) {
  const [showApiConfig, setShowApiConfig] = useState(false);
  const [urlDraft, setUrlDraft] = useState(connection.apiUrl ?? "");
  const [checking, setChecking] = useState(false);

  const activeMetrics = report.activeServingModel.test_metrics;
  const unweightedRecall = report.models.logistic_tf_unweighted.recall;
  const recallGainPct = Math.round(((activeMetrics.recall - unweightedRecall) / unweightedRecall) * 100);

  async function handleConnectSubmit(e: React.FormEvent) {
    e.preventDefault();
    setChecking(true);
    try {
      await onTestApiUrl(urlDraft.trim() ? urlDraft.trim() : null);
    } finally {
      setChecking(false);
    }
  }

  return (
    <header className="relative border-b border-slate-200 dark:border-slate-800/80">
      <nav className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-800/70 dark:bg-slate-950/90 print:hidden">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-600 ring-1 ring-emerald-500/30 dark:text-emerald-400">
              <BookOpen className="h-5 w-5" />
            </span>
            <div>
              <p className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                Reporte Técnico ACA 1
              </p>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Aprendizaje Supervisado · TensorFlow
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1">
            {REPORT_SECTIONS.map((sec) => (
              <a
                key={sec.id}
                href={`#${sec.id}`}
                className="rounded-lg px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-100 hover:text-slate-950 dark:text-slate-300 dark:hover:bg-slate-800/80 dark:hover:text-white"
              >
                {sec.label}
              </a>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onCycleTheme}
              title={`Tema actual: ${THEME_LABELS[themeMode]} (clic para cambiar)`}
              aria-label={`Cambiar tema (actual: ${THEME_LABELS[themeMode]})`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:border-slate-400 hover:text-slate-950 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-slate-500 dark:hover:text-white"
            >
              {themeMode === "system" ? (
                <Monitor className="h-3.5 w-3.5 text-sky-500 dark:text-sky-400" />
              ) : themeMode === "light" ? (
                <Sun className="h-3.5 w-3.5 text-amber-500" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-violet-400" />
              )}
              <span>{THEME_LABELS[themeMode]}</span>
            </button>

            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:border-slate-400 hover:text-slate-950 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-slate-500 dark:hover:text-white"
              title="Imprimir o guardar reporte como PDF"
            >
              <Printer className="h-3.5 w-3.5" />
              PDF
            </button>

            <button
              type="button"
              onClick={() => setShowApiConfig((prev) => !prev)}
              className={
                connection.mode === "uvicorn-live"
                  ? "flex items-center gap-2 rounded-full bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/25 dark:text-emerald-300"
                  : "flex items-center gap-2 rounded-full bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-700 ring-1 ring-sky-500/35 transition hover:bg-sky-500/25 dark:text-sky-300"
              }
            >
              <span
                className={
                  connection.mode === "uvicorn-live"
                    ? "h-2 w-2 animate-pulse rounded-full bg-emerald-500 dark:bg-emerald-400"
                    : "h-2 w-2 rounded-full bg-sky-500 dark:bg-sky-400"
                }
              />
              {connection.mode === "uvicorn-live" ? "Uvicorn en vivo" : "Motor TF local"}
            </button>
          </div>
        </div>

        {showApiConfig ? (
          <div className="border-t border-slate-200 bg-slate-50/95 px-4 py-3 sm:px-6 dark:border-slate-800/80 dark:bg-slate-900/95">
            <form
              onSubmit={handleConnectSubmit}
              className="mx-auto flex max-w-6xl flex-col gap-2 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="text-xs text-slate-600 dark:text-slate-300">
                <span className="font-semibold text-slate-900 dark:text-white">
                  Estado del motor:
                </span>{" "}
                {connection.message}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="url"
                  value={urlDraft}
                  onChange={(e) => setUrlDraft(e.target.value)}
                  placeholder="https://api.tudominio.com (opcional)"
                  className="w-64 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900 placeholder-slate-400 focus:border-emerald-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder-slate-500"
                />
                <button
                  type="submit"
                  disabled={checking}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
                >
                  <RefreshCw className={checking ? "h-3.5 w-3.5 animate-spin" : "h-3.5 w-3.5"} />
                  Probar conexión
                </button>
              </div>
            </form>
          </div>
        ) : null}
      </nav>

      {/* Portada ejecutiva del reporte */}
      <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-3xl">
            <div className="mb-3 inline-flex flex-wrap items-center gap-2 rounded-full border border-emerald-600/30 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-700 dark:border-emerald-500/30 dark:text-emerald-300">
              <span>CUN · Machine Learning (Modalidad Virtual)</span>
              <span className="text-slate-400 dark:text-slate-500">·</span>
              <span>Autor: Jose Daniel Toquica Agudelo</span>
              <span className="text-slate-400 dark:text-slate-500">·</span>
              <span>Docente: Luis Fernando Jacobo Pérez</span>
            </div>
            <h1 className="text-3xl font-extrabold tracking-tight text-slate-900 sm:text-4xl dark:text-white">
              Predicción de Suscripción a Depósitos a Plazo mediante Modelos Supervisados
            </h1>
            <p className="mt-3 text-sm leading-relaxed text-slate-600 sm:text-base dark:text-slate-300">
              Informe interactivo de resultados sobre{" "}
              <span className="font-semibold text-slate-900 dark:text-white">
                {report.datasetSummary.uniqueRows.toLocaleString("es-CO")} clientes únicos
              </span>{" "}
              del conjunto <em>Bank Marketing</em> (UCI). Documenta el preprocesamiento libre de
              fuga en{" "}
              <code className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-xs text-amber-700 dark:bg-slate-800 dark:text-amber-300">
                duration
              </code>
              , la comparativa entre Regresión Logística y MLP en{" "}
              <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                TensorFlow
              </span>{" "}
              y un simulador en tiempo real.
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap gap-2 print:hidden">
            <a
              href="#sec-modelos"
              className="rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:border-slate-400 hover:text-slate-950 dark:border-slate-700 dark:bg-slate-900/70 dark:text-slate-200 dark:hover:border-slate-500 dark:hover:text-white"
            >
              Ver Resultados
            </a>
            <a
              href="#sec-simulador"
              className="rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-bold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-400"
            >
              Probar Simulador
            </a>
          </div>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="glass-card rounded-2xl p-4">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Muestra Analizada</span>
              <Database className="h-4 w-4 text-sky-500 dark:text-sky-400" />
            </div>
            <p className="mt-2 text-2xl font-extrabold text-slate-900 dark:text-white">
              {report.datasetSummary.uniqueRows.toLocaleString("es-CO")}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {report.datasetSummary.duplicatesRemoved} duplicados removidos ·{" "}
              {report.datasetMeta.n_transformed_features} variables
            </p>
          </div>

          <div className="glass-card rounded-2xl p-4">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Tasa de Conversión</span>
              <Activity className="h-4 w-4 text-amber-500 dark:text-amber-400" />
            </div>
            <p className="mt-2 text-2xl font-extrabold text-amber-600 dark:text-amber-300">
              {(report.datasetMeta.positive_rate_train * 100).toFixed(2)}%
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Desbalanceo: 88.73% no · 11.27% sí
            </p>
          </div>

          <div className="glass-card rounded-2xl p-4">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Mejor Desempeño (Test)</span>
              <Cpu className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
            </div>
            <p className="mt-2 text-2xl font-extrabold text-emerald-600 dark:text-emerald-300">
              {activeMetrics.roc_auc.toFixed(4)}
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              ROC-AUC ({report.activeServingModel.name}) · F1 {activeMetrics.f1_score.toFixed(4)}
            </p>
          </div>

          <div className="glass-card rounded-2xl p-4">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Mejora en Recall</span>
              <TrendingUp className="h-4 w-4 text-violet-600 dark:text-violet-400" />
            </div>
            <p className="mt-2 text-2xl font-extrabold text-violet-600 dark:text-violet-300">
              +{recallGainPct}%
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              De {(unweightedRecall * 100).toFixed(1)}% a {(activeMetrics.recall * 100).toFixed(1)}%
              con class_weight
            </p>
          </div>
        </div>
      </div>
    </header>
  );
}
