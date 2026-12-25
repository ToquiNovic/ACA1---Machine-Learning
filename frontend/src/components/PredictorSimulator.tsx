import { useEffect, useState } from "react";
import { Cpu, Play, Server, Sparkles } from "lucide-react";
import { predictDualMode } from "../lib/apiClient";
import type {
  ClientPayload,
  ContactType,
  EducationType,
  JobType,
  MaritalType,
  MonthType,
  POutcomeType,
  PredictionResult,
  ReportDataBundle,
} from "../types/report";

interface PredictorSimulatorProps {
  report: ReportDataBundle;
  liveApiUrl: string | null;
}

const JOB_OPTIONS: JobType[] = [
  "admin.",
  "blue-collar",
  "entrepreneur",
  "housemaid",
  "management",
  "retired",
  "self-employed",
  "services",
  "student",
  "technician",
  "unemployed",
  "unknown",
];

const EDUCATION_OPTIONS: EducationType[] = [
  "university.degree",
  "high.school",
  "professional.course",
  "basic.9y",
  "basic.6y",
  "basic.4y",
  "illiterate",
  "unknown",
];

const MONTH_OPTIONS: MonthType[] = [
  "mar",
  "apr",
  "may",
  "jun",
  "jul",
  "aug",
  "sep",
  "oct",
  "nov",
  "dec",
];

export function PredictorSimulator({ report, liveApiUrl }: PredictorSimulatorProps) {
  const [payload, setPayload] = useState<ClientPayload>(report.referencePresets[1].payload);
  const [localModelKey, setLocalModelKey] = useState<"mlp_tf_balanced" | "logistic_tf_balanced">(
    "mlp_tf_balanced",
  );
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);

  const selectedLocalSpec = report.inferenceBundle.models[localModelKey];

  useEffect(() => {
    let cancelled = false;
    async function runPrediction() {
      setLoading(true);
      const res = await predictDualMode(
        payload,
        report.inferenceBundle.preprocessor,
        selectedLocalSpec,
        liveApiUrl,
      );
      if (!cancelled) {
        setResult(res);
        setLoading(false);
      }
    }
    void runPrediction();
    return () => {
      cancelled = true;
    };
  }, [payload, selectedLocalSpec, liveApiUrl, report.inferenceBundle.preprocessor]);

  const probPct = result ? Math.round(result.probability * 1000) / 10 : 0;
  const thresholdPct = result ? Math.round(result.threshold_used * 100) : 72;

  const arcLength = Math.PI * 80;
  const filledLength = arcLength * (result?.probability ?? 0);

  return (
    <section
      id="sec-simulador"
      className="mx-auto flex max-w-6xl scroll-mt-16 flex-col gap-6 border-t border-slate-200 px-4 py-10 sm:px-6 dark:border-slate-800/70 print:hidden"
    >
      <div className="flex flex-col gap-2">
        <span className="text-xs font-bold uppercase tracking-widest text-emerald-600 dark:text-emerald-400">
          Sección 4 · Demostración Interactiva
        </span>
        <h2 className="flex items-center gap-2 text-2xl font-bold text-slate-900 dark:text-white">
          <Sparkles className="h-6 w-6 text-emerald-500 dark:text-emerald-400" />
          Simulador de Predicción en Tiempo Real
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Prueba perfiles reales o ajusta el escenario macroeconómico para observar en vivo cómo
          cambia la propensión predicha por TensorFlow.
        </p>
      </div>

      {/* Presets de un clic */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {report.referencePresets.map((preset) => (
          <button
            key={preset.id}
            type="button"
            onClick={() => setPayload(preset.payload)}
            className="glass-card flex flex-col gap-1 rounded-2xl p-4 text-left transition hover:border-emerald-500/60 hover:bg-emerald-50/50 dark:hover:bg-slate-900/90"
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-slate-900 dark:text-white">
                {preset.label}
              </span>
              <Play className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
            </div>
            <p className="text-xs leading-relaxed text-slate-500 dark:text-slate-400">
              {preset.description}
            </p>
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controles */}
        <div className="glass-card rounded-2xl p-5 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Variables del Cliente y Contexto
            </h3>
            {!liveApiUrl ? (
              <div className="flex items-center gap-1.5 rounded-lg bg-slate-100 p-1 text-xs dark:bg-slate-900">
                <button
                  type="button"
                  onClick={() => setLocalModelKey("mlp_tf_balanced")}
                  className={
                    localModelKey === "mlp_tf_balanced"
                      ? "rounded-md bg-emerald-500 px-2.5 py-1 font-semibold text-slate-950"
                      : "rounded-md px-2.5 py-1 text-slate-600 hover:text-slate-950 dark:text-slate-300 dark:hover:text-white"
                  }
                >
                  MLP TensorFlow
                </button>
                <button
                  type="button"
                  onClick={() => setLocalModelKey("logistic_tf_balanced")}
                  className={
                    localModelKey === "logistic_tf_balanced"
                      ? "rounded-md bg-sky-500 px-2.5 py-1 font-semibold text-slate-950"
                      : "rounded-md px-2.5 py-1 text-slate-600 hover:text-slate-950 dark:text-slate-300 dark:hover:text-white"
                  }
                >
                  Reg. Logística TF
                </button>
              </div>
            ) : null}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Edad: {payload.age} años</span>
              <input
                type="range"
                min={18}
                max={90}
                value={payload.age}
                onChange={(e) => setPayload({ ...payload, age: Number(e.target.value) })}
                className="accent-emerald-500"
              />
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Tasa Euribor 3m: {payload.euribor3m.toFixed(2)}%</span>
              <input
                type="range"
                min={0.6}
                max={5.1}
                step={0.05}
                value={payload.euribor3m}
                onChange={(e) => setPayload({ ...payload, euribor3m: Number(e.target.value) })}
                className="accent-emerald-500"
              />
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Ocupación (job)</span>
              <select
                value={payload.job}
                onChange={(e) => setPayload({ ...payload, job: e.target.value as JobType })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              >
                {JOB_OPTIONS.map((j) => (
                  <option key={j} value={j}>
                    {j}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Educación</span>
              <select
                value={payload.education}
                onChange={(e) =>
                  setPayload({ ...payload, education: e.target.value as EducationType })
                }
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              >
                {EDUCATION_OPTIONS.map((ed) => (
                  <option key={ed} value={ed}>
                    {ed}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Estado civil</span>
              <select
                value={payload.marital}
                onChange={(e) => setPayload({ ...payload, marital: e.target.value as MaritalType })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              >
                <option value="single">single</option>
                <option value="married">married</option>
                <option value="divorced">divorced</option>
                <option value="unknown">unknown</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Canal de contacto</span>
              <select
                value={payload.contact}
                onChange={(e) => setPayload({ ...payload, contact: e.target.value as ContactType })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              >
                <option value="cellular">cellular</option>
                <option value="telephone">telephone</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Mes de contacto</span>
              <select
                value={payload.month}
                onChange={(e) => setPayload({ ...payload, month: e.target.value as MonthType })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              >
                {MONTH_OPTIONS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Resultado campaña previa (poutcome)</span>
              <select
                value={payload.poutcome}
                onChange={(e) => {
                  const poutcome = e.target.value as POutcomeType;
                  setPayload({
                    ...payload,
                    poutcome,
                    pdays: poutcome === "success" ? 5 : 999,
                    previous: poutcome === "nonexistent" ? 0 : 1,
                  });
                }}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              >
                <option value="nonexistent">nonexistent (sin contacto previo)</option>
                <option value="failure">failure</option>
                <option value="success">success</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Variación empleo (emp.var.rate): {payload["emp.var.rate"].toFixed(1)}</span>
              <input
                type="range"
                min={-3.4}
                max={1.4}
                step={0.1}
                value={payload["emp.var.rate"]}
                onChange={(e) =>
                  setPayload({ ...payload, "emp.var.rate": Number(e.target.value) })
                }
                className="accent-sky-500"
              />
            </label>

            <label className="flex flex-col gap-1 text-xs text-slate-600 dark:text-slate-300">
              <span>Contactos en esta campaña: {payload.campaign}</span>
              <input
                type="range"
                min={1}
                max={15}
                value={payload.campaign}
                onChange={(e) => setPayload({ ...payload, campaign: Number(e.target.value) })}
                className="accent-sky-500"
              />
            </label>
          </div>
        </div>

        {/* Gauge de resultado */}
        <div className="glass-card flex flex-col items-center justify-between rounded-2xl p-6 text-center lg:col-span-5">
          <div className="flex w-full items-center justify-between text-xs">
            <span className="font-semibold text-slate-500 dark:text-slate-400">
              Resultado en Tiempo Real
            </span>
            <span
              className={
                result?.source === "uvicorn-live"
                  ? "inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-2.5 py-1 font-semibold text-emerald-700 dark:text-emerald-300"
                  : "inline-flex items-center gap-1.5 rounded-full bg-sky-500/15 px-2.5 py-1 font-semibold text-sky-700 dark:text-sky-300"
              }
            >
              {result?.source === "uvicorn-live" ? (
                <>
                  <Server className="h-3.5 w-3.5" />
                  Uvicorn en vivo
                </>
              ) : (
                <>
                  <Cpu className="h-3.5 w-3.5" />
                  TF Exportado
                </>
              )}
            </span>
          </div>

          <div className="my-4 flex flex-col items-center">
            <svg viewBox="0 0 200 115" className="w-64 overflow-visible">
              <path
                d="M 20 100 A 80 80 0 0 1 180 100"
                fill="none"
                className="stroke-slate-200 dark:stroke-slate-800"
                strokeWidth="16"
                strokeLinecap="round"
              />
              <path
                d="M 20 100 A 80 80 0 0 1 180 100"
                fill="none"
                stroke={result?.subscribed ? "#10b981" : probPct >= 35 ? "#f59e0b" : "#38bdf8"}
                strokeWidth="16"
                strokeLinecap="round"
                strokeDasharray={`${filledLength} ${arcLength}`}
                className="transition-all duration-300"
              />
              <text
                x="100"
                y="84"
                textAnchor="middle"
                className="fill-slate-900 font-mono text-3xl font-extrabold dark:fill-white"
              >
                {loading ? "..." : `${probPct.toFixed(1)}%`}
              </text>
              <text
                x="100"
                y="104"
                textAnchor="middle"
                className="fill-slate-500 text-[10px] dark:fill-slate-400"
              >
                Probabilidad de suscripción
              </text>
            </svg>
          </div>

          <div className="flex w-full flex-col gap-3">
            <div
              className={
                result?.subscribed
                  ? "rounded-xl border border-emerald-500/40 bg-emerald-500/15 p-3.5"
                  : "rounded-xl border border-slate-200 bg-slate-50 p-3.5 dark:border-slate-700 dark:bg-slate-900/80"
              }
            >
              <p className="text-xs uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Veredicto del Modelo
              </p>
              <p
                className={
                  result?.subscribed
                    ? "mt-1 text-xl font-extrabold text-emerald-700 dark:text-emerald-300"
                    : "mt-1 text-xl font-extrabold text-slate-800 dark:text-slate-200"
                }
              >
                {result?.subscribed ? "SÍ SUSCRIBE (Priorizar llamada)" : "NO SUSCRIBE"}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-900/70">
                <p className="text-slate-500 dark:text-slate-400">Umbral Calibrado</p>
                <p className="mt-0.5 font-mono font-bold text-slate-900 dark:text-white">
                  {thresholdPct}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-900/70">
                <p className="text-slate-500 dark:text-slate-400">Propensión</p>
                <p className="mt-0.5 font-bold uppercase text-sky-600 dark:text-sky-300">
                  {result?.propensity_segment ?? "-"}
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
