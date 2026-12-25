import type {
  ClientPayload,
  ExportedModelSpec,
  PredictionResult,
  PreprocessorSpec,
} from "../types/report";
import { predictLocally } from "./localInference";

export interface BackendConnectionStatus {
  mode: "uvicorn-live" | "local-tf-export";
  apiUrl: string | null;
  activeModel: string | null;
  message: string;
}

const HEALTH_TIMEOUT_MS = 3000;
const PREDICT_TIMEOUT_MS = 4000;

export function getConfiguredApiUrl(): string | null {
  const raw = (import.meta.env.VITE_API_URL as string | undefined)?.trim();
  if (!raw) {
    return null;
  }
  return raw.replace(/\/+$/, "");
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

export async function checkBackendHealth(
  overrideUrl?: string | null,
): Promise<BackendConnectionStatus> {
  const apiUrl = (overrideUrl !== undefined ? overrideUrl : getConfiguredApiUrl())?.replace(
    /\/+$/,
    "",
  );

  if (!apiUrl) {
    return {
      mode: "local-tf-export",
      apiUrl: null,
      activeModel: null,
      message: "Modo autónomo en Amplify (pesos exactos de TensorFlow en el navegador).",
    };
  }

  try {
    const response = await fetchWithTimeout(`${apiUrl}/health`, { method: "GET" }, HEALTH_TIMEOUT_MS);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = (await response.json()) as { status?: string; active_model?: string };
    if (data.status !== "ok") {
      throw new Error("Estado de salud inesperado");
    }
    return {
      mode: "uvicorn-live",
      apiUrl,
      activeModel: data.active_model ?? "mlp_tf_balanced",
      message: `Conectado en vivo a FastAPI + Uvicorn (${apiUrl}).`,
    };
  } catch {
    return {
      mode: "local-tf-export",
      apiUrl,
      activeModel: null,
      message:
        "No hubo respuesta de Uvicorn (CORS/HTTPS o servidor apagado); usando motor TensorFlow exportado.",
    };
  }
}

export async function predictDualMode(
  payload: ClientPayload,
  preprocessor: PreprocessorSpec,
  localModelSpec: ExportedModelSpec,
  liveApiUrl: string | null,
): Promise<PredictionResult> {
  if (liveApiUrl) {
    try {
      const response = await fetchWithTimeout(
        `${liveApiUrl}/predict`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        PREDICT_TIMEOUT_MS,
      );
      if (response.ok) {
        const data = (await response.json()) as Omit<PredictionResult, "source">;
        return { ...data, source: "uvicorn-live" };
      }
    } catch {
      // Fall back cleanly to local exported TensorFlow weights
    }
  }

  return predictLocally(payload, preprocessor, localModelSpec);
}
