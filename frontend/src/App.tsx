import { useEffect, useState } from "react";
import reportJson from "./data/reportData.json";
import { ConclusionsSection } from "./components/ConclusionsSection";
import { DataXRaySection } from "./components/DataXRaySection";
import { HeroHeader } from "./components/HeroHeader";
import { ModelArenaSection } from "./components/ModelArenaSection";
import { PredictorSimulator } from "./components/PredictorSimulator";
import {
  checkBackendHealth,
  getConfiguredApiUrl,
  type BackendConnectionStatus,
} from "./lib/apiClient";
import { useTheme } from "./lib/useTheme";
import type { ReportDataBundle } from "./types/report";

const report = reportJson as unknown as ReportDataBundle;

export function App() {
  const { themeMode, resolvedTheme, cycleTheme } = useTheme();
  const isDark = resolvedTheme === "dark";

  const [connection, setConnection] = useState<BackendConnectionStatus>({
    mode: "local-tf-export",
    apiUrl: getConfiguredApiUrl(),
    activeModel: null,
    message: "Verificando conexión con API Uvicorn...",
  });

  async function refreshConnection(overrideUrl?: string | null) {
    const status = await checkBackendHealth(overrideUrl);
    setConnection(status);
  }

  useEffect(() => {
    void refreshConnection();
  }, []);

  const liveUrl = connection.mode === "uvicorn-live" ? connection.apiUrl : null;

  return (
    <div className="min-h-screen pb-16">
      <HeroHeader
        report={report}
        connection={connection}
        onTestApiUrl={refreshConnection}
        themeMode={themeMode}
        onCycleTheme={cycleTheme}
      />

      <main>
        <DataXRaySection report={report} isDark={isDark} />
        <ModelArenaSection report={report} isDark={isDark} />
        <ConclusionsSection />
        <PredictorSimulator report={report} liveApiUrl={liveUrl} />
      </main>

      <footer className="mx-auto max-w-6xl border-t border-slate-200 px-4 pt-6 text-center text-xs text-slate-500 sm:px-6 dark:border-slate-800/80 dark:text-slate-500">
        ACA 1 · Autor: Jose Daniel Toquica Agudelo · Predicción de Depósitos a Plazo · TensorFlow + Scikit-Learn + FastAPI/Uvicorn
      </footer>
    </div>
  );
}

export default App;
