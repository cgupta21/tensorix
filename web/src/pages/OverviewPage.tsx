import { useQuery } from "@tanstack/react-query";
import { Activity, Cpu, Database, FlaskConical, Layers } from "lucide-react";
import {
  apiRequest,
  type DatasetInfo,
  type ExperimentRecord,
  type HealthResponse,
  type ModelRecord,
} from "../api/client";
import { useAuth } from "../context/AuthContext";

export function OverviewPage({ onNavigate }: { onNavigate: (id: string) => void }) {
  const { token, isAuthenticated } = useAuth();

  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => apiRequest<HealthResponse>("/api/v1/health", ""),
    refetchInterval: 10000,
  });

  const experiments = useQuery({
    queryKey: ["experiments", token],
    queryFn: () =>
      apiRequest<{ experiments: ExperimentRecord[] }>("/api/v1/experiments", token),
    enabled: isAuthenticated,
  });

  const datasets = useQuery({
    queryKey: ["datasets", token],
    queryFn: () => apiRequest<{ datasets: DatasetInfo[] }>("/api/v1/datasets", token),
    enabled: isAuthenticated,
  });

  const models = useQuery({
    queryKey: ["models", token],
    queryFn: () => apiRequest<{ models: ModelRecord[] }>("/api/v1/models", token),
    enabled: isAuthenticated,
  });

  return (
    <div className="space-y-6">
      <div className="lab-card flex flex-col justify-between gap-4 border-primary/30 bg-gradient-to-r from-surface via-surface to-elevated md:flex-row md:items-center">
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-accent">
            Neural Intelligence Laboratory
          </p>
          <h1 className="mt-1 text-2xl font-semibold text-ink">
            TENSORIX Engine Control
          </h1>
          <p className="mt-1 text-sm text-muted">
            CPU-only NumPy deep learning engine with live SSE telemetry and
            pickle-free model persistence.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span className="neural-pulse inline-flex h-3 w-3 rounded-full bg-accent shadow-[0_0_12px_#42DFC5]" />
          <span className="font-mono text-sm text-ink">
            {health.data ? `v${health.data.version}` : health.isError ? "offline" : "connecting..."}
          </span>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="lab-card">
          <div className="flex items-center justify-between text-muted">
            <span className="text-xs uppercase tracking-wider">Device</span>
            <Cpu className="h-4 w-4 text-accent" />
          </div>
          <p className="mt-2 font-mono text-2xl font-semibold text-ink">
            {health.data?.device.toUpperCase() ?? "—"}
          </p>
          <p className="mt-1 text-xs text-muted">
            NumPy {health.data?.numpy_version ?? "—"}
          </p>
        </div>

        <div className="lab-card">
          <div className="flex items-center justify-between text-muted">
            <span className="text-xs uppercase tracking-wider">Datasets</span>
            <Database className="h-4 w-4 text-primary" />
          </div>
          <p className="mt-2 font-mono text-2xl font-semibold text-ink">
            {isAuthenticated ? (datasets.data?.datasets.length ?? "—") : "Auth"}
          </p>
          <p className="mt-1 text-xs text-muted">Built-in & imported</p>
        </div>

        <div className="lab-card">
          <div className="flex items-center justify-between text-muted">
            <span className="text-xs uppercase tracking-wider">Experiments</span>
            <FlaskConical className="h-4 w-4 text-accent" />
          </div>
          <p className="mt-2 font-mono text-2xl font-semibold text-ink">
            {isAuthenticated ? (experiments.data?.experiments.length ?? "—") : "Auth"}
          </p>
          <p className="mt-1 text-xs text-muted">SQLite persisted</p>
        </div>

        <div className="lab-card">
          <div className="flex items-center justify-between text-muted">
            <span className="text-xs uppercase tracking-wider">Models</span>
            <Layers className="h-4 w-4 text-primary" />
          </div>
          <p className="mt-2 font-mono text-2xl font-semibold text-ink">
            {isAuthenticated ? (models.data?.models.length ?? "—") : "Auth"}
          </p>
          <p className="mt-1 text-xs text-muted">allow_pickle=False</p>
        </div>
      </div>

      {!isAuthenticated && (
        <div className="lab-card border-primary/40 bg-primary/10 text-sm">
          Enter your local bearer token in{" "}
          <button
            className="font-medium text-accent underline"
            onClick={() => onNavigate("settings")}
          >
            Settings
          </button>{" "}
          to unlock authenticated API workspaces. Tokens remain strictly in memory.
        </div>
      )}

      <div className="lab-card">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-ink">
            <Activity className="h-4 w-4 text-accent" /> Recent Experiments
          </h2>
          <button
            className="text-xs text-primary hover:underline"
            onClick={() => onNavigate("experiments")}
          >
            View all
          </button>
        </div>
        {experiments.data?.experiments.length ? (
          <div className="divide-y divide-border">
            {experiments.data.experiments.slice(0, 5).map((exp) => (
              <div
                key={exp.id}
                className="flex items-center justify-between py-2.5 text-sm"
              >
                <div>
                  <span className="font-medium text-ink">{exp.name}</span>
                  <span className="ml-2 font-mono text-xs text-muted">
                    {exp.dataset_id}
                  </span>
                </div>
                <span className="rounded-full bg-elevated px-2.5 py-0.5 font-mono text-xs text-accent">
                  {exp.status}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-sm text-muted">
            {isAuthenticated
              ? "No experiments yet. Start one in the Training Laboratory."
              : "Authenticate to view persisted experiments."}
          </p>
        )}
      </div>
    </div>
  );
}
