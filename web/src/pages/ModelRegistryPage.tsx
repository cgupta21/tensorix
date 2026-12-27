import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download, Play } from "lucide-react";
import {
  apiRequest,
  downloadAuthenticatedArtifact,
  type ModelRecord,
} from "../api/client";
import { useAuth } from "../context/AuthContext";

export function ModelRegistryPage() {
  const { token, isAuthenticated } = useAuth();
  const [inferInput, setInferInput] = useState("[[1.0, 0.0, 0.0]]");
  const [prediction, setPrediction] = useState<string>("");
  const [error, setError] = useState("");

  const q = useQuery({
    queryKey: ["models", token],
    queryFn: () => apiRequest<{ models: ModelRecord[] }>("/api/v1/models", token),
    enabled: isAuthenticated,
  });

  async function runInference(modelId: string) {
    setError("");
    try {
      const res = await apiRequest<{ predictions: unknown }>(
        `/api/v1/models/${modelId}/predict`,
        token,
        {
          method: "POST",
          body: JSON.stringify({ inputs: JSON.parse(inferInput) }),
        },
      );
      setPrediction(`${modelId}: ${JSON.stringify(res.predictions)}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Inference failed");
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Model Registry</h1>
        <p className="text-sm text-muted">
          Saved pickle-free models, live inference, and authenticated artifact downloads.
        </p>
      </div>
      <div className="lab-card space-y-2">
        <label className="text-xs text-muted">
          Inference Input (JSON batch)
          <input
            className="lab-input mt-1 font-mono"
            value={inferInput}
            onChange={(e) => setInferInput(e.target.value)}
          />
        </label>
        {prediction && (
          <p className="font-mono text-xs text-accent">{prediction}</p>
        )}
        {error && <p className="text-xs text-red-400">{error}</p>}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {q.data?.models.map((m) => (
          <div key={m.id} className="lab-card space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-mono text-sm font-semibold text-ink">{m.id}</span>
              <span className="font-mono text-xs text-accent">
                {m.param_count} params
              </span>
            </div>
            <pre className="rounded bg-canvas p-2 font-mono text-xs text-muted">
              {JSON.stringify(m.eval_metrics, null, 2)}
            </pre>
            <div className="flex flex-wrap gap-2">
              <button
                className="lab-btn-primary px-3 py-1.5 text-xs"
                onClick={() => runInference(m.id)}
              >
                <Play className="h-3.5 w-3.5" /> Predict
              </button>
              <button
                className="lab-btn-secondary px-3 py-1.5 text-xs"
                onClick={() => downloadAuthenticatedArtifact(m.id, "model.json", token)}
              >
                <Download className="h-3.5 w-3.5" /> model.json
              </button>
              <button
                className="lab-btn-secondary px-3 py-1.5 text-xs"
                onClick={() => downloadAuthenticatedArtifact(m.id, "weights.npz", token)}
              >
                <Download className="h-3.5 w-3.5" /> weights.npz
              </button>
            </div>
          </div>
        ))}
        {isAuthenticated && !q.data?.models.length && (
          <p className="text-sm text-muted">
            No saved models yet. Complete a training run in Training Laboratory.
          </p>
        )}
      </div>
    </div>
  );
}
