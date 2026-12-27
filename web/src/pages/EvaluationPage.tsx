import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, type ModelRecord } from "../api/client";
import { EChart } from "../components/EChart";
import { useAuth } from "../context/AuthContext";

interface EvalResult {
  task_type: string;
  confusion_matrix?: number[][];
  report?: { accuracy: number; support: number };
  mse?: number;
  mae?: number;
  rmse?: number;
  r2?: number;
  predictions: unknown[];
}

export function EvaluationPage() {
  const { token, isAuthenticated } = useAuth();
  const [modelId, setModelId] = useState("");
  const [datasetId, setDatasetId] = useState("synthetic_regression");
  const [evalRes, setEvalRes] = useState<EvalResult | null>(null);
  const [error, setError] = useState("");

  const models = useQuery({
    queryKey: ["models", token],
    queryFn: () => apiRequest<{ models: ModelRecord[] }>("/api/v1/models", token),
    enabled: isAuthenticated,
  });

  async function runEval() {
    setError("");
    try {
      const res = await apiRequest<EvalResult>("/api/v1/lab/evaluate", token, {
        method: "POST",
        body: JSON.stringify({ model_id: modelId, dataset_id: datasetId }),
      });
      setEvalRes(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Evaluation failed");
    }
  }

  const cmData =
    evalRes?.confusion_matrix?.flatMap((row, r) =>
      row.map((val, c) => [c, r, val]),
    ) ?? [];

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Evaluation</h1>
        <p className="text-sm text-muted">
          Compute real predictions, regression metrics, and confusion matrices.
        </p>
      </div>

      <div className="lab-card flex flex-wrap items-end gap-3">
        <label className="text-xs text-muted">
          Saved Model
          <select
            className="lab-input mt-1 min-w-[200px]"
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
          >
            <option value="">Select model...</option>
            {models.data?.models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.id} ({m.param_count} params)
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-muted">
          Dataset
          <select
            className="lab-input mt-1"
            value={datasetId}
            onChange={(e) => setDatasetId(e.target.value)}
          >
            <option value="synthetic_regression">synthetic_regression</option>
            <option value="synthetic_multiclass">synthetic_multiclass</option>
            <option value="xor">xor</option>
          </select>
        </label>
        <button
          className="lab-btn-primary"
          disabled={!isAuthenticated || !modelId}
          onClick={runEval}
        >
          Evaluate Model
        </button>
        {error && <span className="text-xs text-red-400">{error}</span>}
      </div>

      {evalRes && evalRes.task_type === "regression" && (
        <div className="grid gap-4 sm:grid-cols-4">
          {[
            ["MSE", evalRes.mse?.toFixed(5)],
            ["MAE", evalRes.mae?.toFixed(5)],
            ["RMSE", evalRes.rmse?.toFixed(5)],
            ["R²", evalRes.r2?.toFixed(5)],
          ].map(([k, v]) => (
            <div key={k} className="lab-card">
              <p className="text-xs text-muted">{k}</p>
              <p className="mt-1 font-mono text-xl text-accent">{v}</p>
            </div>
          ))}
        </div>
      )}

      {evalRes?.confusion_matrix && (
        <div className="lab-card">
          <h2 className="mb-2 text-sm font-semibold">
            Confusion Matrix (acc={((evalRes.report?.accuracy ?? 0) * 100).toFixed(1)}%)
          </h2>
          <EChart
            option={{
              backgroundColor: "transparent",
              tooltip: {},
              xAxis: { type: "category", axisLabel: { color: "#9BA3BF" } },
              yAxis: { type: "category", axisLabel: { color: "#9BA3BF" } },
              visualMap: {
                min: 0,
                max: Math.max(1, ...cmData.map((d) => d[2])),
                inRange: { color: ["#151925", "#9181FF", "#42DFC5"] },
                textStyle: { color: "#9BA3BF" },
              },
              series: [
                {
                  type: "heatmap",
                  data: cmData,
                  label: { show: true, color: "#F2F1F8" },
                },
              ],
            }}
          />
        </div>
      )}
    </div>
  );
}
