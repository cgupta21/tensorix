import { useEffect, useRef, useState } from "react";
import { Play, Square } from "lucide-react";
import {
  apiRequest,
  streamJobEvents,
  type ExperimentRecord,
  type JobRecord,
} from "../api/client";
import { EChart } from "../components/EChart";
import { useAuth } from "../context/AuthContext";

export function TrainingLabPage() {
  const { token, isAuthenticated } = useAuth();
  const [name, setName] = useState("lab_regression");
  const [datasetId, setDatasetId] = useState("synthetic_regression");
  const [epochs, setEpochs] = useState(12);
  const [lr, setLr] = useState(0.08);
  const [optimizer, setOptimizer] = useState<"adam" | "sgd" | "adamw">("adam");
  const [jobId, setJobId] = useState<string>("");
  const [status, setStatus] = useState<string>("idle");
  const [trainLosses, setTrainLosses] = useState<number[]>([]);
  const [valLosses, setValLosses] = useState<number[]>([]);
  const [error, setError] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  async function handleStart() {
    setError("");
    setTrainLosses([]);
    setValLosses([]);
    abortRef.current?.abort();
    const arch =
      datasetId === "synthetic_regression"
        ? { layers: [{ type: "Linear", params: { in_features: 3, out_features: 1 } }] }
        : datasetId === "xor"
          ? {
              layers: [
                { type: "Linear", params: { in_features: 2, out_features: 8 } },
                { type: "Tanh", params: {} },
                { type: "Linear", params: { in_features: 8, out_features: 1 } },
              ],
            }
          : {
              layers: [
                { type: "Linear", params: { in_features: 2, out_features: 16 } },
                { type: "ReLU", params: {} },
                { type: "Linear", params: { in_features: 16, out_features: 3 } },
              ],
            };
    const loss =
      datasetId === "synthetic_multiclass"
        ? "cross_entropy"
        : datasetId === "xor"
          ? "bce_with_logits"
          : "mse";

    try {
      const exp = await apiRequest<ExperimentRecord>("/api/v1/experiments", token, {
        method: "POST",
        body: JSON.stringify({
          name,
          dataset_id: datasetId,
          architecture: arch,
          hyperparams: {
            epochs,
            batch_size: 16,
            learning_rate: lr,
            optimizer,
            loss,
            val_split: datasetId === "xor" ? 0 : 0.2,
            seed: 42,
          },
        }),
      });
      const job = await apiRequest<JobRecord>("/api/v1/training/start", token, {
        method: "POST",
        body: JSON.stringify({ experiment_id: exp.id }),
      });
      setJobId(job.id);
      setStatus("running");

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      await streamJobEvents(
        job.id,
        token,
        (evt) => {
          if (evt.event_type === "epoch_end" && evt.metrics) {
            setTrainLosses((p) => [...p, evt.metrics!.train_loss ?? 0]);
            if (evt.metrics.val_loss !== undefined) {
              setValLosses((p) => [...p, evt.metrics!.val_loss]);
            }
          } else if (
            evt.event_type === "completed" ||
            evt.event_type === "cancelled" ||
            evt.event_type === "failed"
          ) {
            setStatus(evt.event_type);
          }
        },
        ctrl.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        setError(e instanceof Error ? e.message : "Training failed");
        setStatus("failed");
      }
    }
  }

  async function handleCancel() {
    if (!jobId) return;
    await apiRequest(`/api/v1/jobs/${jobId}/cancel`, token, { method: "POST" });
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Training Laboratory</h1>
        <p className="text-sm text-muted">
          Isolated subprocess training with authenticated SSE live telemetry.
        </p>
      </div>

      <div className="lab-card grid gap-3 md:grid-cols-5">
        <label className="text-xs text-muted">
          Experiment
          <input
            className="lab-input mt-1"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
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
        <label className="text-xs text-muted">
          Optimizer
          <select
            className="lab-input mt-1"
            value={optimizer}
            onChange={(e) =>
              setOptimizer(e.target.value as "adam" | "sgd" | "adamw")
            }
          >
            <option value="adam">Adam</option>
            <option value="adamw">AdamW</option>
            <option value="sgd">SGD (momentum)</option>
          </select>
        </label>
        <label className="text-xs text-muted">
          Epochs
          <input
            type="number"
            className="lab-input mt-1 font-mono"
            value={epochs}
            min={1}
            max={200}
            onChange={(e) => setEpochs(Number(e.target.value))}
          />
        </label>
        <label className="text-xs text-muted">
          Learning rate
          <input
            type="number"
            step="0.01"
            className="lab-input mt-1 font-mono"
            value={lr}
            onChange={(e) => setLr(Number(e.target.value))}
          />
        </label>
      </div>

      <div className="flex items-center gap-3">
        <button
          className="lab-btn-primary"
          disabled={!isAuthenticated || status === "running"}
          onClick={handleStart}
        >
          <Play className="h-4 w-4" /> Start Training
        </button>
        <button
          className="lab-btn-secondary"
          disabled={status !== "running"}
          onClick={handleCancel}
        >
          <Square className="h-4 w-4" /> Cancel
        </button>
        <span className="font-mono text-xs text-accent">
          status={status} {jobId ? `job=${jobId}` : ""}
        </span>
        {error && <span className="text-xs text-red-400">{error}</span>}
      </div>

      <div className="lab-card">
        <h2 className="mb-2 text-sm font-semibold">Live Loss Curve</h2>
        <EChart
          option={{
            backgroundColor: "transparent",
            tooltip: { trigger: "axis" },
            legend: { textStyle: { color: "#9BA3BF" } },
            xAxis: {
              type: "category",
              data: trainLosses.map((_, i) => `E${i + 1}`),
              axisLabel: { color: "#9BA3BF" },
            },
            yAxis: {
              type: "value",
              axisLabel: { color: "#9BA3BF" },
              splitLine: { lineStyle: { color: "#2A3045" } },
            },
            series: [
              {
                name: "Train Loss",
                type: "line",
                smooth: true,
                data: trainLosses,
                itemStyle: { color: "#9181FF" },
              },
              {
                name: "Val Loss",
                type: "line",
                smooth: true,
                data: valLosses,
                itemStyle: { color: "#42DFC5" },
              },
            ],
          }}
        />
      </div>
    </div>
  );
}
