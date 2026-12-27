import { useState } from "react";
import { apiRequest } from "../api/client";
import { EChart } from "../components/EChart";
import { useAuth } from "../context/AuthContext";

interface OptCompareRes {
  dataset: string;
  steps: number;
  results: {
    optimizer: string;
    losses: number[];
    final_loss: number;
    elapsed_ms: number;
  }[];
}

const COLORS = ["#9181FF", "#42DFC5", "#F59E0B", "#F472B6", "#60A5FA"];

export function OptimizerLabPage() {
  const { token, isAuthenticated } = useAuth();
  const [dataset, setDataset] = useState<"xor" | "synthetic_regression">("xor");
  const [steps, setSteps] = useState(60);
  const [res, setRes] = useState<OptCompareRes | null>(null);
  const [error, setError] = useState("");

  async function runCompare() {
    setError("");
    try {
      const r = await apiRequest<OptCompareRes>(
        "/api/v1/lab/optimizer-compare",
        token,
        {
          method: "POST",
          body: JSON.stringify({ dataset, steps, seed: 42 }),
        },
      );
      setRes(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Comparison failed");
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Optimizer Laboratory</h1>
        <p className="text-sm text-muted">
          Compare SGD, Adam, AdamW, RMSprop, and Adagrad from identical initialization.
        </p>
      </div>
      <div className="lab-card flex flex-wrap items-end gap-3">
        <label className="text-xs text-muted">
          Dataset
          <select
            className="lab-input mt-1"
            value={dataset}
            onChange={(e) =>
              setDataset(e.target.value as "xor" | "synthetic_regression")
            }
          >
            <option value="xor">xor</option>
            <option value="synthetic_regression">synthetic_regression</option>
          </select>
        </label>
        <label className="text-xs text-muted">
          Steps
          <input
            type="number"
            min={5}
            max={200}
            className="lab-input mt-1 w-24 font-mono"
            value={steps}
            onChange={(e) => setSteps(Number(e.target.value))}
          />
        </label>
        <button
          className="lab-btn-primary"
          disabled={!isAuthenticated}
          onClick={runCompare}
        >
          Run Real Comparison
        </button>
        {error && <span className="text-xs text-red-400">{error}</span>}
      </div>

      {res && (
        <div className="space-y-4">
          <div className="lab-card">
            <EChart
              option={{
                backgroundColor: "transparent",
                tooltip: { trigger: "axis" },
                legend: { textStyle: { color: "#9BA3BF" } },
                xAxis: {
                  type: "category",
                  data: Array.from({ length: res.steps }, (_, i) => i + 1),
                  axisLabel: { color: "#9BA3BF" },
                },
                yAxis: {
                  type: "value",
                  axisLabel: { color: "#9BA3BF" },
                  splitLine: { lineStyle: { color: "#2A3045" } },
                },
                series: res.results.map((r, i) => ({
                  name: r.optimizer,
                  type: "line",
                  showSymbol: false,
                  data: r.losses,
                  itemStyle: { color: COLORS[i % COLORS.length] },
                })),
              }}
            />
          </div>
          <div className="lab-card overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-border text-xs text-muted">
                <tr>
                  <th className="py-2">Optimizer</th>
                  <th className="py-2">Final Loss</th>
                  <th className="py-2">Time (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border font-mono text-xs">
                {res.results.map((r) => (
                  <tr key={r.optimizer}>
                    <td className="py-2 text-ink">{r.optimizer}</td>
                    <td className="py-2 text-accent">{r.final_loss.toFixed(6)}</td>
                    <td className="py-2 text-muted">{r.elapsed_ms.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
