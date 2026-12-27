import { useState } from "react";
import { apiRequest } from "../api/client";
import { useAuth } from "../context/AuthContext";

interface CNNResponse {
  pattern: string;
  input: number[][];
  kernel_shape: number[];
  kernels: number[][][];
  feature_maps: { layer: string; shape: number[]; data: number[][][] }[];
}

function GridHeatmap({ grid, size = 14 }: { grid: number[][]; size?: number }) {
  const flat = grid.flat();
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  const span = max - min || 1;
  return (
    <div
      className="inline-grid gap-[1px] rounded bg-border p-[1px]"
      style={{ gridTemplateColumns: `repeat(${grid[0].length}, ${size}px)` }}
    >
      {grid.flatMap((row, r) =>
        row.map((val, c) => {
          const norm = (val - min) / span;
          const color = `rgba(66, 223, 197, ${(0.12 + norm * 0.88).toFixed(2)})`;
          return (
            <div
              key={`${r}-${c}`}
              title={val.toFixed(3)}
              style={{ width: size, height: size, backgroundColor: color }}
            />
          );
        }),
      )}
    </div>
  );
}

export function CNNVisualizerPage() {
  const { token, isAuthenticated } = useAuth();
  const [pattern, setPattern] = useState<
    "horizontal_stripes" | "vertical_stripes" | "checkerboard" | "cross"
  >("horizontal_stripes");
  const [data, setData] = useState<CNNResponse | null>(null);
  const [error, setError] = useState("");

  async function inspect() {
    setError("");
    try {
      const res = await apiRequest<CNNResponse>("/api/v1/lab/cnn", token, {
        method: "POST",
        body: JSON.stringify({ pattern, out_channels: 4, kernel_size: 3 }),
      });
      setData(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "CNN inspection failed");
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">CNN Visualizer</h1>
        <p className="text-sm text-muted">
          Inspect real Conv2d kernels, feature maps, and MaxPool2d outputs.
        </p>
      </div>
      <div className="lab-card flex flex-wrap items-center gap-3">
        <select
          className="lab-input w-56"
          value={pattern}
          onChange={(e) =>
            setPattern(
              e.target.value as
                | "horizontal_stripes"
                | "vertical_stripes"
                | "checkerboard"
                | "cross",
            )
          }
        >
          <option value="horizontal_stripes">Horizontal Stripes</option>
          <option value="vertical_stripes">Vertical Stripes</option>
          <option value="checkerboard">Checkerboard</option>
          <option value="cross">Cross</option>
        </select>
        <button
          className="lab-btn-primary"
          disabled={!isAuthenticated}
          onClick={inspect}
        >
          Inspect Feature Maps
        </button>
        {error && <span className="text-xs text-red-400">{error}</span>}
      </div>

      {data && (
        <div className="space-y-4">
          <div className="lab-card flex flex-wrap items-start gap-8">
            <div>
              <p className="mb-2 text-xs font-semibold text-muted">Input (8×8)</p>
              <GridHeatmap grid={data.input} size={18} />
            </div>
            <div>
              <p className="mb-2 text-xs font-semibold text-muted">
                Conv2d Kernels {JSON.stringify(data.kernel_shape)}
              </p>
              <div className="flex flex-wrap gap-3">
                {data.kernels.map((k, i) => (
                  <GridHeatmap key={i} grid={k} size={18} />
                ))}
              </div>
            </div>
          </div>
          {data.feature_maps.map((fm) => (
            <div key={fm.layer} className="lab-card">
              <p className="mb-2 font-mono text-xs text-accent">
                {fm.layer} — shape={JSON.stringify(fm.shape)}
              </p>
              <div className="flex flex-wrap gap-3">
                {fm.data.map((ch, i) => (
                  <GridHeatmap key={i} grid={ch} size={14} />
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
