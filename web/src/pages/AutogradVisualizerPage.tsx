import { useState } from "react";
import { Background, Controls, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { apiRequest } from "../api/client";
import { useAuth } from "../context/AuthContext";

interface AutogradResponse {
  preset: string;
  nodes: { id: string; label: string; value: number; grad: number }[];
  edges: { source: string; target: string }[];
}

export function AutogradVisualizerPage() {
  const { token, isAuthenticated } = useAuth();
  const [preset, setPreset] = useState<"quadratic" | "neuron" | "softplus">(
    "quadratic",
  );
  const [x, setX] = useState(2.0);
  const [w, setW] = useState(1.5);
  const [b, setB] = useState(-0.5);
  const [data, setData] = useState<AutogradResponse | null>(null);
  const [error, setError] = useState("");

  async function runGraph() {
    setError("");
    try {
      const res = await apiRequest<AutogradResponse>("/api/v1/lab/autograd", token, {
        method: "POST",
        body: JSON.stringify({ preset, x, w, b }),
      });
      setData(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to compute graph");
    }
  }

  const nodes: Node[] =
    data?.nodes.map((n, idx) => ({
      id: n.id,
      position: { x: 40 + (idx % 4) * 210, y: 40 + Math.floor(idx / 4) * 140 },
      data: {
        label: `${n.label}\nval = ${n.value.toFixed(4)}\ngrad = ${n.grad.toFixed(4)}`,
      },
      style: {
        background: "#151925",
        color: "#F2F1F8",
        border: "1px solid #42DFC5",
        borderRadius: 10,
        padding: 10,
        fontFamily: "JetBrains Mono, monospace",
        fontSize: 12,
        whiteSpace: "pre-line",
        width: 180,
      },
    })) ?? [];

  const edges: Edge[] =
    data?.edges.map((e, i) => ({
      id: `e-${i}`,
      source: e.source,
      target: e.target,
      animated: true,
      style: { stroke: "#9181FF" },
    })) ?? [];

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Autograd Visualizer</h1>
        <p className="text-sm text-muted">
          Inspect real TENSORIX forward values and reverse-mode gradients.
        </p>
      </div>
      <div className="lab-card flex flex-wrap items-end gap-3">
        <label className="text-xs text-muted">
          Graph Preset
          <select
            className="lab-input mt-1"
            value={preset}
            onChange={(e) =>
              setPreset(e.target.value as "quadratic" | "neuron" | "softplus")
            }
          >
            <option value="quadratic">x² + w·x + b</option>
            <option value="neuron">tanh(w·x + b)</option>
            <option value="softplus">log(exp(x) + 1)</option>
          </select>
        </label>
        <label className="text-xs text-muted">
          x
          <input
            type="number"
            step="0.1"
            className="lab-input mt-1 w-24 font-mono"
            value={x}
            onChange={(e) => setX(Number(e.target.value))}
          />
        </label>
        <label className="text-xs text-muted">
          w
          <input
            type="number"
            step="0.1"
            className="lab-input mt-1 w-24 font-mono"
            value={w}
            onChange={(e) => setW(Number(e.target.value))}
          />
        </label>
        <label className="text-xs text-muted">
          b
          <input
            type="number"
            step="0.1"
            className="lab-input mt-1 w-24 font-mono"
            value={b}
            onChange={(e) => setB(Number(e.target.value))}
          />
        </label>
        <button
          className="lab-btn-primary"
          disabled={!isAuthenticated}
          onClick={runGraph}
        >
          Compute Forward & Backward
        </button>
        {error && <span className="text-xs text-red-400">{error}</span>}
      </div>

      <div className="lab-card h-[360px] p-0 overflow-hidden">
        {nodes.length ? (
          <ReactFlow nodes={nodes} edges={edges} fitView>
            <Background color="#2A3045" gap={20} />
            <Controls />
          </ReactFlow>
        ) : (
          <div className="flex h-full items-center justify-center text-sm text-muted">
            Run a preset expression to inspect its computational graph.
          </div>
        )}
      </div>
    </div>
  );
}
