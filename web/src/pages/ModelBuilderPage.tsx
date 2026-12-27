import { useMemo, useState } from "react";
import { Background, Controls, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { CheckCircle2, Plus, Trash2 } from "lucide-react";
import { apiRequest, type LayerSpec } from "../api/client";
import { useAuth } from "../context/AuthContext";

const DEFAULT_LAYERS: LayerSpec[] = [
  { type: "Linear", params: { in_features: 3, out_features: 16 } },
  { type: "ReLU", params: {} },
  { type: "Linear", params: { in_features: 16, out_features: 1 } },
];

export function ModelBuilderPage() {
  const { token, isAuthenticated } = useAuth();
  const [layers, setLayers] = useState<LayerSpec[]>(DEFAULT_LAYERS);
  const [inputShape, setInputShape] = useState("4, 3");
  const [result, setResult] = useState<{
    valid: boolean;
    param_count: number;
    output_shape: number[] | null;
    summary: string;
  } | null>(null);
  const [error, setError] = useState<string>("");

  const { nodes, edges } = useMemo(() => {
    const ns: Node[] = layers.map((layer, idx) => ({
      id: `l-${idx}`,
      position: { x: 40 + idx * 210, y: 80 },
      data: {
        label: `${idx}: ${layer.type}\n${Object.entries(layer.params)
          .map(([k, v]) => `${k}=${v}`)
          .join(", ")}`,
      },
      style: {
        background: "#151925",
        color: "#F2F1F8",
        border: "1px solid #9181FF",
        borderRadius: 10,
        padding: 10,
        fontFamily: "JetBrains Mono, monospace",
        fontSize: 12,
        whiteSpace: "pre-line",
        width: 175,
      },
    }));
    const es: Edge[] = layers.slice(1).map((_, idx) => ({
      id: `e-${idx}`,
      source: `l-${idx}`,
      target: `l-${idx + 1}`,
      animated: true,
      style: { stroke: "#42DFC5" },
    }));
    return { nodes: ns, edges: es };
  }, [layers]);

  async function handleValidate() {
    setError("");
    setResult(null);
    const parsedShape = inputShape
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    try {
      const res = await apiRequest<{
        valid: boolean;
        param_count: number;
        output_shape: number[] | null;
        summary: string;
      }>("/api/v1/models/validate", token, {
        method: "POST",
        body: JSON.stringify({
          layers,
          input_shape: parsedShape.length ? parsedShape : null,
        }),
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Validation failed");
    }
  }

  function addLayer(type: string) {
    const defaults: Record<string, Record<string, unknown>> = {
      Linear: { in_features: 16, out_features: 8 },
      ReLU: {},
      Tanh: {},
      Sigmoid: {},
      GELU: {},
      Dropout: { p: 0.2 },
      LayerNorm: { normalized_shape: 8 },
    };
    setLayers((prev) => [...prev, { type, params: defaults[type] ?? {} }]);
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Model Builder</h1>
          <p className="text-sm text-muted">
            Interactive allowlisted Sequential graph with live backend shape inference.
          </p>
        </div>
        <button
          className="lab-btn-primary"
          disabled={!isAuthenticated}
          onClick={handleValidate}
        >
          <CheckCircle2 className="h-4 w-4" /> Validate Architecture
        </button>
      </div>

      <div className="lab-card h-[260px] p-0 overflow-hidden">
        <ReactFlow nodes={nodes} edges={edges} fitView>
          <Background color="#2A3045" gap={20} />
          <Controls />
        </ReactFlow>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="lab-card space-y-3">
          <div className="flex flex-wrap gap-2">
            {["Linear", "ReLU", "Tanh", "Sigmoid", "GELU", "Dropout", "LayerNorm"].map(
              (t) => (
                <button
                  key={t}
                  className="lab-btn-secondary px-2.5 py-1 text-xs"
                  onClick={() => addLayer(t)}
                >
                  <Plus className="h-3.5 w-3.5" /> {t}
                </button>
              ),
            )}
          </div>
          <label className="block text-xs text-muted">
            Input shape (comma-separated)
            <input
              className="lab-input mt-1 font-mono"
              value={inputShape}
              onChange={(e) => setInputShape(e.target.value)}
            />
          </label>
          <div className="divide-y divide-border text-sm">
            {layers.map((layer, idx) => (
              <div key={idx} className="flex items-center justify-between py-2">
                <span className="font-mono text-xs">
                  {idx}: {layer.type} {JSON.stringify(layer.params)}
                </span>
                <button
                  aria-label={`Remove layer ${idx}`}
                  className="text-muted hover:text-red-400"
                  onClick={() =>
                    setLayers((prev) => prev.filter((_, i) => i !== idx))
                  }
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="lab-card space-y-3">
          <h2 className="text-sm font-semibold">Validation Result</h2>
          {error && <p className="text-sm text-red-400">{error}</p>}
          {result ? (
            <div className="space-y-2 text-sm">
              <div className="flex justify-between">
                <span className="text-muted">Parameters</span>
                <span className="font-mono text-accent">
                  {result.param_count.toLocaleString()}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted">Output shape</span>
                <span className="font-mono">
                  {JSON.stringify(result.output_shape)}
                </span>
              </div>
              <pre className="overflow-auto rounded-lg bg-canvas p-3 font-mono text-xs text-muted">
                {result.summary}
              </pre>
            </div>
          ) : (
            <p className="text-sm text-muted">
              Click Validate Architecture to verify against the TENSORIX backend.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
