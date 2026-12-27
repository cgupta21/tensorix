import { useState } from "react";
import { apiRequest } from "../api/client";
import { useAuth } from "../context/AuthContext";

const OPS = [
  "add",
  "sub",
  "mul",
  "div",
  "matmul",
  "exp",
  "log",
  "sqrt",
  "sin",
  "cos",
  "tanh",
  "sum",
  "mean",
  "max",
  "min",
  "transpose",
] as const;

export function TensorPlaygroundPage() {
  const { token, isAuthenticated } = useAuth();
  const [op, setOp] = useState<(typeof OPS)[number]>("matmul");
  const [aText, setAText] = useState("[[1, 2], [3, 4]]");
  const [bText, setBText] = useState("[[5, 6], [7, 8]]");
  const [dtype, setDtype] = useState<"float32" | "float64">("float32");
  const [out, setOut] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState("");

  const needsB = ["add", "sub", "mul", "div", "matmul"].includes(op);

  async function execute() {
    setError("");
    setOut(null);
    try {
      const res = await apiRequest<Record<string, unknown>>(
        "/api/v1/lab/tensor",
        token,
        {
          method: "POST",
          body: JSON.stringify({
            op,
            a: JSON.parse(aText),
            b: needsB ? JSON.parse(bText) : null,
            dtype,
          }),
        },
      );
      setOut(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Operation failed");
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Tensor Playground</h1>
        <p className="text-sm text-muted">
          Execute real TENSORIX tensor operations on CPU via the backend engine.
        </p>
      </div>
      <div className="lab-card space-y-3">
        <div className="flex flex-wrap gap-3">
          <select
            className="lab-input w-40 font-mono"
            value={op}
            onChange={(e) => setOp(e.target.value as (typeof OPS)[number])}
          >
            {OPS.map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
          <select
            className="lab-input w-32 font-mono"
            value={dtype}
            onChange={(e) => setDtype(e.target.value as "float32" | "float64")}
          >
            <option value="float32">float32</option>
            <option value="float64">float64</option>
          </select>
          <button
            className="lab-btn-primary"
            disabled={!isAuthenticated}
            onClick={execute}
          >
            Execute
          </button>
        </div>
        <div className="grid gap-3 md:grid-cols-2">
          <label className="text-xs text-muted">
            Tensor A (JSON)
            <textarea
              className="lab-input mt-1 font-mono"
              rows={3}
              value={aText}
              onChange={(e) => setAText(e.target.value)}
            />
          </label>
          {needsB && (
            <label className="text-xs text-muted">
              Tensor B (JSON)
              <textarea
                className="lab-input mt-1 font-mono"
                rows={3}
                value={bText}
                onChange={(e) => setBText(e.target.value)}
              />
            </label>
          )}
        </div>
      </div>

      {error && <p className="text-sm text-red-400">{error}</p>}
      {out && (
        <div className="lab-card font-mono text-xs">
          <pre className="overflow-auto text-accent">{JSON.stringify(out, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}
