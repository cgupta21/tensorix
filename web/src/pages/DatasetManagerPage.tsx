import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, Upload } from "lucide-react";
import { apiRequest, type DatasetInfo } from "../api/client";
import { useAuth } from "../context/AuthContext";

export function DatasetManagerPage() {
  const { token, isAuthenticated } = useAuth();
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<string>("synthetic_regression");
  const [dsId, setDsId] = useState("my_linear");
  const [dsName, setDsName] = useState("Custom Linear");
  const [featuresText, setFeaturesText] = useState("[[1,2],[2,3],[3,4],[4,5]]");
  const [targetsText, setTargetsText] = useState("[3,5,7,9]");
  const [msg, setMsg] = useState("");

  const list = useQuery({
    queryKey: ["datasets", token],
    queryFn: () => apiRequest<{ datasets: DatasetInfo[] }>("/api/v1/datasets", token),
    enabled: isAuthenticated,
  });

  const detail = useQuery({
    queryKey: ["dataset", selectedId, token],
    queryFn: () => apiRequest<DatasetInfo>(`/api/v1/datasets/${selectedId}`, token),
    enabled: isAuthenticated && !!selectedId,
  });

  async function handleImport() {
    setMsg("");
    try {
      await apiRequest("/api/v1/datasets/import", token, {
        method: "POST",
        body: JSON.stringify({
          id: dsId,
          name: dsName,
          task_type: "regression",
          features: JSON.parse(featuresText),
          targets: JSON.parse(targetsText),
        }),
      });
      setMsg(`Imported dataset "${dsId}" successfully.`);
      setSelectedId(dsId);
      await qc.invalidateQueries({ queryKey: ["datasets"] });
    } catch (e) {
      setMsg(e instanceof Error ? e.message : "Import failed");
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Dataset Manager</h1>
        <p className="text-sm text-muted">
          Inspect built-in synthetic datasets or import bounded numeric JSON datasets.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="lab-card space-y-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <Database className="h-4 w-4 text-accent" /> Available Datasets
          </h2>
          {list.data?.datasets.map((d) => (
            <button
              key={d.id}
              onClick={() => setSelectedId(d.id)}
              className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-sm transition ${
                selectedId === d.id
                  ? "border-primary bg-primary/15"
                  : "border-border bg-canvas hover:border-primary/40"
              }`}
            >
              <div>
                <p className="font-medium text-ink">{d.name}</p>
                <p className="font-mono text-xs text-muted">{d.id}</p>
              </div>
              <span className="font-mono text-xs text-accent">
                {d.num_samples} rows
              </span>
            </button>
          ))}
          {!isAuthenticated && (
            <p className="text-sm text-muted">Authenticate in Settings to browse datasets.</p>
          )}
        </div>

        <div className="lab-card space-y-3">
          <h2 className="text-sm font-semibold">Preview: {selectedId}</h2>
          {detail.data ? (
            <div className="space-y-2 text-xs font-mono">
              <p className="text-muted">
                task={detail.data.task_type} shape=
                {JSON.stringify(detail.data.feature_shape)} x_dtype={detail.data.x_dtype}
              </p>
              <pre className="overflow-auto rounded-lg bg-canvas p-3 text-ink">
                {JSON.stringify(
                  { x: detail.data.preview_x, y: detail.data.preview_y },
                  null,
                  2,
                )}
              </pre>
            </div>
          ) : (
            <p className="text-sm text-muted">Select a dataset to inspect samples.</p>
          )}
        </div>
      </div>

      <div className="lab-card space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold">
          <Upload className="h-4 w-4 text-primary" /> Bounded Numeric Import
        </h2>
        <div className="grid gap-3 md:grid-cols-2">
          <input
            className="lab-input font-mono"
            value={dsId}
            onChange={(e) => setDsId(e.target.value)}
            placeholder="dataset_id"
          />
          <input
            className="lab-input"
            value={dsName}
            onChange={(e) => setDsName(e.target.value)}
            placeholder="Dataset Name"
          />
          <textarea
            className="lab-input font-mono"
            rows={2}
            value={featuresText}
            onChange={(e) => setFeaturesText(e.target.value)}
          />
          <textarea
            className="lab-input font-mono"
            rows={2}
            value={targetsText}
            onChange={(e) => setTargetsText(e.target.value)}
          />
        </div>
        <div className="flex items-center gap-3">
          <button
            className="lab-btn-primary"
            disabled={!isAuthenticated}
            onClick={handleImport}
          >
            Import Dataset
          </button>
          {msg && <span className="text-xs text-accent">{msg}</span>}
        </div>
      </div>
    </div>
  );
}
