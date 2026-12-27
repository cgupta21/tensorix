/** Typed API client for the TENSORIX Phase 09/10 loopback FastAPI backend.
 * Bearer tokens live strictly in memory — never localStorage, URLs, or logs.
 */

export interface LayerSpec {
  type: string;
  params: Record<string, unknown>;
}

export interface ModelSpec {
  layers: LayerSpec[];
  input_shape?: number[] | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  device: string;
  numpy_version: string;
  allowed_layers: string[];
  max_concurrent_jobs: number;
}

export interface DatasetInfo {
  id: string;
  name: string;
  task_type: string;
  num_samples: number;
  feature_shape: number[];
  num_classes: number | null;
  builtin: boolean;
  x_dtype?: string;
  y_dtype?: string;
  preview_x?: number[][];
  preview_y?: unknown[];
}

export interface TrainingConfig {
  epochs: number;
  batch_size: number;
  learning_rate: number;
  optimizer: "sgd" | "adam" | "adamw" | "rmsprop" | "adagrad";
  loss: "mse" | "l1" | "bce_with_logits" | "cross_entropy";
  weight_decay: number;
  val_split: number;
  seed: number;
  max_grad_norm: number | null;
  scheduler: "none" | "step" | "cosine";
}

export interface ExperimentRecord {
  id: string;
  name: string;
  dataset_id: string;
  architecture: ModelSpec;
  hyperparams: TrainingConfig;
  status: string;
  created_at: string;
  updated_at: string;
  jobs?: JobRecord[];
}

export interface JobRecord {
  id: string;
  experiment_id: string;
  status: string;
  pid: number | null;
  current_epoch: number;
  total_epochs: number;
  error_message: string | null;
  latest_metrics: Record<string, number> | null;
  model_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ModelRecord {
  id: string;
  experiment_id: string;
  job_id: string;
  artifact_name: string;
  param_count: number;
  eval_metrics: Record<string, number>;
  created_at: string;
}

export interface SSEEvent {
  id?: number;
  event_type: string;
  epoch?: number;
  metrics?: Record<string, number>;
  learning_rates?: number[];
  elapsed_seconds?: number;
  detail?: string;
  param_count?: number;
  eval_metrics?: Record<string, number>;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function apiRequest<T>(
  path: string,
  token: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers ?? {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { ...options, headers });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const json = (await resp.json()) as { detail?: string; error?: string };
      detail = json.detail ?? json.error ?? detail;
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(resp.status, detail);
  }
  return (await resp.json()) as T;
}

/** Authenticated streaming fetch for SSE telemetry with Last-Event-ID replay. */
export async function streamJobEvents(
  jobId: string,
  token: string,
  onEvent: (event: SSEEvent) => void,
  signal: AbortSignal,
  afterId = 0,
): Promise<void> {
  const headers: Record<string, string> = {
    Authorization: `Bearer ${token}`,
  };
  if (afterId > 0) {
    headers["Last-Event-ID"] = String(afterId);
  }
  const resp = await fetch(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/events?after_id=${afterId}`,
    { headers, signal },
  );
  if (!resp.ok || !resp.body) {
    throw new ApiError(resp.status, `SSE stream failed (${resp.status})`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const chunk of parts) {
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) {
          try {
            const evt = JSON.parse(line.slice(6)) as SSEEvent;
            onEvent(evt);
          } catch {
            // ignore malformed frame
          }
        }
      }
    }
  }
}

export async function downloadAuthenticatedArtifact(
  modelId: string,
  filename: "model.json" | "weights.npz",
  token: string,
): Promise<void> {
  const resp = await fetch(
    `/api/v1/models/${encodeURIComponent(modelId)}/artifacts/${filename}`,
    { headers: { Authorization: `Bearer ${token}` } },
  );
  if (!resp.ok) {
    throw new ApiError(resp.status, `Artifact download failed (${resp.status})`);
  }
  const blob = await resp.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${modelId}_${filename}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
