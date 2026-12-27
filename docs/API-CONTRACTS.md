# TENSORIX API Contracts (`/api/v1/`)

**Base URL (loopback default):** `http://127.0.0.1:8000`  
**OpenAPI Spec:** `GET /api/v1/openapi.json`  
**Interactive Docs:** `GET /api/v1/docs`  
**Authentication:** `Authorization: Bearer <token>` (required for all endpoints except `/api/v1/health`).

## Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Public | Engine version, device (`cpu`), NumPy version, allowed layers, concurrency limit |
| `GET` | `/api/v1/datasets` | Bearer | List built-in synthetic and imported numeric datasets |
| `GET` | `/api/v1/datasets/{dataset_id}` | Bearer | Inspect dataset metadata, dtypes, and 5-row preview |
| `POST` | `/api/v1/datasets/import` | Bearer | Import bounded finite numeric dataset (no path input) |
| `POST` | `/api/v1/models/validate` | Bearer | Validate allowlisted architecture, count parameters, compute output shape |
| `POST` | `/api/v1/experiments` | Bearer | Create persisted experiment record |
| `GET` | `/api/v1/experiments` | Bearer | List experiments |
| `GET` | `/api/v1/experiments/{experiment_id}` | Bearer | Experiment details and associated jobs |
| `POST` | `/api/v1/experiments/compare` | Bearer | Compare multiple experiments and latest metrics |
| `POST` | `/api/v1/training/start` | Bearer | Enqueue isolated subprocess training job (`202 Accepted`) |
| `GET` | `/api/v1/jobs/{job_id}` | Bearer | Current job status, epoch progress, error, model ID |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | Bearer | Request cooperative cancellation (with bounded forced termination) |
| `GET` | `/api/v1/jobs/{job_id}/history` | Bearer | Persisted per-epoch metrics history from SQLite |
| `GET` | `/api/v1/jobs/{job_id}/events` | Bearer | Authenticated SSE telemetry stream (`Last-Event-ID` / `?after_id=`) |
| `GET` | `/api/v1/models` | Bearer | List registered trained models |
| `GET` | `/api/v1/models/{model_id}` | Bearer | Model metadata & evaluation metrics |
| `POST` | `/api/v1/models/{model_id}/predict` | Bearer | Run CPU inference under `eval()` + `no_grad()` |
| `GET` | `/api/v1/models/{model_id}/artifacts/{filename}` | Bearer | Download allowlisted `model.json` or `weights.npz` |

## Error Envelope
All errors return structured JSON:
```json
{
  "error": "ErrorType",
  "detail": "Human-readable explanation"
}
```
