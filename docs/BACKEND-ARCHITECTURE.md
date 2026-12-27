# TENSORIX Backend Architecture

> **Package:** `server/` (Phase 09, optional `[server]` extra)  
> **Core runtime dependency:** NumPy remains the sole dependency of `tensorix`.

## Components
- **`server/config.py`:** `ServerConfig` defaulting to loopback `127.0.0.1:8000`, generated or env-supplied bearer token, storage roots (`artifacts/`), and resource limits.
- **`server/security.py`:** constant-time bearer token verification (`hmac.compare_digest`), Host/Origin validation middleware, strict regex ID validation, safe directory resolution.
- **`server/database.py`:** stdlib `sqlite3` persistence (`experiments`, `jobs`, `metrics`, `models`) with foreign keys, transactional commits/rollbacks, and startup restart recovery marking stale `queued`/`running` jobs as `failed`.
- **`server/datasets.py`:** built-in synthetic datasets (`xor`, `synthetic_regression`, `synthetic_multiclass`, `synthetic_stripes`) and bounded numeric dataset import stored as `meta.json` + `data.npz` (`allow_pickle=False`).
- **`server/model_builder.py`:** explicit built-in layer allowlist, parameter counter, and shape validator.
- **`server/worker.py`:** isolated spawn-safe subprocess entrypoint (Windows & Linux) executing the real `tensorix.training.Trainer`, streaming JSON-line telemetry to stdout, honoring a cooperative cancel marker file, and saving models atomically via `tensorix.serialization.save_model`.
- **`server/job_manager.py`:** bounded queue & worker pool (`max_concurrent_jobs=1` default), bounded SSE ring buffer (`500` events) with `after_id` / `Last-Event-ID` replay, graceful shutdown, and bounded forced termination.
- **`server/app.py`:** FastAPI factory wiring middleware, exception handlers, lifecycle hooks, and `/api/v1/` routes.

## Startup Command
```powershell
$env:TENSORIX_API_TOKEN = "your-local-secret"
uvicorn "server.app:create_app" --factory --host 127.0.0.1 --port 8000
```
