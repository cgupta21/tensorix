# TENSORIX Phase 09 Report — Backend API & Experiment Management

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.9.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Targeted Acceptance Checks

Added `tests/unit/test_phase09_acceptance.py`:
- Checkpoint & model decompressed/file size limits rejected cleanly (`SerializationError`).
- Corrupt `model.json` and missing manifest array rejected cleanly (`SerializationError`).
- Oversized convolution window chunking (`memory_budget_bytes=1`) verified exact parity in both forward and backward passes (`rtol=1e-12`).

---

## 2. Implemented Backend (`server/`)

- Optional dependencies declared under `[project.optional-dependencies].server`: `fastapi`, `pydantic`, `uvicorn` (`httpx` in `dev`). Core `tensorix` runtime dependency remains **`numpy` only**.
- Modules: `config.py`, `security.py`, `database.py`, `schemas.py`, `datasets.py`, `model_builder.py`, `worker.py`, `job_manager.py`, `app.py`.
- Versioned `/api/v1/` REST API with OpenAPI spec (`/api/v1/openapi.json`), Swagger docs (`/api/v1/docs`), bearer-token authentication, Host/Origin validation, isolated subprocess training workers, SQLite experiment/job/metric/model persistence, restart recovery, authenticated SSE telemetry with replay, model registry, artifact retrieval, and live CPU inference.

---

## 3. Integration Verification Results

`tests/integration/test_backend_api.py` verified:
- Public `/api/v1/health` and `401` enforcement on protected endpoints.
- Host (`400`) and Origin (`403`) header rejection, path traversal and disallowed artifact rejection.
- SQLite restart recovery transitioning stale `running` jobs to `failed` with `pid=NULL`.
- Bounded numeric dataset import and allowlisted architecture validation with parameter counting and output shape inference.
- End-to-end real subprocess training (`synthetic_regression`, `6` epochs, `Adam`), persisted metric history, ordered authenticated SSE replay (`epoch_end` + `completed`), artifact download (`model.json`), live inference (`POST /api/v1/models/{id}/predict`), and experiment comparison.

---

## 4. Known Limitations & Deferred Work

- CPU-only (`device="cpu"`), single-host local SQLite backend.
- React frontend is deferred to Phase 10+.
- Real MNIST evaluation remains pending manual placement of local IDX files under `datasets/mnist/`.
- No remote repository, commit, deployment, or push created.
