"""FastAPI application factory for TENSORIX Phase 09 loopback backend."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

import tensorix as tx
from server.config import ServerConfig
from server.database import Database
from server.datasets import (
    import_numeric_dataset,
    list_datasets,
    load_dataset_arrays,
)
from server.job_manager import JobManager
from server.lab import create_lab_router
from server.model_builder import ALLOWED_LAYERS, validate_model_spec
from server.schemas import (
    DatasetImportRequest,
    ExperimentCompareRequest,
    ExperimentCreateRequest,
    InferenceRequest,
    ModelSpec,
    TrainingStartRequest,
)
from server.security import (
    resolve_safe_child,
    validate_host_header,
    validate_id,
    validate_origin_header,
    verify_bearer_token,
)
from tensorix import serialization
from tensorix.exceptions import TensorixError

__all__ = ["create_app"]


def create_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = ServerConfig() if config is None else config
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    manager = JobManager(cfg, db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        db.recover_interrupted_jobs()
        yield
        manager.shutdown()

    app = FastAPI(
        title="TENSORIX API",
        version=tx.__version__,
        description="Local CPU-only deep learning & experiment management API.",
        openapi_url="/api/v1/openapi.json",
        docs_url="/api/v1/docs",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.db = db
    app.state.job_manager = manager

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Any) -> Any:
        try:
            validate_host_header(request, cfg.allowed_hosts)
            validate_origin_header(request, cfg.allowed_origins)
            content_length = request.headers.get("content-length")
            if (
                content_length is not None
                and int(content_length) > cfg.max_request_bytes
            ):
                return JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    content={
                        "error": "RequestTooLarge",
                        "detail": "Request body exceeds configured limit.",
                    },
                )
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": "SecurityError", "detail": str(exc.detail)},
            )
        return await call_next(request)

    @app.exception_handler(TensorixError)
    async def tensorix_error_handler(
        _request: Request, exc: TensorixError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "HTTPError", "detail": str(exc.detail)},
        )

    def require_auth(request: Request) -> None:
        verify_bearer_token(request, cfg.api_token)

    app.include_router(create_lab_router(cfg, require_auth))

    # ------------------------------------------------------------------
    # Health & Capabilities (public loopback probe)
    # ------------------------------------------------------------------
    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": tx.__version__,
            "device": "cpu",
            "numpy_version": np.__version__,
            "allowed_layers": sorted(ALLOWED_LAYERS),
            "max_concurrent_jobs": cfg.max_concurrent_jobs,
        }

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    @app.get("/api/v1/datasets", dependencies=[Depends(require_auth)])
    def api_list_datasets() -> dict[str, Any]:
        return {"datasets": list_datasets(cfg)}

    @app.get("/api/v1/datasets/{dataset_id}", dependencies=[Depends(require_auth)])
    def api_get_dataset(dataset_id: str) -> dict[str, Any]:
        safe_id = validate_id(dataset_id, label="dataset_id")
        x_arr, y_arr, meta = load_dataset_arrays(cfg, safe_id)
        return {
            **meta,
            "x_dtype": x_arr.dtype.name,
            "y_dtype": y_arr.dtype.name,
            "preview_x": x_arr[:5].tolist(),
            "preview_y": y_arr[:5].tolist(),
        }

    @app.post(
        "/api/v1/datasets/import",
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_auth)],
    )
    def api_import_dataset(payload: DatasetImportRequest) -> dict[str, Any]:
        return import_numeric_dataset(
            cfg,
            dataset_id=payload.id,
            name=payload.name,
            task_type=payload.task_type,
            features=payload.features,
            targets=payload.targets,
        )

    # ------------------------------------------------------------------
    # Model Architecture Validation
    # ------------------------------------------------------------------
    @app.post("/api/v1/models/validate", dependencies=[Depends(require_auth)])
    def api_validate_model(spec: ModelSpec) -> dict[str, Any]:
        return validate_model_spec(spec.model_dump(), max_parameters=cfg.max_parameters)

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/experiments",
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_auth)],
    )
    def api_create_experiment(payload: ExperimentCreateRequest) -> dict[str, Any]:
        # Validate dataset exists and architecture is safe before persisting.
        load_dataset_arrays(cfg, payload.dataset_id)
        validate_model_spec(
            payload.architecture.model_dump(), max_parameters=cfg.max_parameters
        )
        exp_id = f"exp_{uuid.uuid4().hex[:12]}"
        return db.create_experiment(
            exp_id=exp_id,
            name=payload.name,
            dataset_id=payload.dataset_id,
            architecture=payload.architecture.model_dump(),
            hyperparams=payload.hyperparams.model_dump(),
        )

    @app.get("/api/v1/experiments", dependencies=[Depends(require_auth)])
    def api_list_experiments() -> dict[str, Any]:
        return {"experiments": db.list_experiments()}

    @app.get(
        "/api/v1/experiments/{experiment_id}", dependencies=[Depends(require_auth)]
    )
    def api_get_experiment(experiment_id: str) -> dict[str, Any]:
        safe_id = validate_id(experiment_id, label="experiment_id")
        exp = db.get_experiment(safe_id)
        if exp is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        return {**exp, "jobs": db.list_jobs_for_experiment(safe_id)}

    @app.post("/api/v1/experiments/compare", dependencies=[Depends(require_auth)])
    def api_compare_experiments(payload: ExperimentCompareRequest) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for eid in payload.experiment_ids:
            safe_id = validate_id(eid, label="experiment_id")
            exp = db.get_experiment(safe_id)
            if exp is None:
                raise HTTPException(
                    status_code=404, detail=f"Experiment {safe_id!r} not found."
                )
            jobs = db.list_jobs_for_experiment(safe_id)
            items.append(
                {
                    "id": exp["id"],
                    "name": exp["name"],
                    "status": exp["status"],
                    "hyperparams": exp["hyperparams"],
                    "latest_metrics": jobs[0]["latest_metrics"] if jobs else None,
                }
            )
        return {"comparison": items}

    # ------------------------------------------------------------------
    # Training Jobs & Authenticated SSE Telemetry
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/training/start",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_auth)],
    )
    def api_start_training(payload: TrainingStartRequest) -> dict[str, Any]:
        safe_id = validate_id(payload.experiment_id, label="experiment_id")
        exp = db.get_experiment(safe_id)
        if exp is None:
            raise HTTPException(status_code=404, detail="Experiment not found.")
        return manager.submit(exp)

    @app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_auth)])
    def api_get_job(job_id: str) -> dict[str, Any]:
        safe_id = validate_id(job_id, label="job_id")
        job = db.get_job(safe_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @app.post("/api/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_auth)])
    def api_cancel_job(job_id: str) -> dict[str, Any]:
        safe_id = validate_id(job_id, label="job_id")
        job = db.get_job(safe_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        ok = manager.cancel(safe_id)
        return {"job_id": safe_id, "cancel_sent": ok}

    @app.get("/api/v1/jobs/{job_id}/history", dependencies=[Depends(require_auth)])
    def api_job_history(job_id: str) -> dict[str, Any]:
        safe_id = validate_id(job_id, label="job_id")
        job = db.get_job(safe_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"job_id": safe_id, "history": db.get_job_metrics(safe_id)}

    @app.get("/api/v1/jobs/{job_id}/events", dependencies=[Depends(require_auth)])
    def api_job_events(
        job_id: str,
        request: Request,
        after_id: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        safe_id = validate_id(job_id, label="job_id")
        if db.get_job(safe_id) is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        last_evt = request.headers.get("last-event-id")
        cursor = int(last_evt) if (last_evt and last_evt.isdigit()) else after_id
        return StreamingResponse(
            manager.iter_events(safe_id, after_id=cursor),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # Model Registry, Inference & Artifact Retrieval
    # ------------------------------------------------------------------
    @app.get("/api/v1/models", dependencies=[Depends(require_auth)])
    def api_list_models() -> dict[str, Any]:
        return {"models": db.list_models()}

    @app.get("/api/v1/models/{model_id}", dependencies=[Depends(require_auth)])
    def api_get_model(model_id: str) -> dict[str, Any]:
        safe_id = validate_id(model_id, label="model_id")
        model = db.get_model(safe_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found.")
        return model

    @app.post("/api/v1/models/{model_id}/predict", dependencies=[Depends(require_auth)])
    def api_predict_model(model_id: str, payload: InferenceRequest) -> dict[str, Any]:
        safe_id = validate_id(model_id, label="model_id")
        record = db.get_model(safe_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found.")
        model_dir = resolve_safe_child(cfg.models_dir, safe_id, label="model_id")
        model = serialization.load_model(model_dir, max_bytes=cfg.max_artifact_bytes)
        model.eval()
        arr = np.asarray(payload.inputs, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise HTTPException(status_code=400, detail="Inputs must be finite.")
        with tx.no_grad():
            preds = model(tx.tensor(arr))
        return {"model_id": safe_id, "predictions": preds.tolist()}

    @app.get(
        "/api/v1/models/{model_id}/artifacts/{filename}",
        dependencies=[Depends(require_auth)],
    )
    def api_download_artifact(model_id: str, filename: str) -> FileResponse:
        if filename not in ("model.json", "weights.npz"):
            raise HTTPException(status_code=404, detail="Artifact not available.")
        model_dir = resolve_safe_child(cfg.models_dir, model_id, label="model_id")
        target = model_dir / filename
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact file not found.")
        return FileResponse(path=target, filename=f"{model_id}_{filename}")

    # ------------------------------------------------------------------
    # Optional Same-Origin Production Frontend Serving
    # ------------------------------------------------------------------
    if cfg.frontend_dir is not None:
        dist_root = cfg.frontend_dir.resolve()
        index_html = dist_root / "index.html"
        if index_html.is_file():

            @app.get("/{full_path:path}", include_in_schema=False)
            def serve_frontend(full_path: str) -> FileResponse:
                if full_path.startswith("api/") or full_path == "api":
                    raise HTTPException(status_code=404, detail="Not found.")
                candidate = (dist_root / full_path).resolve()
                if (
                    candidate != dist_root
                    and dist_root in candidate.parents
                    and candidate.is_file()
                ):
                    return FileResponse(path=candidate)
                return FileResponse(path=index_html)

    return app
