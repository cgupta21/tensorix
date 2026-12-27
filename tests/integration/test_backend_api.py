"""Integration tests for the Phase 09 loopback FastAPI backend."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.config import ServerConfig
from server.database import Database

TEST_TOKEN = "test-secret-token-for-phase-09"


def _make_client(tmp_path: Path) -> TestClient:
    cfg = ServerConfig(storage_dir=tmp_path / "artifacts", api_token=TEST_TOKEN)
    return TestClient(create_app(cfg))


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.mark.integration
def test_auth_host_origin_and_security_boundaries(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Health probe is public
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["device"] == "cpu"

        # Protected endpoints require valid bearer token
        assert client.get("/api/v1/datasets").status_code == 401
        assert (
            client.get(
                "/api/v1/datasets", headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        assert client.get("/api/v1/datasets", headers=_auth()).status_code == 200

        # Untrusted Host & Origin headers rejected
        assert (
            client.get("/api/v1/health", headers={"Host": "evil.example"}).status_code
            == 400
        )
        assert (
            client.get(
                "/api/v1/health", headers={"Origin": "https://evil.example"}
            ).status_code
            == 403
        )

        # Path traversal & disallowed artifacts rejected
        assert client.get(
            "/api/v1/models/..secret/artifacts/model.json", headers=_auth()
        ).status_code in (400, 404)
        assert (
            client.get(
                "/api/v1/models/mdl_abc/artifacts/exec.py", headers=_auth()
            ).status_code
            == 404
        )


@pytest.mark.integration
def test_dataset_import_model_validation_and_restart_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "artifacts" / "tensorix.db"
    db = Database(db_path)
    db.create_experiment(
        "exp_old",
        "old",
        "xor",
        {
            "layers": [
                {"type": "Linear", "params": {"in_features": 2, "out_features": 1}}
            ]
        },
        {"epochs": 5},
    )
    db.create_job("job_stale", "exp_old", total_epochs=5)
    db.update_job("job_stale", status="running", pid=99999)

    with _make_client(tmp_path) as client:
        # Restart recovery marked stale job as failed
        j = client.get("/api/v1/jobs/job_stale", headers=_auth())
        assert j.status_code == 200
        assert j.json()["status"] == "failed"
        assert j.json()["pid"] is None

        # Import bounded numeric dataset
        imp = client.post(
            "/api/v1/datasets/import",
            headers=_auth(),
            json={
                "id": "custom_reg",
                "name": "Tiny Reg",
                "task_type": "regression",
                "features": [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
                "targets": [3.0, 5.0, 7.0],
            },
        )
        assert imp.status_code == 201
        info = client.get("/api/v1/datasets/custom_reg", headers=_auth())
        assert info.status_code == 200
        assert info.json()["num_samples"] == 3

        # Architecture validation rejects disallowed layer types
        bad_arch = client.post(
            "/api/v1/models/validate",
            headers=_auth(),
            json={"layers": [{"type": "EvalLayer", "params": {}}]},
        )
        assert bad_arch.status_code == 400

        good_arch = client.post(
            "/api/v1/models/validate",
            headers=_auth(),
            json={
                "layers": [
                    {
                        "type": "Linear",
                        "params": {"in_features": 3, "out_features": 4},
                    },
                    {"type": "ReLU"},
                    {
                        "type": "Linear",
                        "params": {"in_features": 4, "out_features": 1},
                    },
                ],
                "input_shape": [2, 3],
            },
        )
        assert good_arch.status_code == 200
        assert good_arch.json()["output_shape"] == [2, 1]
        assert good_arch.json()["param_count"] == 21


@pytest.mark.integration
def test_end_to_end_training_sse_artifact_and_inference(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        exp_resp = client.post(
            "/api/v1/experiments",
            headers=_auth(),
            json={
                "name": "reg_e2e",
                "dataset_id": "synthetic_regression",
                "architecture": {
                    "layers": [
                        {
                            "type": "Linear",
                            "params": {"in_features": 3, "out_features": 1},
                        }
                    ]
                },
                "hyperparams": {
                    "epochs": 6,
                    "batch_size": 16,
                    "learning_rate": 0.1,
                    "optimizer": "adam",
                    "loss": "mse",
                    "val_split": 0.2,
                    "seed": 7,
                },
            },
        )
        assert exp_resp.status_code == 201
        exp_id = exp_resp.json()["id"]

        start_resp = client.post(
            "/api/v1/training/start",
            headers=_auth(),
            json={"experiment_id": exp_id},
        )
        assert start_resp.status_code == 202
        job_id = start_resp.json()["id"]

        # Poll until subprocess worker finishes (bounded timeout)
        deadline = time.monotonic() + 20.0
        job_data: dict[str, object] = {}
        while time.monotonic() < deadline:
            r = client.get(f"/api/v1/jobs/{job_id}", headers=_auth())
            assert r.status_code == 200
            job_data = r.json()
            if job_data["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)

        assert job_data["status"] == "completed", job_data
        model_id = job_data["model_id"]
        assert isinstance(model_id, str)

        # Persisted metric history exists
        hist = client.get(f"/api/v1/jobs/{job_id}/history", headers=_auth())
        assert hist.status_code == 200
        assert len(hist.json()["history"]) == 6

        # Authenticated SSE replay returns ordered events
        sse = client.get(f"/api/v1/jobs/{job_id}/events?after_id=0", headers=_auth())
        assert sse.status_code == 200
        events = [
            json.loads(line[6:])
            for line in sse.text.splitlines()
            if line.startswith("data: ")
        ]
        assert any(e["event_type"] == "epoch_end" for e in events)
        assert any(e["event_type"] == "completed" for e in events)

        # Model artifact retrieval & inference
        meta_file = client.get(
            f"/api/v1/models/{model_id}/artifacts/model.json", headers=_auth()
        )
        assert meta_file.status_code == 200
        pred = client.post(
            f"/api/v1/models/{model_id}/predict",
            headers=_auth(),
            json={"inputs": [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]},
        )
        assert pred.status_code == 200
        assert len(pred.json()["predictions"]) == 2
        assert len(pred.json()["predictions"][0]) == 1

        # Experiment comparison endpoint
        cmp_resp = client.post(
            "/api/v1/experiments/compare",
            headers=_auth(),
            json={"experiment_ids": [exp_id, exp_id]},
        )
        assert cmp_resp.status_code == 200
        assert len(cmp_resp.json()["comparison"]) == 2
