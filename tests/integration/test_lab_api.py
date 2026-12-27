"""Integration tests for Phase 10 /api/v1/lab/* endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.config import ServerConfig

TOKEN = "phase10-lab-token"


@pytest.mark.integration
def test_lab_tensor_autograd_cnn_and_optimizer_endpoints(tmp_path: Path) -> None:
    cfg = ServerConfig(storage_dir=tmp_path / "artifacts", api_token=TOKEN)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(create_app(cfg)) as client:
        # Tensor Playground
        t_res = client.post(
            "/api/v1/lab/tensor",
            headers=headers,
            json={
                "op": "matmul",
                "a": [[1, 2], [3, 4]],
                "b": [[5, 6], [7, 8]],
                "dtype": "float32",
            },
        )
        assert t_res.status_code == 200
        assert t_res.json()["result"] == [[19.0, 22.0], [43.0, 50.0]]

        # Autograd Visualizer
        ag_res = client.post(
            "/api/v1/lab/autograd",
            headers=headers,
            json={"preset": "quadratic", "x": 3.0, "w": 2.0, "b": 1.0},
        )
        assert ag_res.status_code == 200
        nodes = {n["id"]: n for n in ag_res.json()["nodes"]}
        # y = x^2 + w*x + b => dy/dx = 2x + w = 8.0
        assert nodes["x"]["grad"] == pytest.approx(8.0)
        assert nodes["out"]["value"] == pytest.approx(16.0)

        # CNN Visualizer
        cnn_res = client.post(
            "/api/v1/lab/cnn",
            headers=headers,
            json={"pattern": "checkerboard", "out_channels": 3, "kernel_size": 3},
        )
        assert cnn_res.status_code == 200
        assert cnn_res.json()["kernel_shape"] == [3, 1, 3, 3]
        assert len(cnn_res.json()["feature_maps"]) == 3

        # Optimizer Lab
        opt_res = client.post(
            "/api/v1/lab/optimizer-compare",
            headers=headers,
            json={"dataset": "xor", "steps": 10, "seed": 42},
        )
        assert opt_res.status_code == 200
        assert len(opt_res.json()["results"]) == 5
        assert all(len(r["losses"]) == 10 for r in opt_res.json()["results"])
