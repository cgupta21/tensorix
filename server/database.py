"""SQLite persistence for experiments, jobs, training metrics, and models."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["Database", "utc_now_iso"]


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    architecture_json TEXT NOT NULL,
    hyperparams_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    status TEXT NOT NULL,
    pid INTEGER,
    current_epoch INTEGER NOT NULL DEFAULT 0,
    total_epochs INTEGER NOT NULL,
    error_message TEXT,
    latest_metrics_json TEXT,
    model_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    epoch INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    lr_json TEXT NOT NULL,
    elapsed_seconds REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    job_id TEXT NOT NULL REFERENCES jobs(id),
    artifact_name TEXT NOT NULL,
    param_count INTEGER NOT NULL,
    eval_metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class Database:
    """Thread-safe transactional SQLite store using Python stdlib ``sqlite3``."""

    path: Path

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs left queued/running across server restarts as failed."""
        now = utc_now_iso()
        msg = "Server restarted while job was in progress."
        with self.connect() as conn:
            cur = conn.execute(
                "SELECT id, experiment_id FROM jobs "
                "WHERE status IN ('queued', 'running')"
            )
            rows = cur.fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE jobs SET status='failed', pid=NULL, error_message=?, "
                    "updated_at=? WHERE id=?",
                    (msg, now, row["id"]),
                )
                conn.execute(
                    "UPDATE experiments SET status='failed', updated_at=? WHERE id=?",
                    (now, row["experiment_id"]),
                )
            return len(rows)

    def create_experiment(
        self,
        exp_id: str,
        name: str,
        dataset_id: str,
        architecture: dict[str, Any],
        hyperparams: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO experiments VALUES (?, ?, ?, ?, ?, 'created', ?, ?)",
                (
                    exp_id,
                    name,
                    dataset_id,
                    json.dumps(architecture),
                    json.dumps(hyperparams),
                    now,
                    now,
                ),
            )
        return self.get_experiment(exp_id)  # type: ignore[return-value]

    def list_experiments(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id=?", (exp_id,)
            ).fetchone()
        return self._row_to_experiment(row) if row is not None else None

    def _row_to_experiment(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "dataset_id": row["dataset_id"],
            "architecture": json.loads(row["architecture_json"]),
            "hyperparams": json.loads(row["hyperparams_json"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_job(
        self, job_id: str, experiment_id: str, total_epochs: int
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO jobs (id, experiment_id, status, pid, current_epoch, "
                "total_epochs, created_at, updated_at) "
                "VALUES (?, ?, 'queued', NULL, 0, ?, ?, ?)",
                (job_id, experiment_id, total_epochs, now, now),
            )
            conn.execute(
                "UPDATE experiments SET status='queued', updated_at=? WHERE id=?",
                (now, experiment_id),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        pid: int | None = None,
        clear_pid: bool = False,
        current_epoch: int | None = None,
        error_message: str | None = None,
        latest_metrics: dict[str, Any] | None = None,
        model_id: str | None = None,
    ) -> None:
        now = utc_now_iso()
        sets = ["updated_at=?"]
        vals: list[Any] = [now]
        if status is not None:
            sets.append("status=?")
            vals.append(status)
        if clear_pid:
            sets.append("pid=NULL")
        elif pid is not None:
            sets.append("pid=?")
            vals.append(pid)
        if current_epoch is not None:
            sets.append("current_epoch=?")
            vals.append(current_epoch)
        if error_message is not None:
            sets.append("error_message=?")
            vals.append(error_message)
        if latest_metrics is not None:
            sets.append("latest_metrics_json=?")
            vals.append(json.dumps(latest_metrics))
        if model_id is not None:
            sets.append("model_id=?")
            vals.append(model_id)
        vals.append(job_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", vals)
            if status is not None:
                row = conn.execute(
                    "SELECT experiment_id FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if row is not None:
                    conn.execute(
                        "UPDATE experiments SET status=?, updated_at=? WHERE id=?",
                        (status, now, row["experiment_id"]),
                    )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs_for_experiment(self, experiment_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE experiment_id=? ORDER BY created_at DESC",
                (experiment_id,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def _row_to_job(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "status": row["status"],
            "pid": row["pid"],
            "current_epoch": row["current_epoch"],
            "total_epochs": row["total_epochs"],
            "error_message": row["error_message"],
            "latest_metrics": (
                json.loads(row["latest_metrics_json"])
                if row["latest_metrics_json"]
                else None
            ),
            "model_id": row["model_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def record_metric(
        self,
        job_id: str,
        epoch: int,
        metrics: dict[str, float],
        learning_rates: list[float],
        elapsed_seconds: float | None,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO metrics (job_id, epoch, metrics_json, lr_json, "
                "elapsed_seconds, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    epoch,
                    json.dumps(metrics),
                    json.dumps(learning_rates),
                    elapsed_seconds,
                    now,
                ),
            )

    def get_job_metrics(self, job_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT epoch, metrics_json, lr_json, elapsed_seconds, created_at "
                "FROM metrics WHERE job_id=? ORDER BY epoch ASC, id ASC",
                (job_id,),
            ).fetchall()
        return [
            {
                "epoch": r["epoch"],
                "metrics": json.loads(r["metrics_json"]),
                "learning_rates": json.loads(r["lr_json"]),
                "elapsed_seconds": r["elapsed_seconds"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def register_model(
        self,
        model_id: str,
        experiment_id: str,
        job_id: str,
        artifact_name: str,
        param_count: int,
        eval_metrics: dict[str, float],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO models VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    model_id,
                    experiment_id,
                    job_id,
                    artifact_name,
                    param_count,
                    json.dumps(eval_metrics),
                    now,
                ),
            )
        return self.get_model(model_id)  # type: ignore[return-value]

    def list_models(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE id=?", (model_id,)
            ).fetchone()
        return self._row_to_model(row) if row is not None else None

    def _row_to_model(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "job_id": row["job_id"],
            "artifact_name": row["artifact_name"],
            "param_count": row["param_count"],
            "eval_metrics": json.loads(row["eval_metrics_json"]),
            "created_at": row["created_at"],
        }
