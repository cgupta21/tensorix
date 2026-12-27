"""Bounded subprocess job manager with SSE history and cooperative cancel."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from server.config import ServerConfig
from server.database import Database
from tensorix.exceptions import ConfigurationError

__all__ = ["JobManager"]


@dataclass
class _JobRuntime:
    job_id: str
    experiment_id: str
    events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=500))
    next_event_id: int = 1
    process: subprocess.Popen[str] | None = None
    finished: bool = False
    cancel_requested: bool = False
    cond: threading.Condition = field(default_factory=threading.Condition)


class JobManager:
    """Manages isolated CPU training subprocesses outside the FastAPI event loop."""

    config: ServerConfig
    db: Database
    _lock: threading.Lock
    _runtimes: dict[str, _JobRuntime]
    _active_count: int
    _queue: deque[tuple[str, dict[str, Any]]]
    _shutdown: bool

    def __init__(self, config: ServerConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self._lock = threading.Lock()
        self._runtimes = {}
        self._active_count = 0
        self._queue = deque()
        self._shutdown = False

    def submit(self, experiment: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if len(self._queue) >= self.config.max_queued_jobs:
                raise ConfigurationError(
                    f"Training queue full (max={self.config.max_queued_jobs})."
                )
            job_id = f"job_{uuid.uuid4().hex[:12]}"
            total_epochs = int(experiment["hyperparams"]["epochs"])
            job = self.db.create_job(job_id, experiment["id"], total_epochs)
            rt = _JobRuntime(
                job_id=job_id,
                experiment_id=experiment["id"],
                events=deque(maxlen=self.config.max_event_history),
            )
            self._runtimes[job_id] = rt
            self._queue.append((job_id, experiment))
            self._dispatch_locked()
            return job

    def _dispatch_locked(self) -> None:
        while (
            not self._shutdown
            and self._active_count < self.config.max_concurrent_jobs
            and self._queue
        ):
            job_id, exp = self._queue.popleft()
            self._active_count += 1
            thread = threading.Thread(
                target=self._run_worker,
                args=(job_id, exp),
                daemon=True,
                name=f"tensorix-{job_id}",
            )
            thread.start()

    def _append_event(self, rt: _JobRuntime, payload: dict[str, Any]) -> None:
        with rt.cond:
            event = {"id": rt.next_event_id, **payload}
            rt.next_event_id += 1
            rt.events.append(event)
            rt.cond.notify_all()

    def _run_worker(self, job_id: str, experiment: dict[str, Any]) -> None:
        rt = self._runtimes[job_id]
        job_dir = self.config.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        spec_path = job_dir / "spec.json"
        cancel_file = job_dir / "cancel.flag"
        model_id = f"mdl_{uuid.uuid4().hex[:12]}"
        model_dir = self.config.models_dir / model_id

        spec = {
            "storage_dir": str(self.config.storage_dir.resolve()),
            "dataset_id": experiment["dataset_id"],
            "architecture": experiment["architecture"],
            "hyperparams": experiment["hyperparams"],
            "cancel_file": str(cancel_file.resolve()),
            "model_dir": str(model_dir.resolve()),
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

        if rt.cancel_requested:
            self.db.update_job(job_id, status="cancelled", clear_pid=True)
            self._append_event(rt, {"event_type": "cancelled", "epoch": 0})
            self._finish_worker(rt)
            return

        proc: subprocess.Popen[str] | None = None
        completed_ok = False
        cancelled_ok = False
        error_detail: str | None = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "server.worker", str(spec_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            rt.process = proc
            self.db.update_job(job_id, status="running", pid=proc.pid)
            self._append_event(rt, {"event_type": "started", "job_id": job_id})

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                etype = payload.get("event_type")
                if etype == "epoch_end":
                    epoch = int(payload.get("epoch", 0))
                    m = payload.get("metrics", {})
                    lrs = payload.get("learning_rates", [])
                    elapsed = payload.get("elapsed_seconds")
                    self.db.record_metric(job_id, epoch, m, lrs, elapsed)
                    self.db.update_job(
                        job_id,
                        current_epoch=epoch + 1,
                        latest_metrics=m,
                    )
                elif etype == "completed":
                    completed_ok = True
                    self.db.register_model(
                        model_id=model_id,
                        experiment_id=experiment["id"],
                        job_id=job_id,
                        artifact_name=model_id,
                        param_count=int(payload.get("param_count", 0)),
                        eval_metrics=payload.get("eval_metrics", {}),
                    )
                    self.db.update_job(
                        job_id,
                        status="completed",
                        clear_pid=True,
                        current_epoch=int(payload.get("epoch", 0)),
                        latest_metrics=payload.get("eval_metrics"),
                        model_id=model_id,
                    )
                elif etype == "cancelled":
                    cancelled_ok = True
                    self.db.update_job(job_id, status="cancelled", clear_pid=True)
                elif etype == "error":
                    error_detail = str(payload.get("detail", "Worker error."))
                self._append_event(rt, payload)

            rc = proc.wait(timeout=10.0)
            if not completed_ok and not cancelled_ok:
                if self._runtimes[job_id].cancel_requested:
                    self.db.update_job(job_id, status="cancelled", clear_pid=True)
                    self._append_event(rt, {"event_type": "cancelled"})
                else:
                    msg = error_detail or f"Worker exited with code {rc}."
                    self.db.update_job(
                        job_id, status="failed", clear_pid=True, error_message=msg
                    )
                    self._append_event(rt, {"event_type": "failed", "detail": msg})
        except Exception as exc:
            msg = str(exc)
            self.db.update_job(
                job_id, status="failed", clear_pid=True, error_message=msg
            )
            self._append_event(rt, {"event_type": "failed", "detail": msg})
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            self._finish_worker(rt)

    def _finish_worker(self, rt: _JobRuntime) -> None:
        with rt.cond:
            rt.finished = True
            rt.cond.notify_all()
        with self._lock:
            self._active_count = max(0, self._active_count - 1)
            self._dispatch_locked()

    def cancel(self, job_id: str) -> bool:
        rt = self._runtimes.get(job_id)
        if rt is None:
            return False
        rt.cancel_requested = True
        cancel_file = self.config.jobs_dir / job_id / "cancel.flag"
        cancel_file.parent.mkdir(parents=True, exist_ok=True)
        cancel_file.write_text("cancel", encoding="utf-8")

        proc = rt.process
        if proc is not None and proc.poll() is None:
            deadline = time.monotonic() + self.config.cancel_grace_seconds
            while time.monotonic() < deadline and proc.poll() is None:
                time.sleep(0.05)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        return True

    def iter_events(self, job_id: str, *, after_id: int = 0) -> Any:
        """Yield SSE-formatted event strings with bounded replay on reconnect."""
        rt = self._runtimes.get(job_id)
        if rt is None:
            yield f"data: {json.dumps({'event_type': 'eof'})}\n\n"
            return
        cursor = after_id
        while True:
            with rt.cond:
                pending = [e for e in rt.events if e["id"] > cursor]
                done = rt.finished
                if not pending and not done:
                    rt.cond.wait(timeout=1.0)
                    pending = [e for e in rt.events if e["id"] > cursor]
                    done = rt.finished
            for evt in pending:
                cursor = evt["id"]
                yield f"id: {evt['id']}\ndata: {json.dumps(evt)}\n\n"
            if done and not pending:
                break

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            ids = list(self._runtimes.keys())
        for jid in ids:
            rt = self._runtimes.get(jid)
            if rt is not None and not rt.finished:
                self.cancel(jid)
