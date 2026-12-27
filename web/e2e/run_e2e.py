"""Run Playwright acceptance tests against live isolated Uvicorn + Vite servers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
TOKEN = "e2e-local-secret-token"


def _wait_http(url: str, timeout: float = 25.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="tensorix-e2e-") as tmp:
        env = os.environ.copy()
        env["TENSORIX_API_TOKEN"] = TOKEN
        env["TENSORIX_E2E_TOKEN"] = TOKEN
        env["PYTHONUNBUFFERED"] = "1"

        backend_cmd = [
            sys.executable,
            "-c",
            (
                "import uvicorn; from pathlib import Path; "
                "from server.config import ServerConfig; "
                "from server.app import create_app; "
                f"cfg = ServerConfig(storage_dir=Path(r'{tmp}'), api_token='{TOKEN}'); "
                "uvicorn.run(create_app(cfg), host='127.0.0.1', "
                "port=8000, log_level='warning')"
            ),
        ]
        npm_bin = shutil.which("npm.cmd" if os.name == "nt" else "npm") or "npm"
        npx_bin = shutil.which("npx.cmd" if os.name == "nt" else "npx") or "npx"
        vite_cmd = [
            npm_bin,
            "run",
            "dev",
            "--",
            "--host",
            "127.0.0.1",
            "--port",
            "5173",
        ]

        backend = subprocess.Popen(backend_cmd, cwd=ROOT, env=env)
        vite = subprocess.Popen(vite_cmd, cwd=WEB, env=env)
        try:
            _wait_http("http://127.0.0.1:8000/api/v1/health")
            _wait_http("http://127.0.0.1:5173/")
            print("Live Uvicorn + Vite ready. Running Playwright...")
            result = subprocess.run(
                [npx_bin, "playwright", "test", *sys.argv[1:]],
                cwd=WEB,
                env=env,
                check=False,
            )
            return result.returncode
        finally:
            vite.terminate()
            backend.terminate()
            for proc in (vite, backend):
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
