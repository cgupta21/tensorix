# TENSORIX Phase 12A Report — Release Packaging & Final Security Gates

**Version:** `0.11.0.dev0` (unchanged)  
**Date:** 2026-12-27  
**Environment:** Windows 11, Python `3.13.17`, NumPy `2.5.5` (sole core runtime dependency)

---

## 1. Security Closure

### 1.1 Python Dependency Audit (`pip-audit`)
Executed using an **isolated temporary virtual environment** (`audit_venv`) against the exact frozen dependencies of `.venv` (`--no-deps --disable-pip`):
- **Result:** **`No known vulnerabilities found`** (`0` critical, `0` high, `0` moderate, `0` low).

### 1.2 ECharts Advisory Review (`GHSA-fgmj-fm8m-jvvx`)
- **Severity:** Moderate (XSS in Apache ECharts `<6.1.0`).
- **Root cause:** Unescaped HTML in `series.data[i].name` when using the **`Lines` series** (plural `LinesChart`, geographic/flow lines) with default `tooltip.formatter` unset.
- **Applicability to TENSORIX:** **Not applicable.** `web/src/components/EChart.tsx` imports and registers **only** `LineChart` (singular) and `HeatmapChart` with `CanvasRenderer`. The vulnerable `LinesChart` series is never imported, registered, or bundled.
- **Decision:** Do **not** run forced breaking upgrades (`npm audit fix --force`). Retain `echarts@^5.5.1` and schedule a controlled major upgrade to `echarts@6.1.0+` in a future maintenance cycle.

### 1.3 Archive Decompression & Path Traversal Fix
Found and fixed a genuine gap in `tensorix/serialization/model_io.py` and `checkpoint.py`: previously only compressed file sizes on disk were checked against `max_bytes`.
- Added `_validate_npz_archive(arr_path, max_bytes)` using `zipfile.ZipFile.infolist()` **before** `np.load` to:
  1. Reject archive members with absolute paths, backslashes, or `..` traversal segments.
  2. Reject negative member sizes.
  3. Reject archives whose total uncompressed payload exceeds `max_bytes`.
- Added unit test `test_npz_archive_traversal_and_decompression_limit_rejected` in `tests/unit/test_phase09_acceptance.py`.

### 1.4 Targeted Security & Resume Verification
- `tests/unit/test_phase09_acceptance.py`, `tests/integration/test_backend_api.py`, `tests/integration/test_checkpoint_resume.py`, `tests/integration/test_model_serialization.py`: **12/12 passed** (covering deterministic checkpoint resume with Dropout & BatchNorm, archive limits, worker cancellation, and SSE lifecycle).
- **Credential / secret scan (`tensorix/`, `server/`, `web/src/`):** **0 findings**.

---

## 2. Packaging Verification

### 2.1 Packaging Fix & Build
- Updated `pyproject.toml` `[tool.setuptools.packages.find]` from `include = ["tensorix*"]` to `include = ["tensorix*", "server*"]` so optional `[server]` installations from wheel/sdist include all backend modules while keeping core runtime dependencies strictly `["numpy>=2.0,<3.0"]`.
- Built distributions via `python -m build`:
  - `dist/tensorix-0.11.0.dev0-py3-none-any.whl` (`110,590` bytes) — contains `tensorix/*`, `server/*`, `tensorix/py.typed`, and `LICENSE`.
  - `dist/tensorix-0.11.0.dev0.tar.gz` (`88,302` bytes).
- Regenerated `requirements-dev.lock.txt` cleanly from `.venv` (removed stale Phase 01 versions and editable comments).

### 2.2 Clean Virtual Environment Installation Tests
| Install Mode | Environment | Result | Installed Runtime Deps |
| --- | --- | --- | --- |
| **SDK-only** (`wheel`) | Clean `sdk_venv` | **PASS** (`SDK OK: 0.11.0.dev0 [2.0, 4.0]`) | **`numpy==2.5.5` only** |
| **Optional server** (`wheel[server]`) | Clean `srv_venv` | **PASS** (`SERVER OK: 0.11.0.dev0 True`) | `numpy` + `fastapi`, `pydantic`, `uvicorn` |

---

## 3. Production Static Serving & Docker Configuration

### 3.1 Same-Origin FastAPI Static Serving
Added optional `frontend_dir` (`TENSORIX_FRONTEND_DIR`) support to `server/config.py` and `server/app.py`:
- Serves built `web/dist` assets and SPA fallback `index.html` while keeping `/api/v1/*` strictly routed and authenticated.
- Resolves requested paths and enforces containment inside `frontend_dir` (preventing path traversal).
- Verified via localhost `TestClient` smoke test:
  - `GET /` → `200` (HTML)
  - `GET /training` → `200` (SPA fallback HTML)
  - `GET /api/v1/health` → `200` (`0.11.0.dev0`)
  - `GET /api/v1/datasets` (no token) → `401`
  - `GET /api/v1/datasets` (valid token) → `200`
  - `GET /../pyproject.toml` → traversal blocked (`[project]` not served)

### 3.2 Docker Configuration (CI-Ready; Local Runtime Verification Pending)
Created:
- `Dockerfile` — 3-stage build (`node:22-alpine` web build → `python:3.13-slim` wheel build → non-root `tensorix` UID `10001` runtime, `HEALTHCHECK`, `STOPSIGNAL SIGTERM`).
- `docker-compose.yml` — loopback-only binding (`127.0.0.1:8000:8000`), persistent volume `tensorix_artifacts:/app/artifacts`, `no-new-privileges:true`, `stop_grace_period: 15s`, healthcheck.
- `.dockerignore` — excludes `.git`, `.venv`, `node_modules`, `datasets/*`, `artifacts`, caches, screenshots, DBs, and local secrets.
- **Docker local status:** `docker` is **not installed** in this Windows environment. Container build, startup, restart persistence, and live container smoke tests are **pending** execution on a Docker-enabled host or GitHub CI.

---

## 4. Repository Preparation

Updated `.gitignore` to exclude:
- `web/node_modules/`, `web/dist/`, `web/test-results/`, `web/playwright-report/`, `node_modules/`
- `artifacts/`, `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite`, `*.sqlite3`, `*.npz`, `*.pt`, `*.pth`
- `.env`, `.env.*`, `*.pem`, `*.key`

Preserved source, lock files (`requirements-dev.lock.txt`, `web/package-lock.json`), documentation, `docs/screenshots/`, and reproducible benchmark results (`benchmarks/*.json`).

---

## 5. Quality Gates

| Gate | Result |
| --- | --- |
| `ruff format --check .` | **PASS** (`141 files already formatted`) |
| `ruff check .` | **PASS** (`All checks passed!`) |
| `mypy tensorix server` | **PASS** (`Success: no issues found in 60 source files`) |
| `pytest --cov=tensorix` | **PASS** (`170 passed`, **`90.58%`** coverage) |
| `npm --prefix web run lint` | **PASS** (`0 errors`, `1` pre-existing TanStack Table compiler warning) |
| `npm --prefix web run typecheck` | **PASS** |
| `npm --prefix web run build` | **PASS** (`7.14s`) |
| `git diff --check` | **PASS** |

---

## 6. Unresolved Release Blockers

1. **Docker runtime verification pending:** `docker` is unavailable locally; execute `docker compose build && docker compose up` smoke tests (startup, training, telemetry, inference, restart persistence) in CI or a Docker host before public release.
2. **Moderate ECharts advisory (`GHSA-fgmj-fm8m-jvvx`):** Not applicable to current `LineChart`/`HeatmapChart` usage; plan controlled major upgrade to `echarts@6.1.0+`.
3. **Repository state:** Still uncommitted on local `main` with no remote or published release.
