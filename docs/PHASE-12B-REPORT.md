# TENSORIX Phase 12B Report — GitHub Repository & Cross-Platform CI

**Version:** `0.11.0.dev0` (unchanged)  
**Date:** 2026-12-27  
**Repository:** `https://github.com/cgupta21/tensorix` (**private**)  
**Verified Commit (`main` / `origin/main`):** `3607b62` (initial release commit: `23e0b660502987db72a27ebe95f94edd731fac88`)  
**Repository Size (initial release tree):** `210` files, `2,139,095` bytes (`2.04 MiB`)

---

## 1. Repository Preparation & Security Hygiene

- Verified zero excluded files were tracked (`.venv`, `node_modules`, `datasets/mnist`, `artifacts/`, `*.db`, `dist/`, `web/dist/`, `*.whl`, `*.tar.gz`, `.env` all excluded).
- Preserved source code, documentation, `docs/screenshots/`, reproducible benchmark JSONs (`benchmarks/*.json`), and dependency lock files (`requirements-dev.lock.txt`, `web/package-lock.json`).
- Source credential scan (`tensorix/`, `server/`, `web/src/`): **0 findings**.
- Made Playwright configuration portable:
  - `web/playwright.config.ts`: ignores local `%LOCALAPPDATA%\ms-playwright` cached paths when `process.env.CI` is set.
  - `web/e2e/run_e2e.py`: resolves `npm`/`npx` cross-platform via `shutil.which`.
- Added `.gitattributes` enforcing LF line endings (`* text=auto eol=lf`) and binary handling for images/fonts.

---

## 2. GitHub Actions CI Results

- **Initial Run (found 4 workflow/config issues):** `https://github.com/cgupta21/tensorix/actions/runs/52093590304` (`4/8` passed)
  1. `windows-latest` CRLF checkout vs Ruff `line-ending = "lf"` → fixed with `.gitattributes`.
  2. Wheel clean-install `pip freeze` matched `tensorix @ file://...` → fixed regex to `grep -Ev "^(tensorix|numpy)(==| @ )"`.
  3. `web/e2e/acceptance.spec.ts` checked `/v0\.10\.0\.dev0/` instead of `/v0\.\d+\.\d+\.dev0/` → updated regex.
  4. Docker CI smoke payload used old schema fields → aligned with `server/schemas.py`.
- **Verified Green Run (`3607b62`):** `https://github.com/cgupta21/tensorix/actions/runs/52094011752` (**`8/8` PASSED**)

| Job | Status | Duration | Notes |
| --- | --- | ---: | --- |
| `Frontend (lint, typecheck, test, build)` | **PASS** | `26s` | ESLint, `tsc`, Vitest, Vite production build |
| `Python (ubuntu-latest / py3.12)` | **PASS** | `40s` | Ruff format/lint, strict `mypy`, `pytest --cov=tensorix` (`>=90%`) |
| `Python (ubuntu-latest / py3.13)` | **PASS** | `36s` | Ruff format/lint, strict `mypy`, `pytest --cov=tensorix` (`>=90%`) |
| `Python (windows-latest / py3.13)` | **PASS** | `1m1s` | Ruff format/lint, strict `mypy`, `pytest --cov=tensorix` (`>=90%`) |
| `Wheel & sdist + clean installs` | **PASS** | `26s` | Built `.whl`/`.tar.gz`; SDK-only (`numpy` only) + `[server]` verified |
| `Security Audits (pip-audit + npm audit)` | **PASS** | `14s` | `pip-audit`: 0 vulns; `npm audit --omit=dev --audit-level=high`: PASS |
| `Docker Build & Runtime Acceptance` | **PASS** | `57s` | Non-root, loopback, auth, train, SSE, predict, downloads, restart persistence, `SIGTERM` |
| `Playwright E2E (Chromium, Firefox, WebKit)` | **PASS** | `1m47s` | Live Uvicorn + Vite across all 3 browsers |

---

## 3. Docker Acceptance Verification (via GitHub Actions)

All requirements verified inside `docker-acceptance` on `ubuntu-latest`:
- **Non-root container user:** `Container UID: 10001` (`!= 0`).
- **Loopback-only host port binding:** `127.0.0.1:8000`.
- **Health & same-origin frontend:** `GET /api/v1/health` → `200` (`0.11.0.dev0`); `GET /` → `200` HTML.
- **Authentication:** Unauthenticated `GET /api/v1/datasets` → `401`; authenticated requests → `200`.
- **Live training & SSE:** Imported `ci_xor`, created experiment, trained via worker subprocess to `completed`, verified SSE replay stream contained `data:` events.
- **Inference & artifacts:** Verified `/api/v1/models/{id}/predict` and downloads of `model.json` and `weights.npz`.
- **Restart persistence & graceful shutdown:** `docker stop --time 15` → `docker start` → verified experiment and model persisted and inference continued to succeed.

---

## 4. Documented Advisory Exceptions & Remaining Blockers

1. **Moderate ECharts advisory (`GHSA-fgmj-fm8m-jvvx`):** Explicitly documented in `.github/workflows/ci.yml` (`--audit-level=high` keeps unrelated high/critical checks enforced). Not applicable because `LinesChart` (plural) is never imported or bundled. Planned major upgrade to `echarts@6.1.0+`.
2. **GitHub Actions Node 20 deprecation notice:** Runners emit non-blocking annotations that `actions/checkout@v4`, `actions/setup-node@v4`, and `actions/setup-python@v5` are migrating to Node 24; upgrade to `@v5`/`@v6` when convenient.
3. **Private release candidate:** Repository remains private (`cgupta21/tensorix`) with no public release published yet.
