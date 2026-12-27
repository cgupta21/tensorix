# TENSORIX Phase 10B Report — Browser Acceptance

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.10.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Environment & Browser Reuse

- Installed `@playwright/test`, `eslint`, `@eslint/js`, `typescript-eslint`, `eslint-plugin-react-hooks`, and `eslint-plugin-react-refresh` in `web/`.
- **Reused existing cached binaries** in `%LOCALAPPDATA%\ms-playwright` with **zero browser downloads**:
  - Chromium: `chromium-1259/chrome-win64/chrome.exe`
  - Firefox: `firefox-1586/firefox/firefox.exe`
  - WebKit: `webkit-2405/Playwright.exe`
- Configured `web/eslint.config.js` and `web/playwright.config.ts` with bounded timeouts (`60s` test, `12s` expect, `workers: 1`).
- Live E2E runner: `web/e2e/run_e2e.py` spawning isolated Uvicorn (`127.0.0.1:8000`, temp storage dir, ephemeral token) + Vite (`127.0.0.1:5173`).

---

## 2. Playwright Acceptance Results

Command: `python web/e2e/run_e2e.py` (no mocked backend responses)

| Browser | Initial Route JS | All 12 Workspaces E2E | Responsive (320–1920px) | Result |
| --- | --- | --- | --- | --- |
| **Chromium** | PASS (`661ms`) | PASS (`3.5s`) | PASS (`8.3s`, +24 screenshots) | **3/3 PASS** |
| **Firefox** | PASS (`1.7s`) | PASS (`4.7s`) | PASS (`967ms`) | **3/3 PASS** |
| **WebKit** | PASS (`418ms`) | PASS (`4.1s`) | PASS (`647ms`) | **3/3 PASS** |

**Total:** **9 passed (27.5s)** across all three browser engines.

---

## 3. All 12 Workspaces Verified Against Live Backend

1. **Overview** — live engine version (`v0.10.0.dev0`), device, counts, auth banner.
2. **Model Builder** — interactive React Flow graph + live validation (`81` params).
3. **Dataset Manager** — lists & inspects built-in datasets (`Synthetic Linear Regression`).
4. **Training Lab** — real subprocess training (`3` epochs), live SSE telemetry, `status=completed`.
5. **Evaluation** — real saved-model evaluation returning `RMSE`.
6. **Autograd Graph** — live forward & backward graph (`y = t3 + b`).
7. **Tensor Playground** — live `matmul` returning `19`.
8. **CNN Visualizer** — live `Conv2d` kernels & `0:Conv2d` feature maps.
9. **Optimizer Lab** — real 5-optimizer comparison (`SGD (mu=0.9)`, `AdamW`, etc.).
10. **Experiments** — persisted SQLite experiment visible (`lab_regression`).
11. **Model Registry** — saved `mdl_*` artifact + live inference (`Predict`).
12. **Settings** — in-memory bearer token authentication (`auth_status=authenticated`).

---

## 4. Transferred JavaScript Measurements

- **Production build (`vite build`, gzipped initial route):**
  - `index-*.js`: `24.19 kB` (`7.05 kB` gzip)
  - `vendor-react-*.js`: `180.72 kB` (`56.87 kB` gzip)
  - `index-*.css`: `64.78 kB` (`21.37 kB` gzip)
  - Lazy chunks: `vendor-echarts` (`526.46 kB` / `176.26 kB` gzip), per-page chunks `2.17–5.11 kB` (TanStack Table page `51.58 kB`).
- **Unminified Vite dev server transfer (Playwright E2E):** `2,786.19 kB` across 18 ESM dev modules (expected in dev mode; unminified React/Lucide/TanStack dev bundles).

---

## 5. Screenshots Captured (`docs/screenshots/`)

24 screenshots captured on Chromium at desktop (`1440×900`) and mobile (`375×812`):
- `desktop-{overview,model-builder,dataset-manager,training-lab,evaluation,autograd-graph,tensor-playground,cnn-visualizer,optimizer-lab,experiments,model-registry,settings}.png`
- `mobile-{overview,model-builder,dataset-manager,training-lab,evaluation,autograd-graph,tensor-playground,cnn-visualizer,optimizer-lab,experiments,model-registry,settings}.png`

---

## 6. Quality Gate Summary

| Check | Result |
| --- | --- |
| `npm --prefix web run lint` | PASS — `0 errors` (1 React Compiler advisory warning on TanStack Table) |
| `npm --prefix web run typecheck` | PASS — `0 errors` |
| `npm --prefix web test` | PASS — `2 passed` (Vitest) |
| `npm --prefix web run build` | PASS — clean build, 0 circular chunk warnings |
| `python web/e2e/run_e2e.py` | PASS — **9/9 passed** (Chromium, Firefox, WebKit) |

---

## 7. Remaining Blockers

- None for TENSORIX v0.10.0.dev0 browser acceptance.
- Real MNIST held-out evaluation remains pending manual placement of local IDX files under `datasets/mnist/`.
- No commits, pushes, deployments, or remote repositories created.
