# TENSORIX Frontend Architecture (`web/`)

- **Stack:** React 18, TypeScript (strict), Vite 5, Tailwind CSS, Radix UI, React Flow (`@xyflow/react`), Apache ECharts (`echarts`), TanStack Query, TanStack Table, Lucide React.
- **Fonts:** Locally hosted via `@fontsource/ibm-plex-sans` and `@fontsource/jetbrains-mono` (no external CDN font requests).
- **Proxy:** Vite dev server proxies `/api/*` same-origin to `http://127.0.0.1:8000`.
- **Auth:** Bearer token lives strictly in React memory (`AuthContext`); never stored in `localStorage`, URLs, or logs.
- **SSE:** Authenticated streaming `fetch` in `src/api/client.ts` supporting `Last-Event-ID` replay and `AbortController` cleanup.
- **12 Workspaces:** Overview, Model Builder, Dataset Manager, Training Lab, Evaluation, Autograd Graph, Tensor Playground, CNN Visualizer, Optimizer Lab, Experiments, Model Registry, and Settings.
