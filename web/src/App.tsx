import { lazy, Suspense, useState } from "react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Box,
  Cpu,
  Database,
  FlaskConical,
  GitBranch,
  Grid3x3,
  Home,
  Layers,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  Sliders,
  X,
} from "lucide-react";
import { apiRequest, type HealthResponse } from "./api/client";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { OverviewPage } from "./pages/OverviewPage";

const ModelBuilderPage = lazy(() =>
  import("./pages/ModelBuilderPage").then((m) => ({ default: m.ModelBuilderPage })),
);
const DatasetManagerPage = lazy(() =>
  import("./pages/DatasetManagerPage").then((m) => ({ default: m.DatasetManagerPage })),
);
const TrainingLabPage = lazy(() =>
  import("./pages/TrainingLabPage").then((m) => ({ default: m.TrainingLabPage })),
);
const EvaluationPage = lazy(() =>
  import("./pages/EvaluationPage").then((m) => ({ default: m.EvaluationPage })),
);
const AutogradVisualizerPage = lazy(() =>
  import("./pages/AutogradVisualizerPage").then((m) => ({
    default: m.AutogradVisualizerPage,
  })),
);
const TensorPlaygroundPage = lazy(() =>
  import("./pages/TensorPlaygroundPage").then((m) => ({
    default: m.TensorPlaygroundPage,
  })),
);
const CNNVisualizerPage = lazy(() =>
  import("./pages/CNNVisualizerPage").then((m) => ({ default: m.CNNVisualizerPage })),
);
const OptimizerLabPage = lazy(() =>
  import("./pages/OptimizerLabPage").then((m) => ({ default: m.OptimizerLabPage })),
);
const ExperimentManagerPage = lazy(() =>
  import("./pages/ExperimentManagerPage").then((m) => ({
    default: m.ExperimentManagerPage,
  })),
);
const ModelRegistryPage = lazy(() =>
  import("./pages/ModelRegistryPage").then((m) => ({ default: m.ModelRegistryPage })),
);
const SettingsPage = lazy(() =>
  import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage })),
);

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: Home },
  { id: "builder", label: "Model Builder", icon: Layers },
  { id: "datasets", label: "Dataset Manager", icon: Database },
  { id: "training", label: "Training Lab", icon: FlaskConical },
  { id: "evaluation", label: "Evaluation", icon: BarChart3 },
  { id: "autograd", label: "Autograd Graph", icon: GitBranch },
  { id: "tensors", label: "Tensor Playground", icon: Box },
  { id: "cnn", label: "CNN Visualizer", icon: Grid3x3 },
  { id: "optimizers", label: "Optimizer Lab", icon: Sliders },
  { id: "experiments", label: "Experiments", icon: Activity },
  { id: "models", label: "Model Registry", icon: Cpu },
  { id: "settings", label: "Settings", icon: Settings },
] as const;

const queryClient = new QueryClient();

function PageFallback() {
  return (
    <div className="lab-card flex items-center gap-3 text-sm text-muted">
      <span className="neural-pulse h-2.5 w-2.5 rounded-full bg-accent" />
      Loading workspace...
    </div>
  );
}

function AppShell() {
  const [active, setActive] = useState<string>("overview");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const { isAuthenticated } = useAuth();

  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => apiRequest<HealthResponse>("/api/v1/health", ""),
    retry: 1,
    refetchInterval: 15000,
  });

  function renderPage() {
    switch (active) {
      case "builder":
        return <ModelBuilderPage />;
      case "datasets":
        return <DatasetManagerPage />;
      case "training":
        return <TrainingLabPage />;
      case "evaluation":
        return <EvaluationPage />;
      case "autograd":
        return <AutogradVisualizerPage />;
      case "tensors":
        return <TensorPlaygroundPage />;
      case "cnn":
        return <CNNVisualizerPage />;
      case "optimizers":
        return <OptimizerLabPage />;
      case "experiments":
        return <ExperimentManagerPage />;
      case "models":
        return <ModelRegistryPage />;
      case "settings":
        return <SettingsPage />;
      default:
        return <OverviewPage onNavigate={setActive} />;
    }
  }

  return (
    <div className="flex min-h-screen overflow-x-hidden bg-canvas text-ink">
      <aside
        className={`hidden shrink-0 flex-col border-r border-border bg-surface transition-all md:flex ${
          collapsed ? "w-16" : "w-60"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-border px-3">
          {!collapsed && (
            <div className="flex items-center gap-2">
              <span className="neural-pulse h-2.5 w-2.5 rounded-full bg-primary" />
              <span className="font-mono text-sm font-semibold tracking-wider text-ink">
                TENSORIX
              </span>
            </div>
          )}
          <button
            aria-label="Toggle sidebar"
            className="rounded p-1.5 text-muted hover:bg-elevated hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            onClick={() => setCollapsed((v) => !v)}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
        </div>
        <nav aria-label="Primary" className="flex-1 space-y-1 p-2">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = active === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActive(item.id)}
                className={`flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-sm transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
                  isActive
                    ? "bg-primary/20 font-medium text-ink ring-1 ring-primary/40"
                    : "text-muted hover:bg-elevated hover:text-ink"
                }`}
                title={collapsed ? item.label : undefined}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/60"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex w-64 max-w-[85vw] flex-col border-r border-border bg-surface p-3">
            <div className="mb-3 flex items-center justify-between">
              <span className="font-mono text-sm font-semibold tracking-wider">
                TENSORIX
              </span>
              <button
                aria-label="Close navigation"
                onClick={() => setMobileOpen(false)}
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <nav aria-label="Mobile" className="space-y-1 overflow-y-auto">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActive(item.id);
                      setMobileOpen(false);
                    }}
                    className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm ${
                      active === item.id
                        ? "bg-primary/20 text-ink"
                        : "text-muted hover:bg-elevated"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between border-b border-border bg-surface px-3 md:px-4">
          <div className="flex min-w-0 items-center gap-2">
            <button
              aria-label="Open navigation"
              className="rounded p-1.5 text-muted hover:bg-elevated md:hidden"
              onClick={() => setMobileOpen(true)}
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="truncate font-mono text-xs uppercase tracking-widest text-muted">
              {NAV_ITEMS.find((n) => n.id === active)?.label}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-3 font-mono text-[11px] sm:text-xs">
            <span className={health.data ? "text-accent" : "text-red-400"}>
              {health.data ? `CPU • v${health.data.version}` : "API offline"}
            </span>
            <span className={isAuthenticated ? "text-primary" : "text-muted"}>
              {isAuthenticated ? "AUTH: OK" : "AUTH: NONE"}
            </span>
          </div>
        </header>
        <main className="min-w-0 flex-1 overflow-auto p-3 sm:p-4 md:p-6">
          <Suspense fallback={<PageFallback />}>{renderPage()}</Suspense>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <AppShell />
      </AuthProvider>
    </QueryClientProvider>
  );
}
