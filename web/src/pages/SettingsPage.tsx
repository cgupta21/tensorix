import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ShieldCheck } from "lucide-react";
import { apiRequest, type HealthResponse } from "../api/client";
import { useAuth } from "../context/AuthContext";

export function SettingsPage() {
  const { token, setToken, clearToken, isAuthenticated } = useAuth();
  const [draft, setDraft] = useState(token);
  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => apiRequest<HealthResponse>("/api/v1/health", ""),
  });

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Settings</h1>
        <p className="text-sm text-muted">
          Local backend connection and in-memory bearer authentication.
        </p>
      </div>
      <div className="lab-card space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <ShieldCheck className="h-4 w-4 text-accent" /> Bearer Token (Memory Only)
        </div>
        <p className="text-xs text-muted">
          Tokens are stored strictly in React memory and are never persisted to
          localStorage, URLs, or logs.
        </p>
        <div className="flex flex-wrap gap-2">
          <input
            type="password"
            className="lab-input max-w-md font-mono"
            placeholder="Paste TENSORIX_API_TOKEN"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
          />
          <button className="lab-btn-primary" onClick={() => setToken(draft)}>
            Set Token
          </button>
          <button
            className="lab-btn-secondary"
            onClick={() => {
              setDraft("");
              clearToken();
            }}
          >
            Clear
          </button>
        </div>
        <p className="font-mono text-xs text-accent">
          auth_status={isAuthenticated ? "authenticated" : "unauthenticated"}
        </p>
      </div>
      <div className="lab-card font-mono text-xs">
        <p className="mb-2 text-sm font-sans font-semibold text-ink">
          Engine Capabilities
        </p>
        <pre className="overflow-auto text-muted">
          {health.data
            ? JSON.stringify(health.data, null, 2)
            : "Backend unreachable on loopback."}
        </pre>
      </div>
    </div>
  );
}
