import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";

globalThis.fetch = vi.fn().mockResolvedValue({
  ok: true,
  json: async () => ({
    status: "ok",
    version: "0.10.0.dev0",
    device: "cpu",
    numpy_version: "2.5.5",
    allowed_layers: ["Linear", "ReLU"],
    max_concurrent_jobs: 1,
  }),
}) as unknown as typeof fetch;

describe("TENSORIX Neural Intelligence Laboratory", () => {
  it("renders all 12 workspaces in navigation and switches views", async () => {
    render(<App />);
    expect(screen.getByText("TENSORIX Engine Control")).toBeInTheDocument();
    const nav = within(screen.getByRole("navigation", { name: "Primary" }));

    const labels = [
      "Overview",
      "Model Builder",
      "Dataset Manager",
      "Training Lab",
      "Evaluation",
      "Autograd Graph",
      "Tensor Playground",
      "CNN Visualizer",
      "Optimizer Lab",
      "Experiments",
      "Model Registry",
      "Settings",
    ];
    for (const label of labels) {
      expect(nav.getByRole("button", { name: label })).toBeInTheDocument();
    }

    fireEvent.click(nav.getByRole("button", { name: "Settings" }));
    expect(await screen.findByText("Bearer Token (Memory Only)")).toBeInTheDocument();
  });

  it("keeps bearer tokens strictly in memory without localStorage", async () => {
    render(<App />);
    const nav = within(screen.getByRole("navigation", { name: "Primary" }));
    fireEvent.click(nav.getByRole("button", { name: "Settings" }));
    const input = await screen.findByPlaceholderText("Paste TENSORIX_API_TOKEN");
    fireEvent.change(input, { target: { value: "ephemeral-token" } });
    fireEvent.click(screen.getByRole("button", { name: "Set Token" }));
    expect(screen.getByText("auth_status=authenticated")).toBeInTheDocument();
    expect(window.localStorage?.length ?? 0).toBe(0);
  });
});
