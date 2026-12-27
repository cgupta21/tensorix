import { mkdirSync } from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

const API_TOKEN = process.env.TENSORIX_E2E_TOKEN ?? "e2e-local-secret-token";
const SHOTS_DIR = path.resolve(process.cwd(), "../docs/screenshots");

const WORKSPACES = [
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
] as const;

test.beforeAll(() => {
  mkdirSync(SHOTS_DIR, { recursive: true });
});

async function authenticate(page: import("@playwright/test").Page) {
  const nav = page.getByRole("navigation", { name: "Primary" });
  await nav.getByRole("button", { name: "Settings" }).click();
  await expect(page.getByText("Bearer Token (Memory Only)")).toBeVisible();
  await page.getByPlaceholder("Paste TENSORIX_API_TOKEN").fill(API_TOKEN);
  await page.getByRole("button", { name: "Set Token" }).click();
  await expect(page.getByText("auth_status=authenticated")).toBeVisible();
}

test("initial route transferred JS measurement", async ({ page, browserName }) => {
  const jsBytes: { url: string; size: number }[] = [];
  page.on("response", async (resp) => {
    const ct = resp.headers()["content-type"] ?? "";
    if (ct.includes("javascript") && resp.status() === 200) {
      const body = await resp.body().catch(() => Buffer.alloc(0));
      jsBytes.push({ url: path.basename(resp.url().split("?")[0]), size: body.length });
    }
  });
  await page.goto("/");
  await expect(page.getByText("TENSORIX Engine Control")).toBeVisible();
  const total = jsBytes.reduce((sum, item) => sum + item.size, 0);
  console.log(
    `[${browserName}] Initial route JS (${jsBytes.length} files): ${(total / 1024).toFixed(2)} kB`,
    jsBytes,
  );
  expect(total).toBeGreaterThan(0);
});

test("all 12 workspaces end-to-end against live backend", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText(/v0\.\d+\.\d+\.dev0/).first()).toBeVisible();

  await authenticate(page);
  const nav = page.getByRole("navigation", { name: "Primary" });

  // Model Builder
  await nav.getByRole("button", { name: "Model Builder" }).click();
  await page.getByRole("button", { name: "Validate Architecture" }).click();
  await expect(page.getByText("Parameters")).toBeVisible();
  await expect(page.getByText("81", { exact: true })).toBeVisible();

  // Dataset Manager
  await nav.getByRole("button", { name: "Dataset Manager" }).click();
  await expect(page.getByText("Synthetic Linear Regression")).toBeVisible();

  // Tensor Playground
  await nav.getByRole("button", { name: "Tensor Playground" }).click();
  await page.getByRole("button", { name: "Execute" }).click();
  await expect(page.getByText("19").first()).toBeVisible();

  // Autograd Graph
  await nav.getByRole("button", { name: "Autograd Graph" }).click();
  await page.getByRole("button", { name: "Compute Forward & Backward" }).click();
  await expect(page.getByText("y = t3 + b")).toBeVisible();

  // CNN Visualizer
  await nav.getByRole("button", { name: "CNN Visualizer" }).click();
  await page.getByRole("button", { name: "Inspect Feature Maps" }).click();
  await expect(page.getByText(/0:Conv2d/)).toBeVisible();

  // Optimizer Lab
  await nav.getByRole("button", { name: "Optimizer Lab" }).click();
  await page.getByRole("button", { name: "Run Real Comparison" }).click();
  await expect(page.getByText("SGD (mu=0.9)")).toBeVisible();
  await expect(page.getByRole("cell", { name: "AdamW" })).toBeVisible();

  // Training Lab — real subprocess training + SSE telemetry
  await nav.getByRole("button", { name: "Training Lab" }).click();
  await page.getByLabel("Epochs").fill("3");
  await page.getByRole("button", { name: "Start Training" }).click();
  await expect(page.getByText(/status=completed/)).toBeVisible({ timeout: 25_000 });

  // Experiments
  await nav.getByRole("button", { name: "Experiments" }).click();
  await expect(page.getByText("lab_regression").first()).toBeVisible();

  // Model Registry + live inference
  await nav.getByRole("button", { name: "Model Registry" }).click();
  await page.getByRole("button", { name: "Predict" }).first().click();
  await expect(page.getByText(/mdl_/).first()).toBeVisible();

  // Evaluation
  await nav.getByRole("button", { name: "Evaluation" }).click();
  const select = page.getByLabel("Saved Model");
  const optionVal = await select.locator("option").nth(1).getAttribute("value");
  if (optionVal) {
    await select.selectOption(optionVal);
    await page.getByRole("button", { name: "Evaluate Model" }).click();
    await expect(page.getByText("RMSE")).toBeVisible();
  }
});

test("responsive layouts and screenshots (desktop + mobile)", async ({
  page,
  browserName,
}) => {
  await page.goto("/");
  await authenticate(page);

  // Verify no horizontal overflow across required breakpoints
  for (const width of [320, 375, 768, 1024, 1440, 1920]) {
    await page.setViewportSize({ width, height: 900 });
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    );
    expect(overflow, `horizontal overflow at ${width}px`).toBe(false);
  }

  // Capture screenshots only on Chromium to avoid duplicate overwrites
  if (browserName !== "chromium") return;

  await page.setViewportSize({ width: 1440, height: 900 });
  const nav = page.getByRole("navigation", { name: "Primary" });
  for (const label of WORKSPACES) {
    await nav.getByRole("button", { name: label }).click();
    await page.waitForTimeout(250);
    const slug = label.toLowerCase().replace(/\s+/g, "-");
    await page.screenshot({
      path: path.join(SHOTS_DIR, `desktop-${slug}.png`),
      fullPage: false,
    });
  }

  await page.setViewportSize({ width: 375, height: 812 });
  for (const label of WORKSPACES) {
    await page.getByRole("button", { name: "Open navigation" }).click();
    await page
      .getByRole("navigation", { name: "Mobile" })
      .getByRole("button", { name: label })
      .click();
    await page.waitForTimeout(250);
    const slug = label.toLowerCase().replace(/\s+/g, "-");
    await page.screenshot({
      path: path.join(SHOTS_DIR, `mobile-${slug}.png`),
      fullPage: false,
    });
  }
});
