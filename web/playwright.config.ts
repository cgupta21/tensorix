import { existsSync } from "node:fs";
import path from "node:path";
import { defineConfig, devices } from "@playwright/test";

const cacheRoot =
  process.env.LOCALAPPDATA != null
    ? path.join(process.env.LOCALAPPDATA, "ms-playwright")
    : "";

function cachedExe(relPath: string): string | undefined {
  if (process.env.CI || !cacheRoot) return undefined;
  const full = path.join(cacheRoot, relPath);
  return existsSync(full) ? full : undefined;
}

const chromiumExe = cachedExe(
  "chromium-1259/chrome-win64/chrome.exe",
);
const firefoxExe = cachedExe("firefox-1586/firefox/firefox.exe");
const webkitExe = cachedExe("webkit-2405/Playwright.exe");

export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  expect: { timeout: 12_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "off",
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: chromiumExe ? { executablePath: chromiumExe } : undefined,
      },
    },
    {
      name: "firefox",
      use: {
        ...devices["Desktop Firefox"],
        launchOptions: firefoxExe ? { executablePath: firefoxExe } : undefined,
      },
    },
    {
      name: "webkit",
      use: {
        ...devices["Desktop Safari"],
        launchOptions: webkitExe ? { executablePath: webkitExe } : undefined,
      },
    },
  ],
});
