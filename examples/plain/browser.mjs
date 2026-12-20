// Playwright and Chrome for the check scripts. LACELEAF_PLAYWRIGHT names a node_modules directory that holds
// playwright-core; LACELEAF_CHROME names a Chrome or chrome-headless-shell executable.
import { createRequire } from "node:module";
import os from "node:os";

const modules = process.env.LACELEAF_PLAYWRIGHT || new URL("../../node_modules/", import.meta.url).pathname;
// createRequire resolves from a file path, so a directory needs its trailing slash.
export const { chromium } = createRequire(modules.endsWith("/") ? modules : modules + "/")("playwright-core");
export const executablePath = process.env.LACELEAF_CHROME
  || `${os.homedir()}/.cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell`;

export const launch = (options = {}) => chromium.launch({ executablePath, ...options });
