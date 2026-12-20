#!/usr/bin/env node
/**
 * Reproducible build recipe for `src/laceleaf/ui/assets/codemirror-text-view.js`.
 *
 * Installs exact pinned CodeMirror 6 packages + esbuild into a disposable temp
 * directory, bundles the minimal ESM surface used by `<laceleaf-text-view>`, and
 * removes the temp directory on exit.
 *
 * Usage:
 *   node scripts/build_codemirror_bundle.mjs
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGES = {
  "@codemirror/state": "6.7.6",
  "@codemirror/view": "6.44.3",
  "@codemirror/search": "6.7.3",
  "@codemirror/commands": "6.11.2",
};
const ESBUILD_VERSION = "0.28.2";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const OUT_FILE = path.join(REPO_ROOT, "src", "laceleaf", "ui", "assets", "codemirror-text-view.js");

const pkgSpecs = Object.entries(PACKAGES).map(([name, ver]) => `${name}@${ver}`);
const banner = [
  "/*!",
  " * CodeMirror 6 bundle for <laceleaf-text-view>.",
  " * Built with scripts/build_codemirror_bundle.mjs — do not edit by hand.",
  ` * Packages: ${pkgSpecs.join(", ")}`,
  " * License: MIT (see codemirror-LICENSE.txt)",
  " */",
].join("\n");

const entrySource = `export {
  Compartment,
  EditorState,
  RangeSetBuilder,
  StateEffect,
  StateField,
} from "@codemirror/state";
export {
  Decoration,
  EditorView,
  keymap,
} from "@codemirror/view";
export {
  openSearchPanel,
  search,
  searchKeymap,
} from "@codemirror/search";
export {
  defaultKeymap,
} from "@codemirror/commands";
`;

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "laceleaf-cm6-bundle-"));
try {
  const pkgJson = {
    name: "laceleaf-cm6-bundle-build",
    private: true,
    dependencies: PACKAGES,
    devDependencies: {
      esbuild: ESBUILD_VERSION,
    },
  };
  fs.writeFileSync(path.join(tmpDir, "package.json"), JSON.stringify(pkgJson, null, 2) + "\n");
  fs.writeFileSync(path.join(tmpDir, "entry.js"), entrySource);

  execFileSync("npm", ["install", "--no-audit", "--no-fund", "--silent"], {
    cwd: tmpDir,
    stdio: "inherit",
  });

  const esbuildBin = path.join(tmpDir, "node_modules", ".bin", "esbuild");
  execFileSync(
    esbuildBin,
    [
      path.join(tmpDir, "entry.js"),
      "--bundle",
      "--format=esm",
      "--minify",
      "--legal-comments=none",
      `--banner:js=${banner}`,
      `--outfile=${OUT_FILE}`,
    ],
    { cwd: tmpDir, stdio: "inherit" },
  );

  const stat = fs.statSync(OUT_FILE);
  console.log(`Wrote ${path.relative(REPO_ROOT, OUT_FILE)} (${stat.size} bytes)`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
