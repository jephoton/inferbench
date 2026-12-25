import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const BENCHMARKS_SRC = path.resolve(__dirname, "..", "benchmarks");

/**
 * Keeps repo-root `benchmarks/` as the single source of truth:
 * - Serves `/benchmarks/*` from `../benchmarks` during `vite dev`
 * - Copies `../benchmarks` into `dist/benchmarks` during `vite build`
 */
function benchmarksBundlePlugin(): Plugin {
  return {
    name: "inferbench-benchmarks-bundle",
    configureServer(server) {
      server.middlewares.use("/benchmarks", (req, res, next) => {
        const cleanUrl = (req.url || "/").split("?")[0];
        const target = path.resolve(BENCHMARKS_SRC, `.${cleanUrl}`);
        if (!target.startsWith(BENCHMARKS_SRC) || !fs.existsSync(target) || fs.statSync(target).isDirectory()) {
          next();
          return;
        }
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        fs.createReadStream(target).pipe(res);
      });
    },
    closeBundle() {
      const distBench = path.resolve(__dirname, "dist", "benchmarks");
      if (fs.existsSync(BENCHMARKS_SRC)) {
        fs.cpSync(BENCHMARKS_SRC, distBench, { recursive: true });
      }
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [react(), benchmarksBundlePlugin()],
});
