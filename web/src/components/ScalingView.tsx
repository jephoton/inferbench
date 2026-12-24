import { useMemo } from "react";
import type { ChartConfiguration } from "chart.js";
import type { LoadedDataset } from "../types";
import { extractPointsForEvaluation } from "../lib/sloEval";
import { ChartCanvas } from "./ChartCanvas";

interface ScalingViewProps {
  dataset: LoadedDataset;
}

export function ScalingView({ dataset }: ScalingViewProps) {
  const points = useMemo(
    () => extractPointsForEvaluation(dataset.summary, dataset.sloResult),
    [dataset],
  );

  const labels = points.map((p) => `C=${p.concurrency}`);

  const latencyConfig: ChartConfiguration = useMemo(
    () => ({
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "TTFT p95 (ms)",
            data: points.map((p) => p.ttft_p95_ms),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.15)",
            tension: 0.2,
            borderWidth: 2.5,
          },
          {
            label: "TTFT p50 (ms)",
            data: points.map((p) => p.ttft_p50_ms),
            borderColor: "#818cf8",
            borderDash: [5, 4],
            tension: 0.2,
            borderWidth: 2,
          },
          {
            label: "ITL p95 (ms)",
            data: points.map((p) => p.itl_p95_ms),
            borderColor: "#fbbf24",
            tension: 0.2,
            borderWidth: 2.5,
          },
          {
            label: "TPOT p95 (ms)",
            data: points.map((p) => p.tpot_p95_ms),
            borderColor: "#34d399",
            borderDash: [4, 4],
            tension: 0.2,
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#cbd5e1", boxWidth: 12 } },
        },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148, 163, 184, 0.1)" } },
          y: {
            title: { display: true, text: "Latency (ms)", color: "#94a3b8" },
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.1)" },
            min: 0,
          },
        },
      },
    }),
    [labels, points],
  );

  const hasKv = points.some((p) => p.peak_kv_cache_perc !== null);

  const throughputKvConfig: ChartConfiguration = useMemo(
    () => ({
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            type: "bar" as const,
            label: "Output Throughput (tok/s)",
            data: points.map((p) => p.output_tok_per_s),
            backgroundColor: "rgba(52, 211, 153, 0.65)",
            borderColor: "#34d399",
            borderWidth: 1,
            yAxisID: "y",
          },
          ...(hasKv
            ? [
                {
                  type: "line" as const,
                  label: "Peak KV-Cache Usage (%)",
                  data: points.map((p) =>
                    p.peak_kv_cache_perc !== null ? p.peak_kv_cache_perc * 100 : null,
                  ),
                  borderColor: "#fb7185",
                  backgroundColor: "#fb7185",
                  borderWidth: 2.5,
                  tension: 0.2,
                  yAxisID: "y1",
                },
              ]
            : []),
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#cbd5e1", boxWidth: 12 } },
        },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148, 163, 184, 0.1)" } },
          y: {
            position: "left",
            title: { display: true, text: "Throughput (tok/s)", color: "#34d399" },
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.1)" },
            min: 0,
          },
          ...(hasKv
            ? {
                y1: {
                  position: "right" as const,
                  title: { display: true, text: "Peak KV-Cache (%)", color: "#fb7185" },
                  ticks: { color: "#fb7185" },
                  grid: { drawOnChartArea: false },
                  min: 0,
                  max: 100,
                },
              }
            : {}),
        },
      },
    }),
    [labels, points, hasKv],
  );

  const vramPeak = Math.max(0, ...points.map((p) => p.peak_vram_used_mib ?? 0));

  return (
    <div className="stack-lg">
      <div className="two-col">
        <section className="card">
          <h3>Latency Scaling (TTFT, ITL, TPOT)</h3>
          <p className="muted">
            Prefill (TTFT) grows with concurrent prompts; decode (ITL/TPOT) stays flat until memory
            bandwidth or KV pressure hits.
          </p>
          <ChartCanvas
            config={latencyConfig}
            height={340}
            ariaLabel="Latency scaling across concurrency levels"
          />
        </section>

        <section className="card">
          <h3>Throughput &amp; KV-Cache Pressure</h3>
          <p className="muted">
            {hasKv
              ? `Peak host VRAM: ${vramPeak > 0 ? `${vramPeak} MiB` : "n/a"} (flat pre-allocated pool); KV% tracks true memory fill.`
              : `Peak host VRAM: ${vramPeak > 0 ? `${vramPeak} MiB` : "n/a"}. Backend does not expose KV-cache fill percentage.`}
          </p>
          <ChartCanvas
            config={throughputKvConfig}
            height={340}
            ariaLabel="Throughput and KV cache percentage versus concurrency"
          />
        </section>
      </div>
    </div>
  );
}
