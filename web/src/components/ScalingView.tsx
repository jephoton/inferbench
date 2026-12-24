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
            borderColor: "#fafafa",
            backgroundColor: "#fafafa",
            pointStyle: "circle",
            pointRadius: 4,
            tension: 0.15,
            borderWidth: 2,
          },
          {
            label: "TTFT p50 (ms)",
            data: points.map((p) => p.ttft_p50_ms),
            borderColor: "#71717a",
            backgroundColor: "#71717a",
            borderDash: [4, 4],
            pointStyle: "circle",
            pointRadius: 3.5,
            tension: 0.15,
            borderWidth: 1.8,
          },
          {
            label: "ITL p95 (ms)",
            data: points.map((p) => p.itl_p95_ms),
            borderColor: "#ccff00",
            backgroundColor: "#ccff00",
            pointStyle: "circle",
            pointRadius: 4,
            tension: 0.15,
            borderWidth: 2,
          },
          {
            label: "TPOT p95 (ms)",
            data: points.map((p) => p.tpot_p95_ms),
            borderColor: "#a1a1aa",
            backgroundColor: "#a1a1aa",
            borderDash: [3, 3],
            pointStyle: "circle",
            pointRadius: 3,
            tension: 0.15,
            borderWidth: 1.6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: {
              color: "#a1a1aa",
              usePointStyle: true,
              pointStyle: "circle",
              boxWidth: 8,
              font: { family: "JetBrains Mono, monospace", size: 11 },
            },
          },
        },
        scales: {
          x: {
            ticks: { color: "#a1a1aa", font: { family: "JetBrains Mono, monospace", size: 11 } },
            grid: { color: "#1c1c21" },
          },
          y: {
            title: {
              display: true,
              text: "Latency (ms)",
              color: "#71717a",
              font: { family: "JetBrains Mono, monospace", size: 11 },
            },
            ticks: { color: "#a1a1aa", font: { family: "JetBrains Mono, monospace", size: 11 } },
            grid: { color: "#1c1c21" },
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
            label: "Throughput (tok/s)",
            data: points.map((p) => p.output_tok_per_s),
            backgroundColor: "rgba(204, 255, 0, 0.25)",
            borderColor: "#ccff00",
            borderWidth: 1.5,
            yAxisID: "y",
          },
          ...(hasKv
            ? [
                {
                  type: "line" as const,
                  label: "Peak KV-Cache (%)",
                  data: points.map((p) =>
                    p.peak_kv_cache_perc !== null ? p.peak_kv_cache_perc * 100 : null,
                  ),
                  borderColor: "#f43f5e",
                  backgroundColor: "#f43f5e",
                  pointStyle: "circle",
                  pointRadius: 4,
                  borderWidth: 2,
                  tension: 0.15,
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
          legend: {
            labels: {
              color: "#a1a1aa",
              usePointStyle: true,
              pointStyle: "circle",
              boxWidth: 8,
              font: { family: "JetBrains Mono, monospace", size: 11 },
            },
          },
        },
        scales: {
          x: {
            ticks: { color: "#a1a1aa", font: { family: "JetBrains Mono, monospace", size: 11 } },
            grid: { color: "#1c1c21" },
          },
          y: {
            position: "left",
            title: {
              display: true,
              text: "Throughput (tok/s)",
              color: "#ccff00",
              font: { family: "JetBrains Mono, monospace", size: 11 },
            },
            ticks: { color: "#a1a1aa", font: { family: "JetBrains Mono, monospace", size: 11 } },
            grid: { color: "#1c1c21" },
            min: 0,
          },
          ...(hasKv
            ? {
                y1: {
                  position: "right" as const,
                  title: {
                    display: true,
                    text: "KV-Cache Peak (%)",
                    color: "#f43f5e",
                    font: { family: "JetBrains Mono, monospace", size: 11 },
                  },
                  ticks: {
                    color: "#f43f5e",
                    font: { family: "JetBrains Mono, monospace", size: 11 },
                  },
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
    <div className="two-col equal">
      <section className="panel">
        <div className="panel-header">
          <div>
            <div className="section-kicker">01 / LATENCY SCALING</div>
            <h3>TTFT, ITL &amp; TPOT vs. Concurrency</h3>
            <p className="muted">
              Prefill (TTFT) scales with concurrent prompts; decode (ITL/TPOT) stays flat until
              bandwidth or KV saturation hits.
            </p>
          </div>
        </div>
        <ChartCanvas
          config={latencyConfig}
          height={340}
          ariaLabel="Latency scaling across concurrency levels"
        />
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <div className="section-kicker">02 / MEMORY &amp; THROUGHPUT</div>
            <h3>Output tok/s &amp; KV-Cache Pressure</h3>
            <p className="muted">
              {hasKv
                ? `Host VRAM peak: ${vramPeak > 0 ? `${vramPeak} MiB` : "n/a"} (pre-allocated); KV% tracks live pool pressure.`
                : `Host VRAM peak: ${vramPeak > 0 ? `${vramPeak} MiB` : "n/a"}. Backend does not expose KV-cache fill percentage.`}
            </p>
          </div>
        </div>
        <ChartCanvas
          config={throughputKvConfig}
          height={340}
          ariaLabel="Throughput and KV cache percentage versus concurrency"
        />
      </section>
    </div>
  );
}
