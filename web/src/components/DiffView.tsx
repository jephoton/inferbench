import { useMemo, useState } from "react";
import type { ChartConfiguration } from "chart.js";
import type { LoadedDataset } from "../types";
import { computeRunDiff, extractPointsForEvaluation } from "../lib/sloEval";
import { ChartCanvas } from "./ChartCanvas";

interface DiffViewProps {
  datasets: LoadedDataset[];
}

function fmtDelta(delta: number | null, pct: number | null, suffix = ""): string {
  if (delta === null) return "n/a";
  const sign = delta >= 0 ? "+" : "";
  if (pct === null) return `${sign}${delta.toFixed(1)}${suffix}`;
  const pctSign = pct >= 0 ? "+" : "";
  return `${sign}${delta.toFixed(1)}${suffix} (${pctSign}${pct.toFixed(1)}%)`;
}

export function DiffView({ datasets }: DiffViewProps) {
  const defaultA =
    datasets.find((d) => d.entry.id === "vllm-3b-bf16-sweep")?.entry.id ??
    datasets[0]?.entry.id ??
    "";
  const defaultB =
    datasets.find((d) => d.entry.id === "llamacpp-3b-f16-sweep")?.entry.id ??
    datasets[1]?.entry.id ??
    defaultA;

  const [idA, setIdA] = useState<string>(defaultA);
  const [idB, setIdB] = useState<string>(defaultB);

  const dsA = datasets.find((d) => d.entry.id === idA) ?? datasets[0];
  const dsB = datasets.find((d) => d.entry.id === idB) ?? datasets[1] ?? datasets[0];

  const seriesA = useMemo(
    () => (dsA ? extractPointsForEvaluation(dsA.summary, dsA.sloResult) : []),
    [dsA],
  );
  const seriesB = useMemo(
    () => (dsB ? extractPointsForEvaluation(dsB.summary, dsB.sloResult) : []),
    [dsB],
  );

  const diff = useMemo(
    () =>
      computeRunDiff(
        seriesA,
        seriesB,
        dsA?.summary?.manifest.workload ?? null,
        dsB?.summary?.manifest.workload ?? null,
      ),
    [seriesA, seriesB, dsA, dsB],
  );

  const tagA = `Run A (${dsA?.entry.backend ?? "A"} · ${dsA?.entry.precision ?? ""})`;
  const tagB = `Run B (${dsB?.entry.backend ?? "B"} · ${dsB?.entry.precision ?? ""})`;

  const tokChartConfig: ChartConfiguration = useMemo(
    () => ({
      type: "bar",
      data: {
        labels: diff.rows.map((r) => `C=${r.concurrency}`),
        datasets: [
          {
            label: tagA,
            data: diff.rows.map((r) => r.tokSA),
            backgroundColor: "rgba(250, 250, 250, 0.22)",
            borderColor: "#fafafa",
            borderWidth: 1.5,
          },
          {
            label: tagB,
            data: diff.rows.map((r) => r.tokSB),
            backgroundColor: "rgba(204, 255, 0, 0.28)",
            borderColor: "#ccff00",
            borderWidth: 1.5,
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
              text: "Throughput (tok/s)",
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
    [diff, tagA, tagB],
  );

  const ttftChartConfig: ChartConfiguration = useMemo(
    () => ({
      type: "line",
      data: {
        labels: diff.rows.map((r) => `C=${r.concurrency}`),
        datasets: [
          {
            label: `${tagA} TTFT p95`,
            data: diff.rows.map((r) => r.ttftP95A),
            borderColor: "#fafafa",
            backgroundColor: "#fafafa",
            pointStyle: "circle",
            pointRadius: 4,
            borderWidth: 2,
            tension: 0.15,
          },
          {
            label: `${tagB} TTFT p95`,
            data: diff.rows.map((r) => r.ttftP95B),
            borderColor: "#ccff00",
            backgroundColor: "#ccff00",
            pointStyle: "circle",
            pointRadius: 4,
            borderWidth: 2,
            tension: 0.15,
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
              text: "TTFT p95 (ms)",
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
    [diff, tagA, tagB],
  );

  return (
    <div className="stack-lg">
      <section className="panel">
        <div className="panel-header">
          <div>
            <div className="section-kicker">01 / SIDE-BY-SIDE DIFF (B MINUS A)</div>
            <h2>Cross-Engine &amp; Cross-Precision Comparison</h2>
            <p className="muted">
              Negative latency deltas = Run B faster; positive tok/s deltas = Run B higher
              throughput.
            </p>
          </div>
          <div className="pill-row">
            <button
              type="button"
              className="btn-ghost"
              onClick={() => {
                setIdA("vllm-3b-bf16-sweep");
                setIdB("llamacpp-3b-f16-sweep");
              }}
            >
              vLLM vs. llama.cpp (3B)
            </button>
            <button
              type="button"
              className="btn-volt"
              onClick={() => {
                setIdA("vllm-3b-bf16-sweep");
                setIdB("vllm-7b-fp8-sweep");
              }}
            >
              3B BF16 vs. 7B FP8
            </button>
          </div>
        </div>

        <div className="diff-selectors">
          <label>
            <span>Baseline (Run A)</span>
            <select value={idA} onChange={(e) => setIdA(e.target.value)}>
              {datasets.map((d) => (
                <option key={d.entry.id} value={d.entry.id}>
                  {d.entry.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Comparison (Run B)</span>
            <select value={idB} onChange={(e) => setIdB(e.target.value)}>
              {datasets.map((d) => (
                <option key={d.entry.id} value={d.entry.id}>
                  {d.entry.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        {diff.warnings.length > 0 && (
          <div className="callout warn" style={{ marginTop: 12 }}>
            <strong>Workload mismatch warnings:</strong>
            <ul>
              {diff.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <div className="two-col equal">
        <section className="panel">
          <div className="panel-header">
            <div>
              <div className="section-kicker">02 / THROUGHPUT DELTA</div>
              <h3>Output tok/s Comparison</h3>
            </div>
          </div>
          <ChartCanvas config={tokChartConfig} height={300} ariaLabel="Throughput diff chart" />
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <div className="section-kicker">03 / TAIL LATENCY DELTA</div>
              <h3>TTFT p95 Comparison</h3>
            </div>
          </div>
          <ChartCanvas config={ttftChartConfig} height={300} ariaLabel="TTFT p95 diff chart" />
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <div>
            <div className="section-kicker">04 / DELTA TABLE (B − A)</div>
            <h3>Overlapping Concurrency Levels</h3>
          </div>
        </div>
        {diff.rows.length === 0 ? (
          <p className="muted">No overlapping concurrency levels between Run A and Run B.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>C</th>
                  <th>TTFT p50 Δ</th>
                  <th>TTFT p95 Δ</th>
                  <th>ITL p95 Δ</th>
                  <th>tok/s Δ</th>
                  <th>KV% Peak Δ</th>
                </tr>
              </thead>
              <tbody className="mono">
                {diff.rows.map((r) => (
                  <tr key={r.concurrency}>
                    <td>C={r.concurrency}</td>
                    <td className={(r.ttftP50Delta ?? 0) <= 0 ? "delta-good" : "delta-bad"}>
                      {fmtDelta(r.ttftP50Delta, r.ttftP50DeltaPct, "ms")}
                    </td>
                    <td className={(r.ttftP95Delta ?? 0) <= 0 ? "delta-good" : "delta-bad"}>
                      {fmtDelta(r.ttftP95Delta, r.ttftP95DeltaPct, "ms")}
                    </td>
                    <td className={(r.itlP95Delta ?? 0) <= 0 ? "delta-good" : "delta-bad"}>
                      {fmtDelta(r.itlP95Delta, r.itlP95DeltaPct, "ms")}
                    </td>
                    <td className={(r.tokSDelta ?? 0) >= 0 ? "delta-good" : "delta-bad"}>
                      {fmtDelta(r.tokSDelta, r.tokSDeltaPct)}
                    </td>
                    <td>
                      {r.kvPeakDeltaPp !== null
                        ? `${r.kvPeakDeltaPp >= 0 ? "+" : ""}${r.kvPeakDeltaPp.toFixed(2)}pp`
                        : "n/a"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
