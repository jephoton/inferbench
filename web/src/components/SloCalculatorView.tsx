import { useMemo, useState } from "react";
import type { ChartConfiguration } from "chart.js";
import type { DecodeMetric, LoadedDataset, SloTargets } from "../types";
import { evaluateSeriesAgainstSlo, extractPointsForEvaluation } from "../lib/sloEval";
import { ChartCanvas } from "./ChartCanvas";

interface SloCalculatorViewProps {
  dataset: LoadedDataset;
}

const BOTTLENECK_META: Record<
  string,
  { label: string; tone: "ok" | "warn" | "danger" | "info"; summary: string }
> = {
  none_within_limit: {
    label: "None within tested limit",
    tone: "ok",
    summary: "Every tested concurrency level stayed within all active latency and error SLOs.",
  },
  prefill_queueing: {
    label: "Prefill Queueing / Compute Contention",
    tone: "warn",
    summary: "TTFT p95 breached while decode latency stayed in bounds and KV cache had headroom.",
  },
  decode_bandwidth: {
    label: "Decode Memory Bandwidth / Stall",
    tone: "warn",
    summary: "Per-token decode latency breached SLO while initial prefill TTFT stayed within budget.",
  },
  kv_cache_saturation: {
    label: "KV-Cache Saturation",
    tone: "danger",
    summary: "KV-cache fill crossed threshold (or triggered preemptions), capping sustainable concurrency.",
  },
  mixed_saturation: {
    label: "Mixed Prefill + Decode Saturation",
    tone: "danger",
    summary: "Both TTFT and decode latency breached SLO simultaneously without confirmed KV exhaustion.",
  },
  error_spike: {
    label: "Error / Timeout Spike",
    tone: "danger",
    summary: "Request error rate exceeded max allowed SLO threshold.",
  },
  unknown: {
    label: "Unclassified",
    tone: "info",
    summary: "SLO breached without matching a specific telemetry rule.",
  },
};

function fmt(val: number | null | undefined, digits = 1, suffix = ""): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "n/a";
  return `${val.toFixed(digits)}${suffix}`;
}

export function SloCalculatorView({ dataset }: SloCalculatorViewProps) {
  const points = useMemo(
    () => extractPointsForEvaluation(dataset.summary, dataset.sloResult),
    [dataset],
  );

  const defaults = useMemo(() => {
    const rec = dataset.sloResult?.targets;
    const maxTtft = Math.max(
      600,
      ...points.map((p) => Math.ceil((p.ttft_p95_ms ?? 0) * 1.25)),
    );
    const maxItl = Math.max(
      100,
      ...points.map((p) => Math.ceil((p.itl_p95_ms ?? 0) * 1.25)),
    );
    return {
      ttft: rec?.ttft_p95_ms ?? (maxTtft > 1200 ? 2500 : 250),
      itl: rec?.itl_p95_ms ?? (maxItl > 120 ? 150 : 35),
      errPct: (rec?.max_error_rate ?? 0) * 100,
      decodeMetric: (rec?.decode_metric ?? "itl") as DecodeMetric,
      sliderMaxTtft: Math.max(500, Math.ceil(maxTtft / 50) * 50),
      sliderMaxItl: Math.max(80, Math.ceil(maxItl / 10) * 10),
    };
  }, [dataset, points]);

  const [ttftSlo, setTtftSlo] = useState<number>(defaults.ttft);
  const [decodeSlo, setDecodeSlo] = useState<number>(defaults.itl);
  const [maxErrPct, setMaxErrPct] = useState<number>(defaults.errPct);
  const [decodeMetric, setDecodeMetric] = useState<DecodeMetric>(defaults.decodeMetric);
  const [kvThresholdPct, setKvThresholdPct] = useState<number>(85);
  const [paretoAxis, setParetoAxis] = useState<"ttft" | "decode">("ttft");

  const targets: SloTargets = useMemo(
    () => ({
      ttft_p95_ms: ttftSlo,
      itl_p95_ms: decodeSlo,
      max_error_rate: maxErrPct / 100,
      decode_metric: decodeMetric,
    }),
    [ttftSlo, decodeSlo, maxErrPct, decodeMetric],
  );

  const evalRes = useMemo(
    () => evaluateSeriesAgainstSlo(points, targets, kvThresholdPct / 100),
    [points, targets, kvThresholdPct],
  );

  const meta = BOTTLENECK_META[evalRes.diagnosis.primary_bottleneck] ?? BOTTLENECK_META.unknown;

  const paretoConfig: ChartConfiguration = useMemo(() => {
    const passPts: Array<{ x: number; y: number; c: number }> = [];
    const kneePts: Array<{ x: number; y: number; c: number }> = [];
    const failPts: Array<{ x: number; y: number; c: number }> = [];
    const allPts: Array<{ x: number; y: number; c: number }> = [];

    for (const step of evalRes.steps) {
      const s = step.summary;
      const xVal =
        paretoAxis === "ttft"
          ? s.ttft_p95_ms
          : decodeMetric === "tpot"
            ? s.tpot_p95_ms
            : s.itl_p95_ms;
      const yVal = s.output_tok_per_s;
      if (xVal === null || yVal === null) continue;
      const pt = { x: xVal, y: yVal, c: step.concurrency };
      allPts.push(pt);
      if (evalRes.maxPassing && step.concurrency === evalRes.maxPassing.concurrency) {
        kneePts.push(pt);
      } else if (step.passed && (!evalRes.firstFailing || step.concurrency < evalRes.firstFailing.concurrency)) {
        passPts.push(pt);
      } else {
        failPts.push(pt);
      }
    }

    const sloLineX = paretoAxis === "ttft" ? ttftSlo : decodeSlo;
    const maxY = Math.max(100, ...allPts.map((p) => p.y)) * 1.12;
    const xLabel =
      paretoAxis === "ttft"
        ? "TTFT p95 (ms)"
        : decodeMetric === "tpot"
          ? "TPOT p95 (ms)"
          : "ITL p95 (ms)";

    return {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Trajectory",
            data: allPts,
            showLine: true,
            borderColor: "rgba(148, 163, 184, 0.35)",
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.15,
          },
          {
            label: "SLO Passing",
            data: passPts,
            backgroundColor: "#34d399",
            borderColor: "#065f46",
            pointRadius: 6,
            pointHoverRadius: 8,
          },
          {
            label: evalRes.maxPassing ? `Knee C* = ${evalRes.maxPassing.concurrency}` : "Knee C*",
            data: kneePts,
            backgroundColor: "#fbbf24",
            borderColor: "#fef3c7",
            borderWidth: 2,
            pointStyle: "star",
            pointRadius: 11,
            pointHoverRadius: 13,
          },
          {
            label: "SLO Failing",
            data: failPts,
            backgroundColor: "#fb7185",
            borderColor: "#881337",
            pointRadius: 6,
            pointHoverRadius: 8,
          },
          {
            label: `Active SLO (${sloLineX}ms)`,
            data: [
              { x: sloLineX, y: 0 },
              { x: sloLineX, y: maxY },
            ],
            showLine: true,
            borderColor: "#38bdf8",
            borderDash: [6, 6],
            borderWidth: 2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 120 },
        plugins: {
          legend: {
            labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 12 } },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw as { x: number; y: number; c?: number };
                if (raw.c !== undefined) {
                  return `C=${raw.c}: ${raw.y.toFixed(1)} tok/s @ ${raw.x.toFixed(1)}ms`;
                }
                return `${ctx.dataset.label}`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: xLabel, color: "#94a3b8" },
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.1)" },
            min: 0,
          },
          y: {
            title: { display: true, text: "Output Throughput (tok/s)", color: "#94a3b8" },
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.1)" },
            min: 0,
          },
        },
      },
    };
  }, [evalRes, paretoAxis, decodeMetric, ttftSlo, decodeSlo]);

  const recordedSlo = dataset.sloResult;

  return (
    <div className="stack-lg">
      <section className="card">
        <div className="card-header">
          <div>
            <h2>Interactive SLO Calculator</h2>
            <p className="muted">
              Drag thresholds to recompute max compliant concurrency <code>C*</code> and causal
              bottleneck diagnosis live (ADR 0004 rule tree).
            </p>
          </div>
          <div className="pill-row">
            <button
              type="button"
              className="btn-ghost"
              onClick={() => {
                setTtftSlo(250);
                setDecodeSlo(35);
                setMaxErrPct(0);
                setDecodeMetric("itl");
              }}
            >
              Strict Chat (250 / 35ms)
            </button>
            <button
              type="button"
              className="btn-ghost"
              onClick={() => {
                setTtftSlo(500);
                setDecodeSlo(50);
                setMaxErrPct(0);
                setDecodeMetric("itl");
              }}
            >
              Balanced (500 / 50ms)
            </button>
            {recordedSlo && (
              <button
                type="button"
                className="btn-accent"
                onClick={() => {
                  setTtftSlo(recordedSlo.targets.ttft_p95_ms ?? 250);
                  setDecodeSlo(recordedSlo.targets.itl_p95_ms ?? 35);
                  setMaxErrPct(recordedSlo.targets.max_error_rate * 100);
                  setDecodeMetric(recordedSlo.targets.decode_metric);
                  setKvThresholdPct(85);
                }}
              >
                Reset to CLI SLOs
              </button>
            )}
          </div>
        </div>

        <div className="slider-grid">
          <label className="slider-field">
            <div className="slider-top">
              <span>TTFT p95 SLO</span>
              <strong className="mono">{ttftSlo} ms</strong>
            </div>
            <input
              type="range"
              min={50}
              max={defaults.sliderMaxTtft}
              step={10}
              value={ttftSlo}
              onChange={(e) => setTtftSlo(Number(e.target.value))}
            />
          </label>

          <label className="slider-field">
            <div className="slider-top">
              <span>{decodeMetric === "tpot" ? "TPOT" : "ITL"} p95 SLO</span>
              <strong className="mono">{decodeSlo} ms</strong>
            </div>
            <input
              type="range"
              min={15}
              max={defaults.sliderMaxItl}
              step={1}
              value={decodeSlo}
              onChange={(e) => setDecodeSlo(Number(e.target.value))}
            />
          </label>

          <label className="slider-field">
            <div className="slider-top">
              <span>KV Saturation Rule</span>
              <strong className="mono">{kvThresholdPct}%</strong>
            </div>
            <input
              type="range"
              min={50}
              max={95}
              step={5}
              value={kvThresholdPct}
              onChange={(e) => setKvThresholdPct(Number(e.target.value))}
            />
          </label>

          <div className="slider-field">
            <div className="slider-top">
              <span>Decode Metric &amp; Max Error</span>
              <strong className="mono">
                {decodeMetric.toUpperCase()} · {maxErrPct}%
              </strong>
            </div>
            <div className="inline-controls">
              <button
                type="button"
                className={decodeMetric === "itl" ? "btn-seg active" : "btn-seg"}
                onClick={() => setDecodeMetric("itl")}
              >
                ITL p95
              </button>
              <button
                type="button"
                className={decodeMetric === "tpot" ? "btn-seg active" : "btn-seg"}
                onClick={() => setDecodeMetric("tpot")}
              >
                TPOT p95
              </button>
              <select
                aria-label="Max Error Rate"
                value={maxErrPct}
                onChange={(e) => setMaxErrPct(Number(e.target.value))}
              >
                <option value={0}>0% err</option>
                <option value={1}>1% err</option>
                <option value={5}>5% err</option>
              </select>
            </div>
          </div>
        </div>
      </section>

      <section className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Max Compliant Concurrency (C*)</span>
          <strong className="kpi-value mono">
            {evalRes.maxPassing ? `C = ${evalRes.maxPassing.concurrency}` : "None (C=1 fails)"}
          </strong>
          <span className="kpi-sub">
            {evalRes.firstFailing
              ? `First failing step: C = ${evalRes.firstFailing.concurrency}`
              : "All tested levels pass"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Peak Compliant Throughput</span>
          <strong className="kpi-value mono">
            {evalRes.maxPassing
              ? `${fmt(evalRes.maxPassing.summary.output_tok_per_s, 1)} tok/s`
              : "0.0 tok/s"}
          </strong>
          <span className="kpi-sub">
            {evalRes.maxPassing
              ? `${fmt(evalRes.maxPassing.summary.req_per_s, 2)} req/s at C*`
              : "Loosen SLOs to find capacity"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Latency at C*</span>
          <strong className="kpi-value mono">
            {evalRes.maxPassing
              ? `${fmt(evalRes.maxPassing.summary.ttft_p95_ms, 1, "ms")} / ${fmt(
                  decodeMetric === "tpot"
                    ? evalRes.maxPassing.summary.tpot_p95_ms
                    : evalRes.maxPassing.summary.itl_p95_ms,
                  1,
                  "ms",
                )}`
              : "n/a"}
          </strong>
          <span className="kpi-sub">
            TTFT p95 / {decodeMetric.toUpperCase()} p95
          </span>
        </div>

        <div className={`kpi-card tone-${meta.tone}`}>
          <span className="kpi-label">Diagnosed Bottleneck</span>
          <strong className="kpi-value mono">{evalRes.diagnosis.primary_bottleneck}</strong>
          <span className="kpi-sub">{meta.label}</span>
        </div>
      </section>

      {recordedSlo && (
        <div className="callout info">
          <strong>Recorded CLI Verdict ({recordedSlo.run_id}):</strong>{" "}
          <code>C* = {recordedSlo.max_passing_concurrency ?? "none"}</code>,{" "}
          <code>C_fail = {recordedSlo.first_failing_concurrency ?? "none"}</code>,{" "}
          <code>{fmt(recordedSlo.peak_passing_tok_per_s, 1)} tok/s</code>, bottleneck{" "}
          <code>{recordedSlo.diagnosis.primary_bottleneck}</code> at CLI SLOs (TTFT{" "}
          {recordedSlo.targets.ttft_p95_ms}ms / {recordedSlo.targets.decode_metric.toUpperCase()}{" "}
          {recordedSlo.targets.itl_p95_ms}ms). Reading <code>slo_result.json</code>{" "}
          <code>probes</code> directly to avoid pooled retry blending.
        </div>
      )}

      <div className="two-col">
        <section className="card">
          <div className="card-header">
            <div>
              <h3>Throughput vs. Latency Pareto Frontier</h3>
              <p className="muted">Gold star marks maximum SLO-compliant concurrency C*.</p>
            </div>
            <div className="inline-controls">
              <button
                type="button"
                className={paretoAxis === "ttft" ? "btn-seg active" : "btn-seg"}
                onClick={() => setParetoAxis("ttft")}
              >
                X: TTFT p95
              </button>
              <button
                type="button"
                className={paretoAxis === "decode" ? "btn-seg active" : "btn-seg"}
                onClick={() => setParetoAxis("decode")}
              >
                X: {decodeMetric.toUpperCase()} p95
              </button>
            </div>
          </div>
          <ChartCanvas
            config={paretoConfig}
            height={330}
            ariaLabel="Throughput versus latency Pareto scatter plot"
          />
        </section>

        <section className="card">
          <h3>Bottleneck Evidence</h3>
          <p className="muted">{meta.summary}</p>
          {evalRes.diagnosis.contributing_factors.length > 0 && (
            <div className="pill-row" style={{ marginBottom: 12 }}>
              {evalRes.diagnosis.contributing_factors.map((f) => (
                <span key={f} className="badge">
                  {f}
                </span>
              ))}
            </div>
          )}

          {evalRes.firstFailing ? (
            <dl className="evidence-list mono">
              <div>
                <dt>Failing C_fail</dt>
                <dd>{evalRes.firstFailing.concurrency}</dd>
              </div>
              <div>
                <dt>Violated SLOs</dt>
                <dd>{evalRes.firstFailing.violated_slos.join(", ")}</dd>
              </div>
              <div>
                <dt>TTFT p95 @ C_fail</dt>
                <dd>{fmt(evalRes.firstFailing.summary.ttft_p95_ms, 1, " ms")}</dd>
              </div>
              <div>
                <dt>{decodeMetric.toUpperCase()} p95 @ C_fail</dt>
                <dd>
                  {fmt(
                    decodeMetric === "tpot"
                      ? evalRes.firstFailing.summary.tpot_p95_ms
                      : evalRes.firstFailing.summary.itl_p95_ms,
                    1,
                    " ms",
                  )}
                </dd>
              </div>
              <div>
                <dt>KV% Peak @ C_fail</dt>
                <dd>
                  {evalRes.firstFailing.summary.peak_kv_cache_perc !== null
                    ? `${(evalRes.firstFailing.summary.peak_kv_cache_perc * 100).toFixed(2)}%`
                    : "unavailable"}
                </dd>
              </div>
              <div>
                <dt>Waiting Peak / Preempts</dt>
                <dd>
                  {fmt(evalRes.firstFailing.summary.peak_waiting_requests, 0)} /{" "}
                  {fmt(evalRes.firstFailing.summary.preemptions_delta, 0)}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="muted" style={{ marginTop: 12 }}>
              Tighten the TTFT or decode slider above to locate a knee on this dataset.
            </p>
          )}

          {evalRes.diagnosis.telemetry_limitations.length > 0 && (
            <div className="callout warn" style={{ marginTop: 14 }}>
              <strong>Telemetry limitations (graceful degradation):</strong>
              <ul>
                {evalRes.diagnosis.telemetry_limitations.map((lim) => (
                  <li key={lim}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      <section className="card">
        <h3>Per-Concurrency SLO Evaluation</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>C</th>
                <th>N</th>
                <th>Status</th>
                <th>TTFT p50</th>
                <th>TTFT p95</th>
                <th>ITL p95</th>
                <th>TPOT p95</th>
                <th>tok/s</th>
                <th>req/s</th>
                <th>KV% Peak</th>
                <th>VRAM MiB</th>
              </tr>
            </thead>
            <tbody className="mono">
              {evalRes.steps.map((st) => {
                const s = st.summary;
                const isKnee = evalRes.maxPassing?.concurrency === st.concurrency;
                return (
                  <tr key={st.concurrency} className={isKnee ? "row-knee" : ""}>
                    <td>
                      {st.concurrency} {isKnee ? "★" : ""}
                    </td>
                    <td>{s.total_requests}</td>
                    <td>
                      <span className={st.passed ? "status-pass" : "status-fail"}>
                        {st.passed ? "PASS" : `FAIL (${st.violated_slos.join(", ")})`}
                      </span>
                    </td>
                    <td>{fmt(s.ttft_p50_ms, 1, "ms")}</td>
                    <td>{fmt(s.ttft_p95_ms, 1, "ms")}</td>
                    <td>{fmt(s.itl_p95_ms, 1, "ms")}</td>
                    <td>{fmt(s.tpot_p95_ms, 1, "ms")}</td>
                    <td>{fmt(s.output_tok_per_s, 1)}</td>
                    <td>{fmt(s.req_per_s, 2)}</td>
                    <td>
                      {s.peak_kv_cache_perc !== null
                        ? `${(s.peak_kv_cache_perc * 100).toFixed(2)}%`
                        : "n/a"}
                    </td>
                    <td>{s.peak_vram_used_mib ?? "n/a"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
