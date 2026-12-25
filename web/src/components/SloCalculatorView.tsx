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
  { label: string; tone: "ok" | "warn" | "danger"; summary: string }
> = {
  none_within_limit: {
    label: "COMPLIANT",
    tone: "ok",
    summary: "All tested concurrency levels satisfied active latency and error SLOs.",
  },
  prefill_queueing: {
    label: "PREFILL QUEUEING",
    tone: "warn",
    summary: "TTFT p95 breached while decode latency stayed in bounds and KV cache had headroom.",
  },
  decode_bandwidth: {
    label: "DECODE BANDWIDTH",
    tone: "warn",
    summary: "Per-token decode latency breached SLO while initial prefill TTFT stayed within budget.",
  },
  kv_cache_saturation: {
    label: "KV-CACHE SATURATION",
    tone: "danger",
    summary:
      "KV-cache fill crossed threshold (or triggered preemptions), capping sustainable concurrency.",
  },
  mixed_saturation: {
    label: "MIXED SATURATION",
    tone: "danger",
    summary:
      "Both TTFT and decode latency breached SLO simultaneously without confirmed KV exhaustion.",
  },
  error_spike: {
    label: "ERROR SPIKE",
    tone: "danger",
    summary: "Request error rate exceeded max allowed SLO threshold.",
  },
  unknown: {
    label: "UNCLASSIFIED",
    tone: "warn",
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
  const recordedSlo = dataset.sloResult;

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
      } else if (
        step.passed &&
        (!evalRes.firstFailing || step.concurrency < evalRes.firstFailing.concurrency)
      ) {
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
            label: "Curve",
            data: allPts,
            showLine: true,
            borderColor: "#52525b",
            borderWidth: 1.8,
            pointRadius: 0,
            tension: 0.12,
          },
          {
            label: "Passing",
            data: passPts,
            backgroundColor: "#e4e4e7",
            borderColor: "#09090b",
            borderWidth: 1.5,
            pointStyle: "circle",
            pointRadius: 5,
            pointHoverRadius: 7,
          },
          {
            label: evalRes.maxPassing
              ? evalRes.untestedGap
                ? `Knee C*≥${evalRes.maxPassing.concurrency}`
                : `Knee C*=${evalRes.maxPassing.concurrency}`
              : "Knee C*",
            data: kneePts,
            backgroundColor: "#ccff00",
            borderColor: "#09090b",
            borderWidth: 2,
            pointStyle: "circle",
            pointRadius: 8,
            pointHoverRadius: 10,
          },
          {
            label: "Failing",
            data: failPts,
            backgroundColor: "#f43f5e",
            borderColor: "#09090b",
            borderWidth: 1.5,
            pointStyle: "circle",
            pointRadius: 5.5,
            pointHoverRadius: 7.5,
          },
          {
            label: `SLO (${sloLineX}ms)`,
            data: [
              { x: sloLineX, y: 0 },
              { x: sloLineX, y: maxY },
            ],
            showLine: true,
            borderColor: "#ccff00",
            borderDash: [5, 5],
            borderWidth: 1.5,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 100 },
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
          tooltip: {
            backgroundColor: "#0e0e11",
            borderColor: "#3f3f46",
            borderWidth: 1,
            titleFont: { family: "JetBrains Mono, monospace" },
            bodyFont: { family: "JetBrains Mono, monospace" },
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw as { x: number; y: number; c?: number };
                if (raw.c !== undefined) {
                  return `C=${raw.c} · ${raw.y.toFixed(1)} tok/s @ ${raw.x.toFixed(1)}ms`;
                }
                return `${ctx.dataset.label}`;
              },
            },
          },
        },
        scales: {
          x: {
            title: {
              display: true,
              text: xLabel,
              color: "#9ca3af",
              font: { family: "JetBrains Mono, monospace", size: 11 },
            },
            ticks: { color: "#a1a1aa", font: { family: "JetBrains Mono, monospace", size: 11 } },
            grid: { color: "#1c1c21" },
            min: 0,
          },
          y: {
            title: {
              display: true,
              text: "Throughput (tok/s)",
              color: "#9ca3af",
              font: { family: "JetBrains Mono, monospace", size: 11 },
            },
            ticks: { color: "#a1a1aa", font: { family: "JetBrains Mono, monospace", size: 11 } },
            grid: { color: "#1c1c21" },
            min: 0,
          },
        },
      },
    };
  }, [evalRes, paretoAxis, decodeMetric, ttftSlo, decodeSlo]);

  return (
    <div className="stack-md">
      {/* Unified Verdict + Inline SLO Control Bar */}
      <section className="verdict-band">
        <div className="verdict-row">
          <div className="verdict-main">
            <div className={evalRes.maxPassing ? "hero-number mono" : "hero-number failed mono"}>
              {evalRes.maxPassing ? fmt(evalRes.maxPassing.summary.output_tok_per_s, 1) : "0.0"}
              <span className="hero-unit">
                {evalRes.maxPassing
                  ? evalRes.untestedGap
                    ? `tok/s @ C* ≥ ${evalRes.maxPassing.concurrency} (C=${evalRes.untestedGap[0]}–${evalRes.untestedGap[1]} untested)`
                    : `tok/s @ C* = ${evalRes.maxPassing.concurrency}`
                  : "tok/s (C=1 fails)"}
              </span>
            </div>

            <div className="verdict-stats mono">
              <span>
                <strong>{fmt(evalRes.maxPassing?.summary.req_per_s, 2)}</strong> req/s
              </span>
              <span>
                TTFT <strong>{fmt(evalRes.maxPassing?.summary.ttft_p95_ms, 1, "ms")}</strong>
              </span>
              <span>
                {decodeMetric.toUpperCase()}{" "}
                <strong>
                  {fmt(
                    decodeMetric === "tpot"
                      ? evalRes.maxPassing?.summary.tpot_p95_ms
                      : evalRes.maxPassing?.summary.itl_p95_ms,
                    1,
                    "ms",
                  )}
                </strong>
              </span>
              {recordedSlo && (
                <span title="Recorded inferbench find-slo CLI verdict (reading probes directly)">
                  CLI{" "}
                  <strong>
                    C*={recordedSlo.max_passing_concurrency ?? "none"}
                  </strong>
                </span>
              )}
            </div>
          </div>

          <div className="verdict-badges">
            <span className={`bottleneck-pill tone-${meta.tone}`}>
              {evalRes.diagnosis.primary_bottleneck}
            </span>
          </div>
        </div>

        <div className="slider-bar">
          <label className="slider-cell">
            <div className="slider-top mono">
              <span>TTFT p95 SLO</span>
              <strong>{ttftSlo} ms</strong>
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

          <label className="slider-cell">
            <div className="slider-top mono">
              <span>{decodeMetric === "tpot" ? "TPOT" : "ITL"} p95 SLO</span>
              <strong>{decodeSlo} ms</strong>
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

          <label className="slider-cell">
            <div className="slider-top mono">
              <span>KV Limit</span>
              <strong>{kvThresholdPct}%</strong>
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

          <div className="slider-cell">
            <div className="slider-top mono">
              <span>Decode / Err</span>
              <strong>
                {decodeMetric.toUpperCase()} · {maxErrPct}%
              </strong>
            </div>
            <div className="inline-controls">
              <button
                type="button"
                className={decodeMetric === "itl" ? "btn-seg active" : "btn-seg"}
                onClick={() => setDecodeMetric("itl")}
              >
                ITL
              </button>
              <button
                type="button"
                className={decodeMetric === "tpot" ? "btn-seg active" : "btn-seg"}
                onClick={() => setDecodeMetric("tpot")}
              >
                TPOT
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

          <div className="slider-cell">
            <div className="slider-top mono">
              <span>Presets</span>
            </div>
            <div className="inline-controls">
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
                250/35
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
                500/50
              </button>
              {recordedSlo && (
                <button
                  type="button"
                  className="btn-volt"
                  onClick={() => {
                    setTtftSlo(recordedSlo.targets.ttft_p95_ms ?? 250);
                    setDecodeSlo(recordedSlo.targets.itl_p95_ms ?? 35);
                    setMaxErrPct(recordedSlo.targets.max_error_rate * 100);
                    setDecodeMetric(recordedSlo.targets.decode_metric);
                    setKvThresholdPct(85);
                  }}
                >
                  CLI
                </button>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Main Above-the-Fold Workspace: Pareto Chart + Causal Diagnosis */}
      <div className="two-col">
        <section className="panel">
          <div className="panel-header">
            <div>
              <div className="section-kicker">PARETO FRONTIER</div>
              <h3>Throughput vs. Tail Latency</h3>
            </div>
            <div className="inline-controls">
              <button
                type="button"
                className={paretoAxis === "ttft" ? "btn-seg active" : "btn-seg"}
                onClick={() => setParetoAxis("ttft")}
              >
                TTFT p95
              </button>
              <button
                type="button"
                className={paretoAxis === "decode" ? "btn-seg active" : "btn-seg"}
                onClick={() => setParetoAxis("decode")}
              >
                {decodeMetric.toUpperCase()} p95
              </button>
            </div>
          </div>
          <ChartCanvas
            config={paretoConfig}
            height={300}
            ariaLabel="Throughput versus latency Pareto scatter plot"
          />
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <div className="section-kicker">CAUSAL EVIDENCE (ADR 0004)</div>
              <h3>{meta.label}</h3>
            </div>
            <div className="pill-row">
              {evalRes.diagnosis.contributing_factors.map((f) => (
                <span key={f} className="badge">
                  {f}
                </span>
              ))}
            </div>
          </div>
          <p className="muted" style={{ marginBottom: 10 }}>
            {meta.summary}
          </p>

          {evalRes.firstFailing ? (
            <dl className="evidence-list mono">
              <div>
                <dt>First Failing C_fail</dt>
                <dd>C = {evalRes.firstFailing.concurrency}</dd>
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
                <dt>KV Fill @ C_fail</dt>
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
            <p className="muted">
              Tighten the TTFT or decode slider above to locate a knee on this dataset.
            </p>
          )}

          {evalRes.diagnosis.telemetry_limitations.length > 0 && (
            <div className="callout warn" style={{ marginTop: 10 }}>
              <strong>Telemetry limitations:</strong>
              <ul>
                {evalRes.diagnosis.telemetry_limitations.map((lim) => (
                  <li key={lim}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      {/* Step Telemetry Matrix */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <div className="section-kicker">STEP TELEMETRY MATRIX</div>
            <h3>Per-Concurrency Evaluation</h3>
          </div>
          {dataset.summary && dataset.summary.warnings.length > 0 && (
            <span className="badge">{dataset.summary.warnings.length} warnings</span>
          )}
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>C</th>
                <th>N</th>
                <th>State</th>
                <th>TTFT p50</th>
                <th>TTFT p95</th>
                <th>ITL p95</th>
                <th>TPOT p95</th>
                <th>tok/s</th>
                <th>req/s</th>
                <th>KV Fill</th>
                <th>VRAM MiB</th>
              </tr>
            </thead>
            <tbody className="mono">
              {evalRes.steps.map((st) => {
                const s = st.summary;
                const isKnee = evalRes.maxPassing?.concurrency === st.concurrency;
                const kvPct =
                  s.peak_kv_cache_perc !== null ? s.peak_kv_cache_perc * 100 : null;
                const fillClass =
                  kvPct !== null && kvPct >= kvThresholdPct
                    ? "spark-fill hot"
                    : isKnee
                      ? "spark-fill knee"
                      : "spark-fill";
                return (
                  <tr key={st.concurrency} className={isKnee ? "row-knee" : ""}>
                    <td>C={st.concurrency}</td>
                    <td>{s.total_requests}</td>
                    <td>
                      {isKnee ? (
                        <span className="status-knee">KNEE C*</span>
                      ) : st.passed ? (
                        <span className="status-pass">PASS</span>
                      ) : (
                        <span className="status-fail">
                          FAIL ({st.violated_slos.join(", ")})
                        </span>
                      )}
                    </td>
                    <td>{fmt(s.ttft_p50_ms, 1, "ms")}</td>
                    <td>{fmt(s.ttft_p95_ms, 1, "ms")}</td>
                    <td>{fmt(s.itl_p95_ms, 1, "ms")}</td>
                    <td>{fmt(s.tpot_p95_ms, 1, "ms")}</td>
                    <td>{fmt(s.output_tok_per_s, 1)}</td>
                    <td>{fmt(s.req_per_s, 2)}</td>
                    <td>
                      {kvPct !== null ? (
                        <span className="spark-cell">
                          <span className="spark-track">
                            <span
                              className={fillClass}
                              style={{ width: `${Math.min(100, Math.max(2, kvPct))}%` }}
                            />
                          </span>
                          <span>{kvPct.toFixed(1)}%</span>
                        </span>
                      ) : (
                        "n/a"
                      )}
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
