import type {
  BottleneckDiagnosis,
  ConcurrencySummary,
  LoadedDataset,
  SloSearchResult,
  SloStepEvaluation,
  SloTargets,
  SummaryReport,
  WorkloadConfig,
} from "../types";

export interface SeriesEvaluationResult {
  steps: SloStepEvaluation[];
  maxPassing: SloStepEvaluation | null;
  firstFailing: SloStepEvaluation | null;
  untestedGap: [number, number] | null;
  diagnosis: BottleneckDiagnosis;
}

export interface DiffRow {
  concurrency: number;
  ttftP50A: number | null;
  ttftP50B: number | null;
  ttftP50Delta: number | null;
  ttftP50DeltaPct: number | null;
  ttftP95A: number | null;
  ttftP95B: number | null;
  ttftP95Delta: number | null;
  ttftP95DeltaPct: number | null;
  itlP95A: number | null;
  itlP95B: number | null;
  itlP95Delta: number | null;
  itlP95DeltaPct: number | null;
  tokSA: number | null;
  tokSB: number | null;
  tokSDelta: number | null;
  tokSDeltaPct: number | null;
  kvPeakA: number | null;
  kvPeakB: number | null;
  kvPeakDeltaPp: number | null;
}

export interface RunDiffResult {
  rows: DiffRow[];
  onlyInA: number[];
  onlyInB: number[];
  warnings: string[];
}

function decodeValueAndLabel(
  summary: ConcurrencySummary,
  targets: SloTargets,
): [number | null, string] {
  if (targets.decode_metric === "tpot") {
    return [summary.tpot_p95_ms, "tpot_p95_ms"];
  }
  return [summary.itl_p95_ms, "itl_p95_ms"];
}

export function evaluateStep(
  summary: ConcurrencySummary,
  targets: SloTargets,
  probeIndex = 1,
): SloStepEvaluation {
  if (summary.total_requests <= 0) {
    return {
      concurrency: summary.concurrency,
      probe_index: probeIndex,
      passed: false,
      violated_slos: ["no_requests"],
      error_rate: 1.0,
      summary,
    };
  }

  const violated: string[] = [];
  const errorRate = summary.failed_requests / summary.total_requests;
  if (errorRate > targets.max_error_rate) {
    violated.push("error_rate");
  }
  if (targets.ttft_p95_ms !== null) {
    if (summary.ttft_p95_ms === null || summary.ttft_p95_ms > targets.ttft_p95_ms) {
      violated.push("ttft_p95_ms");
    }
  }
  if (targets.itl_p95_ms !== null) {
    const [decodeVal, decodeLabel] = decodeValueAndLabel(summary, targets);
    if (decodeVal === null || decodeVal > targets.itl_p95_ms) {
      violated.push(decodeLabel);
    }
  }

  return {
    concurrency: summary.concurrency,
    probe_index: probeIndex,
    passed: violated.length === 0,
    violated_slos: violated,
    error_rate: errorRate,
    summary,
  };
}

export function classifyBottleneck(
  failingStep: SloStepEvaluation | null,
  baselineStep: SloStepEvaluation | null,
  targets: SloTargets,
  kvSaturationThreshold = 0.85,
): BottleneckDiagnosis {
  if (failingStep === null) {
    return {
      primary_bottleneck: "none_within_limit",
      contributing_factors: [],
      evidence: {
        baseline_concurrency: baselineStep?.concurrency ?? null,
      },
      telemetry_limitations: [],
    };
  }

  const s = failingStep.summary;
  const [decodeVal, decodeLabel] = decodeValueAndLabel(s, targets);

  const limitations: string[] = [];
  if (s.peak_kv_cache_perc === null || s.peak_kv_cache_perc === undefined) {
    limitations.push(
      "kv_cache_usage_perc unavailable (cannot confirm or rule out KV-cache fill level)",
    );
  }
  if (s.preemptions_delta === null || s.preemptions_delta === undefined) {
    limitations.push(
      "preemptions_total unavailable (cannot confirm or rule out KV-cache preemptions)",
    );
  }
  if (s.peak_waiting_requests === null || s.peak_waiting_requests === undefined) {
    limitations.push(
      "num_requests_waiting unavailable (queue depth inferred from client TTFT only)",
    );
  }

  const errorTriggered = failingStep.violated_slos.includes("error_rate");
  const kvPreempted =
    s.preemptions_delta !== null &&
    s.preemptions_delta !== undefined &&
    s.preemptions_delta > 0;
  const kvHigh =
    s.peak_kv_cache_perc !== null &&
    s.peak_kv_cache_perc !== undefined &&
    s.peak_kv_cache_perc >= kvSaturationThreshold;
  const kvSaturated = kvPreempted || kvHigh;
  const ttftViolated = failingStep.violated_slos.includes("ttft_p95_ms");
  const decodeViolated = failingStep.violated_slos.includes(decodeLabel);
  const waitingDetected =
    s.peak_waiting_requests !== null &&
    s.peak_waiting_requests !== undefined &&
    s.peak_waiting_requests > 0;

  const factors: string[] = [];
  if (errorTriggered) factors.push("error_spike");
  if (kvSaturated) factors.push("kv_cache_saturation");
  if (ttftViolated || waitingDetected) factors.push("prefill_queueing");
  if (decodeViolated) factors.push("decode_bandwidth");

  let primary = "unknown";
  if (errorTriggered) {
    primary = "error_spike";
  } else if (kvSaturated) {
    primary = "kv_cache_saturation";
  } else if (ttftViolated && !decodeViolated) {
    primary = "prefill_queueing";
  } else if (decodeViolated && !ttftViolated) {
    primary = "decode_bandwidth";
  } else if (ttftViolated && decodeViolated) {
    primary = "mixed_saturation";
  }

  const evidence: Record<string, unknown> = {
    failing_concurrency: failingStep.concurrency,
    baseline_concurrency: baselineStep?.concurrency ?? null,
    violated_slos: [...failingStep.violated_slos],
    error_rate: failingStep.error_rate,
    ttft_p95_ms: s.ttft_p95_ms,
    decode_metric: decodeLabel,
    decode_p95_ms: decodeVal,
    peak_kv_cache_perc: s.peak_kv_cache_perc,
    kv_saturation_threshold: kvSaturationThreshold,
    preemptions_delta: s.preemptions_delta ?? null,
    peak_waiting_requests: s.peak_waiting_requests ?? null,
    batched_chunk_requests: s.batched_chunk_requests,
  };

  if (baselineStep !== null) {
    const baseS = baselineStep.summary;
    const [baseDecode] = decodeValueAndLabel(baseS, targets);
    if (baseS.ttft_p95_ms && s.ttft_p95_ms !== null && baseS.ttft_p95_ms > 0) {
      evidence.ttft_p95_ratio_vs_baseline = s.ttft_p95_ms / baseS.ttft_p95_ms;
    }
    if (baseDecode && decodeVal !== null && baseDecode > 0) {
      evidence.decode_p95_ratio_vs_baseline = decodeVal / baseDecode;
    }
  }

  return {
    primary_bottleneck: primary,
    contributing_factors: factors,
    evidence,
    telemetry_limitations: limitations,
  };
}

/**
 * Extracts one clean ConcurrencySummary per concurrency level sorted ascending.
 * For slo_result.json runs, reads `probes` directly (keeping the final confirmation
 * probe per concurrency C so retried spikes are not blended as in pooled summary.json).
 */
export function extractPointsForEvaluation(
  summary: SummaryReport | null,
  sloResult: SloSearchResult | null,
): ConcurrencySummary[] {
  if (sloResult && sloResult.probes.length > 0) {
    const latestByC = new Map<number, ConcurrencySummary>();
    for (const probe of sloResult.probes) {
      latestByC.set(probe.concurrency, probe.summary);
    }
    return [...latestByC.values()].sort((a, b) => a.concurrency - b.concurrency);
  }
  if (summary && summary.summaries.length > 0) {
    return [...summary.summaries].sort((a, b) => a.concurrency - b.concurrency);
  }
  return [];
}

export function evaluateSeriesAgainstSlo(
  points: ConcurrencySummary[],
  targets: SloTargets,
  kvSaturationThreshold = 0.85,
): SeriesEvaluationResult {
  const ordered = [...points].sort((a, b) => a.concurrency - b.concurrency);
  const steps = ordered.map((s, idx) => evaluateStep(s, targets, idx + 1));

  let maxPassing: SloStepEvaluation | null = null;
  let firstFailing: SloStepEvaluation | null = null;

  for (const step of steps) {
    if (firstFailing === null) {
      if (step.passed) {
        maxPassing = step;
      } else {
        firstFailing = step;
      }
    }
  }

  const untestedGap: [number, number] | null =
    maxPassing !== null &&
    firstFailing !== null &&
    firstFailing.concurrency - maxPassing.concurrency > 1
      ? [maxPassing.concurrency + 1, firstFailing.concurrency - 1]
      : null;

  const diagnosis = classifyBottleneck(
    firstFailing,
    maxPassing,
    targets,
    kvSaturationThreshold,
  );

  return { steps, maxPassing, firstFailing, untestedGap, diagnosis };
}

function deltaPair(a: number | null, b: number | null): [number | null, number | null] {
  if (a === null || b === null) return [null, null];
  const d = b - a;
  const pct = a !== 0 ? (d / a) * 100 : null;
  return [d, pct];
}

export function computeRunDiff(
  seriesA: ConcurrencySummary[],
  seriesB: ConcurrencySummary[],
  workloadA?: WorkloadConfig | null,
  workloadB?: WorkloadConfig | null,
): RunDiffResult {
  const mapA = new Map(seriesA.map((s) => [s.concurrency, s]));
  const mapB = new Map(seriesB.map((s) => [s.concurrency, s]));

  const common = [...mapA.keys()].filter((c) => mapB.has(c)).sort((a, b) => a - b);
  const onlyInA = [...mapA.keys()].filter((c) => !mapB.has(c)).sort((a, b) => a - b);
  const onlyInB = [...mapB.keys()].filter((c) => !mapA.has(c)).sort((a, b) => a - b);

  const rows: DiffRow[] = common.map((c) => {
    const a = mapA.get(c)!;
    const b = mapB.get(c)!;
    const [ttftP50Delta, ttftP50DeltaPct] = deltaPair(a.ttft_p50_ms, b.ttft_p50_ms);
    const [ttftP95Delta, ttftP95DeltaPct] = deltaPair(a.ttft_p95_ms, b.ttft_p95_ms);
    const [itlP95Delta, itlP95DeltaPct] = deltaPair(a.itl_p95_ms, b.itl_p95_ms);
    const [tokSDelta, tokSDeltaPct] = deltaPair(a.output_tok_per_s, b.output_tok_per_s);
    const kvPeakDeltaPp =
      a.peak_kv_cache_perc !== null && b.peak_kv_cache_perc !== null
        ? (b.peak_kv_cache_perc - a.peak_kv_cache_perc) * 100
        : null;
    return {
      concurrency: c,
      ttftP50A: a.ttft_p50_ms,
      ttftP50B: b.ttft_p50_ms,
      ttftP50Delta,
      ttftP50DeltaPct,
      ttftP95A: a.ttft_p95_ms,
      ttftP95B: b.ttft_p95_ms,
      ttftP95Delta,
      ttftP95DeltaPct,
      itlP95A: a.itl_p95_ms,
      itlP95B: b.itl_p95_ms,
      itlP95Delta,
      itlP95DeltaPct,
      tokSA: a.output_tok_per_s,
      tokSB: b.output_tok_per_s,
      tokSDelta,
      tokSDeltaPct,
      kvPeakA: a.peak_kv_cache_perc,
      kvPeakB: b.peak_kv_cache_perc,
      kvPeakDeltaPp,
    };
  });

  const warnings: string[] = [];
  if (workloadA && workloadB) {
    const fields: Array<keyof WorkloadConfig> = [
      "prompt_words",
      "max_tokens",
      "ignore_eos",
      "seed",
    ];
    for (const f of fields) {
      if (workloadA[f] !== workloadB[f]) {
        warnings.push(
          `Workload mismatch on ${f}: Run A=${String(workloadA[f])} vs. Run B=${String(workloadB[f])}`,
        );
      }
    }
  }

  return { rows, onlyInA, onlyInB, warnings };
}

export const SUPPORTED_SCHEMA_VERSION = 1;

export function parseUploadedJson(filename: string, rawText: string): LoadedDataset {
  const parsed = JSON.parse(rawText) as Record<string, unknown>;
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error("Expected a JSON object");
  }
  if (parsed.schema_version !== SUPPORTED_SCHEMA_VERSION) {
    throw new Error(
      `Unsupported or missing schema_version (${String(parsed.schema_version)}); expected schema_version=${SUPPORTED_SCHEMA_VERSION}.`,
    );
  }

  // Detect slo_result.json
  if (Array.isArray(parsed.probes) && typeof parsed.diagnosis === "object") {
    const slo = parsed as unknown as SloSearchResult;
    const id = `upload-${slo.run_id || Date.now()}`;
    return {
      entry: {
        id,
        label: `Uploaded SLO: ${slo.backend} — ${slo.model_id} (${filename})`,
        category: "uploaded",
        backend: slo.backend,
        model_id: slo.model_id,
        precision: "custom",
        summary_path: null,
        slo_result_path: null,
        notes: `Uploaded client-side from ${filename} (run_id: ${slo.run_id}). Never leaves your browser.`,
      },
      summary: null,
      sloResult: slo,
    };
  }

  // Detect summary.json
  if (Array.isArray(parsed.summaries) && typeof parsed.manifest === "object" && parsed.manifest !== null) {
    const summary = parsed as unknown as SummaryReport;
    const id = `upload-${summary.manifest.run_id || Date.now()}`;
    return {
      entry: {
        id,
        label: `Uploaded Sweep: ${summary.manifest.server.backend} — ${summary.manifest.server.model_id} (${filename})`,
        category: "uploaded",
        backend: summary.manifest.server.backend,
        model_id: summary.manifest.server.model_id,
        precision: "custom",
        summary_path: null,
        slo_result_path: null,
        notes: `Uploaded client-side from ${filename} (run_id: ${summary.manifest.run_id}). Never leaves your browser.`,
      },
      summary,
      sloResult: null,
    };
  }

  throw new Error(
    "Unrecognized JSON shape. Expected an InferBench summary.json (with manifest + summaries) or slo_result.json (with probes + diagnosis).",
  );
}
