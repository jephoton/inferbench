import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { ConcurrencySummary, SloSearchResult, SummaryReport } from "../types";
import {
  classifyBottleneck,
  computeRunDiff,
  evaluateSeriesAgainstSlo,
  evaluateStep,
  extractPointsForEvaluation,
} from "./sloEval";

const BENCHMARKS_DIR = path.resolve(__dirname, "..", "..", "..", "benchmarks");

function loadJson<T>(relPath: string): T {
  const full = path.join(BENCHMARKS_DIR, relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

function makeSummary(overrides: Partial<ConcurrencySummary> = {}): ConcurrencySummary {
  return {
    concurrency: 4,
    total_requests: 8,
    failed_requests: 0,
    ttft_p50_ms: 80,
    ttft_p95_ms: 100,
    ttft_p99_ms: 110,
    itl_p50_ms: 18,
    itl_p95_ms: 20,
    itl_p99_ms: 22,
    tpot_p50_ms: 17,
    tpot_p95_ms: 19,
    output_tok_per_s: 200,
    req_per_s: 3.1,
    peak_kv_cache_perc: 0.2,
    peak_vram_used_mib: 13600,
    prefix_cache_hits_delta: 0,
    batched_chunk_requests: 0,
    peak_waiting_requests: 0,
    preemptions_delta: 0,
    ...overrides,
  };
}

describe("sloEval parity with Python inferbench.slo (ADR 0004)", () => {
  it("matches every live M3-1 slo_result.json diagnosis when evaluated at recorded SLOs", () => {
    const cases: Array<{ file: string; expectedCStar: number; expectedBottleneck: string }> = [
      {
        file: "vllm-3b-bf16-slo/slo_result.json",
        expectedCStar: 11,
        expectedBottleneck: "prefill_queueing",
      },
      {
        file: "llamacpp-3b-f16-slo/slo_result.json",
        expectedCStar: 4,
        expectedBottleneck: "decode_bandwidth",
      },
      {
        file: "vllm-7b-fp8-slo-kv/slo_result.json",
        expectedCStar: 22,
        expectedBottleneck: "kv_cache_saturation",
      },
    ];

    for (const c of cases) {
      const slo = loadJson<SloSearchResult>(c.file);
      const points = extractPointsForEvaluation(null, slo);
      const res = evaluateSeriesAgainstSlo(points, slo.targets, 0.85);
      expect(res.maxPassing?.concurrency).toBe(c.expectedCStar);
      expect(res.firstFailing?.concurrency).toBe(slo.first_failing_concurrency);
      expect(res.diagnosis.primary_bottleneck).toBe(c.expectedBottleneck);
    }
  });

  it("reads probes directly for slo_result.json so retried probes keep the final attempt per C", () => {
    const slo = loadJson<SloSearchResult>("vllm-3b-bf16-slo/slo_result.json");
    const points = extractPointsForEvaluation(null, slo);
    // C=12 and C=16 had confirm retries; extracted curve keeps one sorted point per C
    const cs = points.map((p) => p.concurrency);
    expect(cs).toEqual([1, 2, 4, 8, 10, 11, 12, 16]);
  });

  it("classifies error_spike, kv_cache_saturation, prefill_queueing, decode_bandwidth, mixed_saturation", () => {
    const targets = {
      ttft_p95_ms: 500,
      itl_p95_ms: 50,
      max_error_rate: 0,
      decode_metric: "itl" as const,
    };
    const base = evaluateStep(makeSummary({ concurrency: 4 }), targets);

    expect(
      classifyBottleneck(
        evaluateStep(makeSummary({ concurrency: 8, failed_requests: 1, peak_kv_cache_perc: 0.95 }), targets),
        base,
        targets,
      ).primary_bottleneck,
    ).toBe("error_spike");

    expect(
      classifyBottleneck(
        evaluateStep(makeSummary({ concurrency: 8, ttft_p95_ms: 600, peak_kv_cache_perc: 0.9 }), targets),
        base,
        targets,
      ).primary_bottleneck,
    ).toBe("kv_cache_saturation");

    expect(
      classifyBottleneck(
        evaluateStep(makeSummary({ concurrency: 8, ttft_p95_ms: 600, itl_p95_ms: 30 }), targets),
        base,
        targets,
      ).primary_bottleneck,
    ).toBe("prefill_queueing");

    expect(
      classifyBottleneck(
        evaluateStep(makeSummary({ concurrency: 8, ttft_p95_ms: 200, itl_p95_ms: 70 }), targets),
        base,
        targets,
      ).primary_bottleneck,
    ).toBe("decode_bandwidth");

    expect(
      classifyBottleneck(
        evaluateStep(makeSummary({ concurrency: 8, ttft_p95_ms: 600, itl_p95_ms: 70 }), targets),
        base,
        targets,
      ).primary_bottleneck,
    ).toBe("mixed_saturation");
  });

  it("computes side-by-side diffs and detects workload mismatches", () => {
    const vllm3b = loadJson<SummaryReport>("vllm-3b-bf16-sweep/summary.json");
    const llama3b = loadJson<SummaryReport>("llamacpp-3b-f16-sweep/summary.json");
    const diff = computeRunDiff(vllm3b.summaries, llama3b.summaries, vllm3b.manifest.workload, llama3b.manifest.workload);

    expect(diff.rows.map((r) => r.concurrency)).toEqual([1, 2, 4, 8, 16]);
    expect(diff.warnings).toEqual([]);
    const c16 = diff.rows[diff.rows.length - 1];
    expect(c16.tokSDeltaPct).toBeLessThan(-40);

    const mismatched = computeRunDiff(
      vllm3b.summaries,
      llama3b.summaries,
      vllm3b.manifest.workload,
      { ...llama3b.manifest.workload, prompt_words: 900 },
    );
    expect(mismatched.warnings.some((w) => w.includes("prompt_words"))).toBe(true);
  });
});
