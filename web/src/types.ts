export interface HardwareInfo {
  os: string;
  python_version: string;
  cpu_count: number;
  gpu_name: string | null;
  gpu_vram_total_mib: number | null;
}

export interface ServerMetadata {
  backend: string;
  base_url: string;
  model_id: string;
  max_model_len: number | null;
  owned_by: string | null;
}

export interface WorkloadConfig {
  model: string;
  seed: number;
  num_requests: number;
  prompt_words: number;
  max_tokens: number;
  ignore_eos: boolean;
}

export interface RunManifest {
  schema_version: number;
  run_id: string;
  created_at_utc: string;
  git_commit: string | null;
  hardware: HardwareInfo;
  server: ServerMetadata;
  workload: WorkloadConfig;
  concurrency_levels: number[];
  warmup_requests: number;
}

export interface ConcurrencySummary {
  concurrency: number;
  total_requests: number;
  failed_requests: number;
  ttft_p50_ms: number | null;
  ttft_p95_ms: number | null;
  ttft_p99_ms: number | null;
  itl_p50_ms: number | null;
  itl_p95_ms: number | null;
  itl_p99_ms: number | null;
  tpot_p50_ms: number | null;
  tpot_p95_ms: number | null;
  output_tok_per_s: number | null;
  req_per_s: number | null;
  peak_kv_cache_perc: number | null;
  peak_vram_used_mib: number | null;
  prefix_cache_hits_delta: number | null;
  batched_chunk_requests: number;
  peak_waiting_requests?: number | null;
  preemptions_delta?: number | null;
}

export interface SummaryReport {
  schema_version: number;
  manifest: RunManifest;
  summaries: ConcurrencySummary[];
  warnings: string[];
}

export type DecodeMetric = "itl" | "tpot";

export interface SloTargets {
  ttft_p95_ms: number | null;
  itl_p95_ms: number | null;
  max_error_rate: number;
  decode_metric: DecodeMetric;
}

export interface SloStepEvaluation {
  concurrency: number;
  probe_index: number;
  passed: boolean;
  violated_slos: string[];
  error_rate: number;
  summary: ConcurrencySummary;
}

export interface BottleneckDiagnosis {
  primary_bottleneck: string;
  contributing_factors: string[];
  evidence: Record<string, unknown>;
  telemetry_limitations: string[];
}

export interface SloSearchResult {
  schema_version: number;
  run_id: string;
  backend: string;
  model_id: string;
  targets: SloTargets;
  max_concurrency: number;
  max_passing_concurrency: number | null;
  first_failing_concurrency: number | null;
  peak_passing_tok_per_s: number | null;
  peak_passing_req_per_s: number | null;
  diagnosis: BottleneckDiagnosis;
  probes: SloStepEvaluation[];
  warnings: string[];
}

export interface BenchmarkIndexEntry {
  id: string;
  label: string;
  category: "sweep" | "find-slo" | "uploaded";
  backend: string;
  model_id: string;
  precision: string;
  summary_path: string | null;
  slo_result_path: string | null;
  notes: string;
}

export interface BenchmarkIndex {
  schema_version: number;
  gpu: string;
  environment: string;
  runs: BenchmarkIndexEntry[];
}

export interface LoadedDataset {
  entry: BenchmarkIndexEntry;
  summary: SummaryReport | null;
  sloResult: SloSearchResult | null;
}
