import { useEffect, useRef, useState, type ChangeEvent } from "react";
import type {
  BenchmarkIndex,
  LoadedDataset,
  SloSearchResult,
  SummaryReport,
} from "./types";
import { parseUploadedJson } from "./lib/sloEval";
import { SloCalculatorView } from "./components/SloCalculatorView";
import { ScalingView } from "./components/ScalingView";
import { DiffView } from "./components/DiffView";

type TabId = "slo" | "scaling" | "diff";

export function App() {
  const [datasets, setDatasets] = useState<LoadedDataset[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [activeTab, setActiveTab] = useState<TabId>("slo");
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<{ kind: "ok" | "warn"; text: string } | null>(
    null,
  );
  const [draggingOver, setDraggingOver] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      try {
        const res = await fetch("./benchmarks/index.json");
        if (!res.ok) throw new Error(`HTTP ${res.status} fetching benchmarks/index.json`);
        const idx = (await res.json()) as BenchmarkIndex;

        const loaded: LoadedDataset[] = await Promise.all(
          idx.runs.map(async (entry) => {
            const [summary, sloResult] = await Promise.all([
              entry.summary_path
                ? fetch(`./benchmarks/${entry.summary_path}`).then((r) => {
                    if (!r.ok) {
                      throw new Error(`HTTP ${r.status} fetching benchmarks/${entry.summary_path}`);
                    }
                    return r.json() as Promise<SummaryReport>;
                  })
                : Promise.resolve(null),
              entry.slo_result_path
                ? fetch(`./benchmarks/${entry.slo_result_path}`).then((r) => {
                    if (!r.ok) {
                      throw new Error(`HTTP ${r.status} fetching benchmarks/${entry.slo_result_path}`);
                    }
                    return r.json() as Promise<SloSearchResult>;
                  })
                : Promise.resolve(null),
            ]);
            return { entry, summary, sloResult };
          }),
        );

        if (!cancelled) {
          setDatasets(loaded);
          const initial =
            loaded.find((d) => d.entry.id === "vllm-7b-fp8-slo-kv")?.entry.id ??
            loaded[0]?.entry.id ??
            "";
          setSelectedId(initial);
          setLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : "Failed to load benchmark bundles");
          setLoading(false);
        }
      }
    }
    void loadAll();
    return () => {
      cancelled = true;
    };
  }, []);

  const ingestFile = async (file: File) => {
    try {
      const text = await file.text();
      const loaded = parseUploadedJson(file.name, text);
      setDatasets((prev) => [loaded, ...prev.filter((d) => d.entry.id !== loaded.entry.id)]);
      setSelectedId(loaded.entry.id);
      setActiveTab("slo");
      setUploadNotice({
        kind: "ok",
        text: `Loaded ${file.name} client-side (browser memory only, never uploaded).`,
      });
    } catch (err) {
      setUploadNotice({
        kind: "warn",
        text: err instanceof Error ? err.message : "Failed to parse JSON file",
      });
    }
  };

  useEffect(() => {
    let depth = 0;
    const isFileDrag = (e: DragEvent): boolean =>
      Array.from(e.dataTransfer?.types ?? []).includes("Files");

    const onDragEnter = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      depth += 1;
      setDraggingOver(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDraggingOver(false);
    };
    const onDrop = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      depth = 0;
      setDraggingOver(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) void ingestFile(file);
    };

    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, []);

  const onFilePick = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) void ingestFile(file);
    e.target.value = "";
  };

  const activeDataset = datasets.find((d) => d.entry.id === selectedId) ?? datasets[0] ?? null;
  const manifest = activeDataset?.summary?.manifest;

  return (
    <div className="shell">
      {draggingOver && (
        <div className="drop-overlay mono">
          <div className="drop-overlay-box">
            DROP summary.json OR slo_result.json TO INSPECT LOCALLY
          </div>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        style={{ display: "none" }}
        onChange={onFilePick}
      />

      <header className="topbar">
        <div className="topbar-left">
          <div className="brand">
            <span className="brand-mark mono">IB</span>
            <h1>InferBench</h1>
          </div>

          <nav className="tabs" role="tablist">
            {(
              [
                ["slo", "01 / SLO Knee"],
                ["scaling", "02 / Scaling & KV"],
                ["diff", "03 / Run Diff"],
              ] as Array<[TabId, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={activeTab === id}
                className={activeTab === id ? "tab active" : "tab"}
                onClick={() => setActiveTab(id)}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="topbar-right">
          {activeTab !== "diff" && datasets.length > 0 && (
            <select
              aria-label="Active Benchmark Dataset"
              value={selectedId}
              onChange={(e) => {
                setSelectedId(e.target.value);
                setUploadNotice(null);
              }}
            >
              {datasets.map((d) => (
                <option key={d.entry.id} value={d.entry.id}>
                  {d.entry.label}
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            className="btn-volt"
            onClick={() => fileInputRef.current?.click()}
            title="Load a local summary.json or slo_result.json (or drag & drop anywhere)"
          >
            + Load JSON
          </button>

          <a
            href="https://github.com/jephoton/inferbench"
            target="_blank"
            rel="noreferrer"
            className="btn-ghost"
          >
            GitHub ↗
          </a>
        </div>
      </header>

      {activeDataset && (
        <div className="provenance-bar mono">
          <span>
            <strong>{activeDataset.entry.backend}</strong> · {activeDataset.entry.model_id}
            {manifest?.hardware.gpu_name
              ? ` · ${manifest.hardware.gpu_name} (${manifest.hardware.gpu_vram_total_mib ?? "?"} MiB)`
              : ""}
          </span>
          <span>
            {manifest
              ? `seed=${manifest.workload.seed} · prompt=${manifest.workload.prompt_words}w · max_tok=${manifest.workload.max_tokens} · rev=${manifest.git_commit ?? "n/a"}`
              : `run=${activeDataset.sloResult?.run_id ?? activeDataset.entry.id} · drop any JSON anywhere to inspect`}
          </span>
        </div>
      )}

      {uploadNotice && (
        <div
          className={`callout ${uploadNotice.kind} mono`}
          style={{ marginBottom: 12, display: "flex", justifyContent: "space-between", gap: 12 }}
        >
          <span>{uploadNotice.text}</span>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setUploadNotice(null)}
            style={{ padding: "1px 6px" }}
          >
            ×
          </button>
        </div>
      )}

      <main className="content">
        {loading && <div className="panel mono">LOADING BENCHMARK BUNDLES...</div>}
        {loadError && <div className="callout warn">Error: {loadError}</div>}

        {!loading && !loadError && activeDataset && (
          <>
            {activeTab === "slo" && (
              <SloCalculatorView key={activeDataset.entry.id} dataset={activeDataset} />
            )}
            {activeTab === "scaling" && <ScalingView dataset={activeDataset} />}
            {activeTab === "diff" && <DiffView datasets={datasets} />}
          </>
        )}
      </main>

      <footer className="footer">
        <span>INFERBENCH · DROP ANY summary.json OR slo_result.json ANYWHERE (CLIENT-SIDE ONLY)</span>
        <span>ZERO-BACKEND · REACT + VITE + CHART.JS</span>
      </footer>
    </div>
  );
}
