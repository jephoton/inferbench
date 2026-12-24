import { useEffect, useState } from "react";
import type {
  BenchmarkIndex,
  LoadedDataset,
  SloSearchResult,
  SummaryReport,
} from "./types";
import { SloCalculatorView } from "./components/SloCalculatorView";
import { ScalingView } from "./components/ScalingView";
import { DiffView } from "./components/DiffView";
import { UploadInspectorView } from "./components/UploadInspectorView";

type TabId = "slo" | "scaling" | "diff" | "upload";

export function App() {
  const [indexMeta, setIndexMeta] = useState<BenchmarkIndex | null>(null);
  const [datasets, setDatasets] = useState<LoadedDataset[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [activeTab, setActiveTab] = useState<TabId>("slo");
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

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
                ? fetch(`./benchmarks/${entry.summary_path}`).then((r) =>
                    r.ok ? (r.json() as Promise<SummaryReport>) : null,
                  )
                : Promise.resolve(null),
              entry.slo_result_path
                ? fetch(`./benchmarks/${entry.slo_result_path}`).then((r) =>
                    r.ok ? (r.json() as Promise<SloSearchResult>) : null,
                  )
                : Promise.resolve(null),
            ]);
            return { entry, summary, sloResult };
          }),
        );

        if (!cancelled) {
          setIndexMeta(idx);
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

  const activeDataset = datasets.find((d) => d.entry.id === selectedId) ?? datasets[0] ?? null;

  const handleUploaded = (ds: LoadedDataset) => {
    setDatasets((prev) => [ds, ...prev]);
    setSelectedId(ds.entry.id);
    setActiveTab("slo");
  };

  return (
    <div className="shell">
      <div className="ticker-strip mono">
        <div className="ticker-items">
          <span className="ticker-item">
            GPU <strong>RTX 5000 ADA · 16 GB</strong>
          </span>
          <span className="ticker-item">
            vLLM 3B C16 <strong>742.2 t/s</strong>
          </span>
          <span className="ticker-item">
            LLAMA.CPP 3B C16 <strong>418.3 t/s</strong> <span className="crimson">-43.6%</span>
          </span>
          <span className="ticker-item">
            vLLM 7B FP8 C16 <strong>548.2 t/s</strong>
          </span>
          <span className="ticker-item">
            KV KNEE <span className="volt">C*=22 · 460.0 t/s</span>
          </span>
        </div>
        <span>SCHEMA V1 · AC CONTROLLED</span>
      </div>

      <header className="topbar">
        <div className="brand">
          <span className="brand-mark mono">IB</span>
          <div>
            <h1>InferBench Terminal</h1>
            <p className="subtitle">
              Reproducible LLM inference SLO knee finder, causal bottleneck classifier &amp;
              cross-engine diff
            </p>
          </div>
        </div>

        <div className="header-actions">
          <button
            type="button"
            className="btn-volt"
            onClick={() => setActiveTab("upload")}
          >
            + Drop JSON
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

      <nav className="controls-bar">
        <div className="tabs" role="tablist">
          {(
            [
              ["slo", "01 / SLO Knee"],
              ["scaling", "02 / Scaling & KV"],
              ["diff", "03 / Run Diff"],
              ["upload", "04 / Drop JSON"],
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
        </div>

        {activeTab !== "diff" && datasets.length > 0 && (
          <label className="dataset-picker mono">
            <span>Dataset</span>
            <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
              {datasets.map((d) => (
                <option key={d.entry.id} value={d.entry.id}>
                  {d.entry.label}
                </option>
              ))}
            </select>
          </label>
        )}
      </nav>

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
            {activeTab === "upload" && (
              <UploadInspectorView dataset={activeDataset} onDatasetLoaded={handleUploaded} />
            )}
          </>
        )}
      </main>

      <footer className="footer">
        <span>INFERBENCH · SYNTAX HACKS 2026 · {indexMeta?.environment ?? "STATIC EXPLORER"}</span>
        <span>ZERO-BACKEND · REACT + VITE + CHART.JS</span>
      </footer>
    </div>
  );
}
