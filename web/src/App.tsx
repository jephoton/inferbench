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
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <h1>InferBench Explorer</h1>
            <p className="subtitle">
              Reproducible LLM inference SLO knee finder, bottleneck classifier &amp; cross-engine
              telemetry
            </p>
          </div>
        </div>

        <div className="header-actions">
          <a
            href="https://github.com/jephoton/inferbench"
            target="_blank"
            rel="noreferrer"
            className="btn-ghost"
          >
            GitHub Repo ↗
          </a>
        </div>
      </header>

      {indexMeta && (
        <div className="env-banner mono">
          <span>GPU: {indexMeta.gpu}</span>
          <span>Env: {indexMeta.environment}</span>
        </div>
      )}

      <nav className="controls-bar">
        <div className="tabs" role="tablist">
          {(
            [
              ["slo", "SLO Calculator & Knee"],
              ["scaling", "Scaling & KV Pressure"],
              ["diff", "Side-by-Side Diff"],
              ["upload", "Drop JSON / Inspector"],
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
          <label className="dataset-picker">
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
        {loading && <div className="card">Loading controlled benchmark bundles...</div>}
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
        <span>
          InferBench · Built for Syntax Hacks 2026 · Static zero-backend explorer (React + Vite +
          Chart.js)
        </span>
      </footer>
    </div>
  );
}
