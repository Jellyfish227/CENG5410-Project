import {
  Activity,
  BarChart3,
  Cpu,
  Flame,
  GitCompare,
  HelpCircle,
  Layers,
  Moon,
  Sun,
  Upload,
} from 'lucide-react';
import type { TraceCatalogEntry, VizBundle } from '../types/trace';

export type ViewTab = 'timeline' | 'warp' | 'memory' | 'pprof' | 'compare';

interface HeaderBarProps {
  catalog: TraceCatalogEntry[];
  customTraces: VizBundle[];
  activeId: string;
  activeBundle: VizBundle | null;
  activeTab: ViewTab;
  theme: 'light' | 'dark';
  onSelectTrace: (id: string) => void;
  onSelectTab: (tab: ViewTab) => void;
  onToggleTheme: () => void;
  onOpenUpload: () => void;
  onOpenShortcuts: () => void;
}

export function HeaderBar({
  catalog,
  customTraces,
  activeId,
  activeBundle,
  activeTab,
  theme,
  onSelectTrace,
  onSelectTab,
  onToggleTheme,
  onOpenUpload,
  onOpenShortcuts,
}: HeaderBarProps) {
  const microEntries = catalog.filter((t) => t.category === 'microbench');
  const edaEntries = catalog.filter((t) => t.category === 'eda_hpwl');
  const sm90Entries = catalog.filter((t) => t.category === 'sm90_xplace');

  const tabs: { id: ViewTab; label: string; icon: React.ReactNode }[] = [
    { id: 'timeline', label: 'Pipeline Timeline', icon: <Layers size={15} /> },
    { id: 'warp', label: 'Warp & SIMT', icon: <Cpu size={15} /> },
    { id: 'memory', label: 'Memory Events', icon: <Activity size={15} /> },
    { id: 'pprof', label: 'pprof Profiler', icon: <Flame size={15} /> },
    { id: 'compare', label: 'Compare', icon: <GitCompare size={15} /> },
  ];

  return (
    <header className="app-header">
      <div className="header-top">
        <div className="brand-group">
          <span className="brand-mark" aria-hidden="true">
            FG
          </span>
          <div className="brand-text">
            <h1>FlashGPU-Sim Pipeline Inspector</h1>
            <div className="brand-subtitle">
              SM7_QV100 &amp; SM90_H100 · Konata 4-Lane Timeline · SIMT &amp; Memory Profiler · pprof
            </div>
          </div>
        </div>

        <div className="header-controls">
          <div className="select-wrap">
            <label htmlFor="trace-selector" className="select-label">
              Trace
            </label>
            <select
              id="trace-selector"
              className="header-select"
              value={activeId}
              onChange={(e) => onSelectTrace(e.target.value)}
            >
              {microEntries.length > 0 && (
                <optgroup label={`Targeted Pipeline Micro-Benchmarks (${microEntries.length})`}>
                  {microEntries.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.title}
                    </option>
                  ))}
                </optgroup>
              )}
              {edaEntries.length > 0 && (
                <optgroup label={`DREAMPlace computeHPWL · SM7_QV100 (${edaEntries.length})`}>
                  {edaEntries.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.title}
                    </option>
                  ))}
                </optgroup>
              )}
              {sm90Entries.length > 0 && (
                <optgroup label={`XPlace Split & ISPD2015 · SM90_H100 (${sm90Entries.length})`}>
                  {sm90Entries.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.title}
                    </option>
                  ))}
                </optgroup>
              )}
              {customTraces.length > 0 && (
                <optgroup label={`Uploaded Traces (${customTraces.length})`}>
                  {customTraces.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.title}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          </div>

          <button
            id="btn-load-trace"
            type="button"
            className="btn btn-primary"
            onClick={onOpenUpload}
          >
            <Upload size={14} />
            Load Trace
          </button>

          <button
            id="btn-theme-toggle"
            type="button"
            className="btn btn-icon"
            onClick={onToggleTheme}
            title={`Switch to ${theme === 'light' ? 'Dark Graphite' : 'Light Engineering'} theme`}
            aria-label="Toggle color theme"
          >
            {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
          </button>

          <button
            id="btn-shortcuts"
            type="button"
            className="btn btn-icon"
            onClick={onOpenShortcuts}
            title="Keyboard shortcuts & lane legend"
            aria-label="Keyboard shortcuts"
          >
            <HelpCircle size={15} />
          </button>
        </div>
      </div>

      <div className="header-tabs-row">
        <nav className="nav-tabs" aria-label="Visualization Views">
          {tabs.map((t) => (
            <button
              key={t.id}
              id={`tab-${t.id}`}
              type="button"
              className={`nav-tab ${activeTab === t.id ? 'active' : ''}`}
              onClick={() => onSelectTab(t.id)}
            >
              {t.icon}
              <span>{t.label}</span>
            </button>
          ))}
        </nav>

        {activeBundle && (
          <div className="meta-inline-chips">
            <span className="meta-pill mono">
              <BarChart3 size={12} style={{ verticalAlign: '-2px', marginRight: 4 }} />
              {activeBundle.meta.kernelCycles.toLocaleString()} cyc
            </span>
            <span className="meta-pill mono">
              {activeBundle.metrics.activeWarps} warps
            </span>
            <span className="meta-pill mono">
              {(activeBundle.metrics.simtEfficiency * 100).toFixed(1)}% SIMT
            </span>
          </div>
        )}
      </div>
    </header>
  );
}
