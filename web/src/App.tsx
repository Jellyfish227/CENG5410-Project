import { X } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { CompareView } from './components/CompareView';
import { HeaderBar, type ViewTab } from './components/HeaderBar';
import { MemoryEventsView } from './components/MemoryEventsView';
import { PipelineTimelineView } from './components/PipelineTimelineView';
import { PprofView } from './components/PprofView';
import { SpotlightBar } from './components/SpotlightBar';
import { UploadModal } from './components/UploadModal';
import { WarpSimtView } from './components/WarpSimtView';
import { parseVizBundleJson } from './parsers/parseVizBundle';
import type { PipelineInst, SpotlightItem, TraceCatalogEntry, VizBundle } from './types/trace';

function getInitialUrlParams() {
  if (typeof window === 'undefined') {
    return { trace: '', tab: 'timeline' as ViewTab, a: 'skewed_512_orig', b: 'skewed_512_grouped' };
  }
  const sp = new URLSearchParams(window.location.search);
  const rawTab = sp.get('tab') || 'timeline';
  const validTabs: ViewTab[] = ['timeline', 'warp', 'memory', 'pprof', 'compare'];
  const tab: ViewTab = validTabs.includes(rawTab as ViewTab) ? (rawTab as ViewTab) : 'timeline';
  return {
    trace: sp.get('trace') || '',
    tab,
    a: sp.get('a') || 'skewed_512_orig',
    b: sp.get('b') || 'skewed_512_grouped',
  };
}

export default function App() {
  const initialParams = getInitialUrlParams();
  const [catalog, setCatalog] = useState<TraceCatalogEntry[]>([]);
  const [bundles, setBundles] = useState<Map<string, VizBundle>>(new Map());
  const [customTraces, setCustomTraces] = useState<VizBundle[]>([]);
  const [activeId, setActiveId] = useState<string>(initialParams.trace || 'tc_dep_chain_ilp');
  const [activeTab, setActiveTab] = useState<ViewTab>(initialParams.tab);
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadingId, setLoadingId] = useState<string | null>(null);

  // Shared timeline navigation state across views
  const [viewStart, setViewStart] = useState(5000);
  const [viewEnd, setViewEnd] = useState(5800);
  const [warpFilter, setWarpFilter] = useState<number | 'all'>('all');
  const [selectedKid, setSelectedKid] = useState<number | null>(null);
  const [searchQuery, setSearchQuery] = useState('');

  // Compare state
  const [compareA, setCompareA] = useState(initialParams.a);
  const [compareB, setCompareB] = useState(initialParams.b);

  // Modals
  const [showUpload, setShowUpload] = useState(false);
  const [showShortcuts, setShowShortcuts] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const loadBundleById = useCallback(
    async (id: string, catalogList?: TraceCatalogEntry[]) => {
      if (bundles.has(id)) {
        setLoadError(null);
        return bundles.get(id)!;
      }
      const list = catalogList ?? catalog;
      const entry = list.find((t) => t.id === id);
      if (!entry) return null;
      setLoadingId(id);
      setLoadError(null);
      try {
        const res = await fetch(entry.url);
        if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${entry.url}`);
        const text = await res.text();
        const b = parseVizBundleJson(text);
        setBundles((prev) => {
          const next = new Map(prev);
          next.set(id, b);
          return next;
        });
        return b;
      } catch (err) {
        setLoadError((err as Error).message);
        return null;
      } finally {
        setLoadingId((cur) => (cur === id ? null : cur));
      }
    },
    [bundles, catalog],
  );

  // Initial catalog + URL-targeted trace(s) fetch
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch('./traces/index.json');
        if (!res.ok) throw new Error(`Failed to fetch trace catalog: HTTP ${res.status}`);
        const data = (await res.json()) as { traces: TraceCatalogEntry[] };
        if (cancelled) return;
        setCatalog(data.traces);

        const hasTrace = (id: string) => Boolean(id) && data.traces.some((t) => t.id === id);
        const firstId = hasTrace(initialParams.trace)
          ? initialParams.trace
          : initialParams.tab === 'compare' && hasTrace(initialParams.b)
            ? initialParams.b
            : data.traces.some((t) => t.id === 'tc_dep_chain_ilp')
              ? 'tc_dep_chain_ilp'
              : (data.traces[0]?.id ?? '');

        const idsToFetch = new Set<string>();
        if (firstId) idsToFetch.add(firstId);
        if (initialParams.tab === 'compare') {
          if (hasTrace(initialParams.a)) idsToFetch.add(initialParams.a);
          if (hasTrace(initialParams.b)) idsToFetch.add(initialParams.b);
        }

        if (firstId) setActiveId(firstId);
        const fetched = await Promise.all(
          Array.from(idsToFetch).map((id) => loadBundleById(id, data.traces)),
        );
        if (cancelled) return;

        const primary = fetched.find((b) => b && b.id === firstId) ?? fetched[0] ?? null;
        if (primary) {
          const firstSpot = primary.spotlights[0];
          if (firstSpot) {
            setViewStart(firstSpot.cycleStart);
            setViewEnd(firstSpot.cycleEnd);
          } else {
            setViewStart(primary.meta.cycleMin);
            setViewEnd(Math.min(primary.meta.cycleMax, primary.meta.cycleMin + 600));
          }
        }
      } catch (err) {
        if (!cancelled) setLoadError((err as Error).message);
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const activeBundle = bundles.get(activeId) ?? null;

  const applyTraceDefaults = (b: VizBundle) => {
    setWarpFilter('all');
    setSearchQuery('');
    const sp = b.spotlights[0];
    if (sp) {
      setViewStart(sp.cycleStart);
      setViewEnd(sp.cycleEnd);
      if (sp.highlightSeq !== undefined && sp.highlightSeq !== null) {
        const found = b.insts.find((i) => i.seq === sp.highlightSeq);
        setSelectedKid(found?.kid ?? null);
      } else {
        setSelectedKid(null);
      }
    } else {
      setViewStart(b.meta.cycleMin);
      setViewEnd(Math.min(b.meta.cycleMax, b.meta.cycleMin + 650));
      setSelectedKid(null);
    }
  };

  const handleSelectTrace = async (id: string) => {
    const b = await loadBundleById(id);
    if (b) {
      setActiveId(id);
      applyTraceDefaults(b);
    }
  };

  const handleApplySpotlight = (sp: SpotlightItem) => {
    if (!activeBundle) return;
    setActiveTab('timeline');
    setViewStart(sp.cycleStart);
    setViewEnd(sp.cycleEnd);
    setWarpFilter(sp.warpFilter !== undefined && sp.warpFilter !== null ? sp.warpFilter : 'all');
    if (sp.highlightSeq !== undefined && sp.highlightSeq !== null) {
      const found = activeBundle.insts.find((i) => i.seq === sp.highlightSeq);
      setSelectedKid(found?.kid ?? null);
    }
  };

  const handleSelectKid = (kid: number | null, centerOnInst = false) => {
    setSelectedKid(kid);
    if (kid !== null && centerOnInst && activeBundle) {
      const inst = activeBundle._instByKid?.get(kid);
      if (inst) {
        const half = Math.max(120, Math.round((viewEnd - viewStart) / 2));
        const mid = Math.round((inst.startCyc + inst.retCyc) / 2);
        const ns = Math.max(activeBundle.meta.cycleMin, mid - half);
        setViewStart(ns);
        setViewEnd(Math.min(activeBundle.meta.cycleMax, ns + half * 2));
      }
    }
  };

  const handleJumpToInst = (inst: PipelineInst) => {
    setActiveTab('timeline');
    setWarpFilter(inst.gw);
    setSelectedKid(inst.kid);
    const half = 180;
    const mid = Math.round((inst.startCyc + inst.retCyc) / 2);
    if (activeBundle) {
      const ns = Math.max(activeBundle.meta.cycleMin, mid - half);
      setViewStart(ns);
      setViewEnd(Math.min(activeBundle.meta.cycleMax, ns + half * 2));
    }
  };

  const handleJumpToPc = (pcHex: string) => {
    setActiveTab('timeline');
    setWarpFilter('all');
    setSearchQuery(pcHex);
    if (activeBundle) {
      const first = activeBundle.insts.find((i) => i.pc.toLowerCase() === pcHex.toLowerCase());
      if (first) {
        setSelectedKid(first.kid);
        const ns = Math.max(activeBundle.meta.cycleMin, first.startCyc - 40);
        setViewStart(ns);
        setViewEnd(Math.min(activeBundle.meta.cycleMax, ns + 420));
      }
    }
  };

  const handleJumpToWarp = (gw: number) => {
    setActiveTab('timeline');
    setWarpFilter(gw);
    setSearchQuery('');
    if (activeBundle) {
      const first = activeBundle.insts.find((i) => i.gw === gw);
      if (first) {
        setSelectedKid(first.kid);
        const ns = Math.max(activeBundle.meta.cycleMin, first.startCyc - 30);
        setViewStart(ns);
        setViewEnd(Math.min(activeBundle.meta.cycleMax, ns + 500));
      }
    }
  };

  const handleCustomLoaded = (bundle: VizBundle) => {
    setBundles((prev) => {
      const next = new Map(prev);
      next.set(bundle.id, bundle);
      return next;
    });
    setCustomTraces((prev) => [bundle, ...prev]);
    setActiveId(bundle.id);
    setActiveTab('timeline');
    applyTraceDefaults(bundle);
  };

  return (
    <div className="app-shell">
      <HeaderBar
        catalog={catalog}
        customTraces={customTraces}
        activeId={activeId}
        activeBundle={activeBundle}
        activeTab={activeTab}
        theme={theme}
        onSelectTrace={(id) => void handleSelectTrace(id)}
        onSelectTab={(tab) => {
          setActiveTab(tab);
          if (tab === 'compare') {
            if (!bundles.has(compareA)) void loadBundleById(compareA);
            if (!bundles.has(compareB)) void loadBundleById(compareB);
          }
        }}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        onOpenUpload={() => setShowUpload(true)}
        onOpenShortcuts={() => setShowShortcuts(true)}
      />

      <main className="app-main">
        {loadError && <div className="banner-error">{loadError}</div>}

        {loadingId && !activeBundle && (
          <div className="panel">
            <div className="panel-body">Loading trace bundle <code>{loadingId}</code>...</div>
          </div>
        )}

        {activeBundle && (
          <>
            <SpotlightBar bundle={activeBundle} onApplySpotlight={handleApplySpotlight} />

            {activeTab === 'timeline' && (
              <PipelineTimelineView
                bundle={activeBundle}
                theme={theme}
                viewStart={viewStart}
                viewEnd={viewEnd}
                warpFilter={warpFilter}
                selectedKid={selectedKid}
                searchQuery={searchQuery}
                onViewportChange={(s, e) => {
                  setViewStart(s);
                  setViewEnd(e);
                }}
                onWarpFilterChange={setWarpFilter}
                onSelectKid={handleSelectKid}
                onSearchQueryChange={setSearchQuery}
              />
            )}

            {activeTab === 'warp' && (
              <WarpSimtView
                bundle={activeBundle}
                theme={theme}
                onJumpToInst={handleJumpToInst}
                onJumpToWarp={handleJumpToWarp}
              />
            )}

            {activeTab === 'memory' && (
              <MemoryEventsView
                bundle={activeBundle}
                theme={theme}
                onJumpToInst={handleJumpToInst}
                onJumpToPc={handleJumpToPc}
              />
            )}

            {activeTab === 'pprof' && (
              <PprofView
                bundle={activeBundle}
                onJumpToPc={handleJumpToPc}
                onJumpToWarp={handleJumpToWarp}
              />
            )}

            {activeTab === 'compare' && (
              <CompareView
                catalog={catalog}
                customTraces={customTraces}
                loadedBundles={bundles}
                idA={compareA}
                idB={compareB}
                onSelectPair={(a, b) => {
                  setCompareA(a);
                  setCompareB(b);
                  if (!bundles.has(a)) void loadBundleById(a);
                  if (!bundles.has(b)) void loadBundleById(b);
                }}
              />
            )}
          </>
        )}
      </main>

      {showUpload && (
        <UploadModal onClose={() => setShowUpload(false)} onLoaded={handleCustomLoaded} />
      )}

      {showShortcuts && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="shortcuts-title">
          <div className="modal-dialog" style={{ maxWidth: 480 }}>
            <div className="panel-header">
              <h2 id="shortcuts-title" className="panel-title">
                Navigation &amp; 4-Lane Konata Guide
              </h2>
              <button
                type="button"
                className="btn btn-sm btn-icon"
                onClick={() => setShowShortcuts(false)}
                aria-label="Close"
              >
                <X size={15} />
              </button>
            </div>
            <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 10, fontSize: 13 }}>
              <div>
                <strong>Keyboard &amp; Mouse</strong>
                <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                  <li><code>+ / -</code> or <code>Shift/Ctrl + Wheel</code>: Zoom time axis</li>
                  <li><code>Arrow Left / Right</code> or Drag Canvas: Pan timeline</li>
                  <li><code>f</code>: Fit full kernel duration</li>
                  <li><code>d</code>: Cycle RAW dependency arrows (Focus → All → Off)</li>
                  <li><code>Esc</code>: Clear selected instruction inspector</li>
                </ul>
              </div>
              <div>
                <strong>4-Lane Timeline Model</strong>
                <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                  <li><strong>Lane 0 (Pipeline):</strong> F → D → SCH → IS → OC → X_* → WB</li>
                  <li><strong>Lane 1 (Stalls):</strong> Scheduler waits (STL_GMEM, STL_ALU, STL_SFU, STL_SMEM, STL_BAR) &amp; LDST structural stalls (MEM_COAL, MEM_BK)</li>
                  <li><strong>Lane 2 (Memory):</strong> L1_LATQ tag lookup → L1_HIT or DRAM_MISS</li>
                  <li><strong>Lane 3 (SIMT):</strong> Active-lane occupancy (32/32 emerald down to 1/32 red tail)</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
