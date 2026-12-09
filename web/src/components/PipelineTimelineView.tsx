import { Maximize2, Search, ZoomIn, ZoomOut } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { LEGEND_ITEMS } from '../constants/colors';
import type { PipelineInst, VizBundle } from '../types/trace';
import { InstructionInspector } from './InstructionInspector';
import { MinimapBar } from './MinimapBar';
import { TimelineCanvas, type ArrowMode } from './TimelineCanvas';

interface PipelineTimelineViewProps {
  bundle: VizBundle;
  theme: 'light' | 'dark';
  viewStart: number;
  viewEnd: number;
  warpFilter: number | 'all';
  selectedKid: number | null;
  searchQuery: string;
  onViewportChange: (s: number, e: number) => void;
  onWarpFilterChange: (w: number | 'all') => void;
  onSelectKid: (kid: number | null, centerOnInst?: boolean) => void;
  onSearchQueryChange: (q: string) => void;
}

type OpFilter = 'all' | 'mem' | 'alu' | 'sfu_fp' | 'branch' | 'stalled' | 'divergent';

export function PipelineTimelineView({
  bundle,
  theme,
  viewStart,
  viewEnd,
  warpFilter,
  selectedKid,
  searchQuery,
  onViewportChange,
  onWarpFilterChange,
  onSelectKid,
  onSearchQueryChange,
}: PipelineTimelineViewProps) {
  const [opFilter, setOpFilter] = useState<OpFilter>('all');
  const [laneVisible, setLaneVisible] = useState({ l0: true, l1: true, l2: true, l3: true });
  const [arrowMode, setArrowMode] = useState<ArrowMode>('focus');
  const [compactMode, setCompactMode] = useState(false);
  const [relativeCycles, setRelativeCycles] = useState(true);
  const [scrollState, setScrollState] = useState<{
    key: string;
    kid: number | null;
    row: number;
  }>({ key: '', kid: null, row: 0 });
  const filterKey = `${bundle.id}|${warpFilter}|${opFilter}|${searchQuery}`;

  const visibleInsts = useMemo<PipelineInst[]>(() => {
    const q = searchQuery.trim().toLowerCase();
    return bundle.insts.filter((inst) => {
      if (warpFilter !== 'all' && inst.gw !== warpFilter) return false;
      if (opFilter === 'mem' && inst.op !== 'LD' && inst.op !== 'ST' && inst.space !== 'SHARED') {
        return false;
      }
      if (opFilter === 'alu' && inst.op !== 'ALU' && inst.op !== 'INT') return false;
      if (
        opFilter === 'sfu_fp' &&
        !inst.l0.some((s) => s[2] === 'X_SFU' || s[2] === 'X_FP' || s[2] === 'X_DP')
      ) {
        return false;
      }
      if (
        opFilter === 'branch' &&
        inst.op !== 'BRANCH' &&
        inst.op !== 'BARRIER' &&
        !inst.l1.some((s) => s[2] === 'STL_BAR')
      ) {
        return false;
      }
      if (opFilter === 'stalled' && inst.l1.length === 0) return false;
      if (opFilter === 'divergent' && inst.activeCnt >= 32) return false;

      if (q) {
        const hit =
          inst.pc.toLowerCase().includes(q) ||
          inst.ptx.toLowerCase().includes(q) ||
          inst.op.toLowerCase().includes(q) ||
          String(inst.seq).includes(q) ||
          inst.outRegs.toLowerCase().includes(q) ||
          inst.inRegs.toLowerCase().includes(q);
        if (!hit) return false;
      }
      return true;
    });
  }, [bundle.insts, warpFilter, opFilter, searchQuery]);

  const activeScrollRow = useMemo(() => {
    if (scrollState.key === filterKey && scrollState.kid === selectedKid) {
      return scrollState.row;
    }
    if (selectedKid !== null) {
      const idx = visibleInsts.findIndex((i) => i.kid === selectedKid);
      if (idx >= 0) return Math.max(0, idx - 3);
    }
    return 0;
  }, [scrollState, filterKey, selectedKid, visibleInsts]);

  const handleScrollRowChange = (newRow: number) => {
    setScrollState({ key: filterKey, kid: selectedKid, row: newRow });
  };

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      const span = viewEnd - viewStart;
      if (e.key === '+' || e.key === '=') {
        const nextSpan = Math.max(25, Math.round(span * 0.72));
        const mid = (viewStart + viewEnd) / 2;
        onViewportChange(Math.round(mid - nextSpan / 2), Math.round(mid + nextSpan / 2));
      } else if (e.key === '-') {
        const maxSpan = bundle.meta.cycleMax - bundle.meta.cycleMin;
        const nextSpan = Math.min(maxSpan, Math.round(span * 1.38));
        const mid = (viewStart + viewEnd) / 2;
        const ns = Math.max(bundle.meta.cycleMin, Math.round(mid - nextSpan / 2));
        onViewportChange(ns, Math.min(bundle.meta.cycleMax, ns + nextSpan));
      } else if (e.key === 'f') {
        onViewportChange(bundle.meta.cycleMin, bundle.meta.cycleMax);
      } else if (e.key === 'd') {
        setArrowMode((m) => (m === 'focus' ? 'all' : m === 'all' ? 'off' : 'focus'));
      } else if (e.key === 'ArrowLeft') {
        const step = Math.max(10, Math.round(span * 0.2));
        const ns = Math.max(bundle.meta.cycleMin, viewStart - step);
        onViewportChange(ns, ns + span);
      } else if (e.key === 'ArrowRight') {
        const step = Math.max(10, Math.round(span * 0.2));
        const ns = Math.min(bundle.meta.cycleMax - span, viewStart + step);
        onViewportChange(Math.max(bundle.meta.cycleMin, ns), Math.min(bundle.meta.cycleMax, ns + span));
      } else if (e.key === 'Escape') {
        onSelectKid(null);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [bundle.meta.cycleMin, bundle.meta.cycleMax, viewStart, viewEnd, onViewportChange, onSelectKid]);

  const zoomBy = (factor: number) => {
    const span = viewEnd - viewStart;
    const maxSpan = Math.max(50, bundle.meta.cycleMax - bundle.meta.cycleMin);
    const nextSpan = Math.max(25, Math.min(maxSpan, Math.round(span * factor)));
    const mid = (viewStart + viewEnd) / 2;
    const ns = Math.max(bundle.meta.cycleMin, Math.min(bundle.meta.cycleMax - nextSpan, Math.round(mid - nextSpan / 2)));
    onViewportChange(ns, ns + nextSpan);
  };

  const selectedInst = selectedKid !== null ? bundle._instByKid?.get(selectedKid) ?? null : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {/* Filter & View Controls */}
      <div className="toolbar" id="timeline-toolbar">
        <div className="toolbar-group">
          <label htmlFor="warp-filter-select" className="select-label">
            Warp
          </label>
          <select
            id="warp-filter-select"
            className="search-input"
            style={{ minWidth: 118, padding: '3px 7px' }}
            value={warpFilter === 'all' ? 'all' : String(warpFilter)}
            onChange={(e) =>
              onWarpFilterChange(e.target.value === 'all' ? 'all' : Number(e.target.value))
            }
          >
            <option value="all">All Warps ({bundle.warps.length})</option>
            {bundle.warps.map((w) => (
              <option key={w.gw} value={String(w.gw)}>
                W{String(w.gw).padStart(2, '0')} · {(w.simtEfficiency * 100).toFixed(0)}% SIMT
                {w.minDeg !== null ? ` · d[${w.minDeg}..${w.maxDeg}]` : ''}
              </option>
            ))}
          </select>
        </div>

        <div className="toolbar-sep" />

        <div className="toolbar-group" role="group" aria-label="Instruction Filter">
          {(
            [
              ['all', 'All Ops'],
              ['mem', 'LD/ST/SMEM'],
              ['sfu_fp', 'FP/SFU'],
              ['branch', 'BR/BAR'],
              ['stalled', 'Stalled'],
              ['divergent', 'Divergent <32'],
            ] as [OpFilter, string][]
          ).map(([id, lbl]) => (
            <button
              key={id}
              id={`op-filter-${id}`}
              type="button"
              className={`chip ${opFilter === id ? 'active' : ''}`}
              onClick={() => setOpFilter(id)}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div className="toolbar-sep" />

        <div className="toolbar-group" role="group" aria-label="4-Lane Visibility">
          {(
            [
              ['l0', 'L0 Pipe', '#0284c7'],
              ['l1', 'L1 Stalls', '#dc2626'],
              ['l2', 'L2 Mem', '#ea580c'],
              ['l3', 'L3 SIMT', '#16a34a'],
            ] as const
          ).map(([key, lbl, color]) => (
            <button
              key={key}
              id={`lane-toggle-${key}`}
              type="button"
              className={`chip-toggle ${laneVisible[key] ? 'on' : ''}`}
              onClick={() => setLaneVisible((v) => ({ ...v, [key]: !v[key] }))}
            >
              <span className="dot" style={{ background: laneVisible[key] ? color : 'var(--border-strong)' }} />
              {lbl}
            </button>
          ))}
        </div>

        <div className="toolbar-sep" />

        <div className="toolbar-group">
          <div style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
            <Search size={13} style={{ position: 'absolute', left: 8, color: 'var(--muted)' }} />
            <input
              id="timeline-search"
              type="text"
              className="search-input"
              style={{ paddingLeft: 26 }}
              placeholder="Search PC, PTX, reg, #seq..."
              value={searchQuery}
              onChange={(e) => onSearchQueryChange(e.target.value)}
            />
          </div>
        </div>

        <div className="toolbar-group" style={{ marginLeft: 'auto' }}>
          <select
            id="arrow-mode-select"
            className="search-input"
            style={{ minWidth: 112, padding: '3px 7px' }}
            value={arrowMode}
            onChange={(e) => setArrowMode(e.target.value as ArrowMode)}
            title="Dependency Arrow Mode (press d to cycle)"
          >
            <option value="focus">Deps: Focus</option>
            <option value="all">Deps: All Visible</option>
            <option value="off">Deps: Off</option>
          </select>

          <button
            id="btn-compact-toggle"
            type="button"
            className="btn btn-sm"
            onClick={() => setCompactMode((c) => !c)}
          >
            {compactMode ? '4-Lane' : 'Compact'}
          </button>

          <button
            id="btn-rel-cycles"
            type="button"
            className="btn btn-sm"
            onClick={() => setRelativeCycles((r) => !r)}
            title="Toggle Relative (+0..) vs Absolute Simulator Cycles"
          >
            {relativeCycles ? 'Rel Cyc' : 'Abs Cyc'}
          </button>

          <button id="btn-zoom-in" type="button" className="btn btn-sm btn-icon" onClick={() => zoomBy(0.65)} title="Zoom In (+)">
            <ZoomIn size={14} />
          </button>
          <button id="btn-zoom-out" type="button" className="btn btn-sm btn-icon" onClick={() => zoomBy(1.45)} title="Zoom Out (-)">
            <ZoomOut size={14} />
          </button>
          <button
            id="btn-zoom-fit"
            type="button"
            className="btn btn-sm"
            onClick={() => onViewportChange(bundle.meta.cycleMin, bundle.meta.cycleMax)}
            title="Fit full trace (f)"
          >
            <Maximize2 size={13} />
            Fit
          </button>
        </div>
      </div>

      {/* Main Split Workspace: Canvas + Inspector */}
      <div className={`timeline-workspace ${selectedInst ? 'with-inspector' : ''}`}>
        <div className="timeline-canvas-card">
          <MinimapBar
            insts={visibleInsts}
            cycleMin={bundle.meta.cycleMin}
            cycleMax={bundle.meta.cycleMax}
            viewStart={viewStart}
            viewEnd={viewEnd}
            theme={theme}
            onViewportChange={onViewportChange}
          />

          <TimelineCanvas
            bundle={bundle}
            visibleInsts={visibleInsts}
            viewStart={viewStart}
            viewEnd={viewEnd}
            scrollRow={activeScrollRow}
            laneVisible={laneVisible}
            arrowMode={arrowMode}
            compactMode={compactMode}
            relativeCycles={relativeCycles}
            selectedKid={selectedKid}
            theme={theme}
            onViewportChange={onViewportChange}
            onScrollRowChange={handleScrollRowChange}
            onSelectKid={(kid) => onSelectKid(kid)}
          />

          <div className="legend-bar">
            <div className="legend-items">
              {LEGEND_ITEMS.map((item) => (
                <span key={item.key} className="legend-item">
                  <span className="dot" style={{ background: item.color }} />
                  {item.label}
                </span>
              ))}
            </div>
            <span className="mono">
              Showing {visibleInsts.length} ops · rows {activeScrollRow + 1}–
              {Math.min(visibleInsts.length, activeScrollRow + 15)} · viewport {viewStart}..{viewEnd}
            </span>
          </div>
        </div>

        {selectedInst && (
          <InstructionInspector
            bundle={bundle}
            inst={selectedInst}
            onSelectKid={(kid, center) => onSelectKid(kid, center)}
            onClose={() => onSelectKid(null)}
          />
        )}
      </div>
    </div>
  );
}
