import { useEffect, useMemo, useRef, useState } from 'react';
import { memStatusColor } from '../constants/colors';
import type { MemTxn, PcMetric, PipelineInst, VizBundle } from '../types/trace';

interface MemoryEventsViewProps {
  bundle: VizBundle;
  theme: 'light' | 'dark';
  onJumpToInst: (inst: PipelineInst) => void;
  onJumpToPc: (pcHex: string) => void;
}

type SortKey = 'sectors' | 'misses' | 'hits' | 'ldstStall' | 'gmemStall' | 'latency';

export function MemoryEventsView({
  bundle,
  theme,
  onJumpToInst,
  onJumpToPc,
}: MemoryEventsViewProps) {
  const scatterRef = useRef<HTMLCanvasElement | null>(null);
  const [statusFilter, setStatusFilter] = useState<'all' | 'L1_HIT' | 'DRAM_MISS' | 'HIT_RESERVED' | 'GMEM_BYP'>('all');
  const [sortBy, setSortBy] = useState<SortKey>('sectors');
  const [hoverTxn, setHoverTxn] = useState<{ x: number; y: number; txn: MemTxn } | null>(null);

  const visibleTxns = useMemo(
    () =>
      statusFilter === 'all'
        ? bundle.memTxns
        : bundle.memTxns.filter((t) => t.status === statusFilter),
    [bundle.memTxns, statusFilter],
  );

  const memPcs = useMemo<PcMetric[]>(() => {
    const list = bundle.pcs.filter(
      (p) =>
        p.gmemLoadSectors > 0 ||
        p.gmemL1Hits > 0 ||
        p.gmemL1Misses > 0 ||
        p.ldstStall > 0 ||
        p.space === 'SHARED' ||
        p.op === 'LD' ||
        p.op === 'ST',
    );
    return [...list].sort((a, b) => {
      if (sortBy === 'sectors') return b.gmemLoadSectors - a.gmemLoadSectors;
      if (sortBy === 'misses') return b.gmemL1Misses - a.gmemL1Misses;
      if (sortBy === 'hits') return b.gmemL1Hits - a.gmemL1Hits;
      if (sortBy === 'ldstStall') return b.ldstStall - a.ldstStall;
      if (sortBy === 'gmemStall') return b.stallDepGmem - a.stallDepGmem;
      const la = a.completedCount > 0 ? a.execLatencySum / a.completedCount : 0;
      const lb = b.completedCount > 0 ? b.execLatencySum / b.completedCount : 0;
      return lb - la;
    });
  }, [bundle.pcs, sortBy]);

  const pointsRef = useRef<{ px: number; py: number; r: number; txn: MemTxn }[]>([]);

  useEffect(() => {
    const canvas = scatterRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width));
    const h = 300;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isDark = theme === 'dark';
    const bg = isDark ? '#11161d' : '#ffffff';
    const grid = isDark ? '#242c37' : '#e2e8f0';
    const ink = isDark ? '#e6edf3' : '#0f172a';
    const muted = isDark ? '#8b949e' : '#475569';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 56, r: 18, t: 22, b: 30 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    const cMin = bundle.meta.cycleMin;
    const cMax = Math.max(cMin + 10, bundle.meta.cycleMax);
    const maxLat = Math.max(50, ...visibleTxns.map((t) => t.latency));

    // Gridlines
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ph * i) / 4;
      const val = Math.round(maxLat * (1 - i / 4));
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.fillText(`${val}c`, 10, y + 3);
    }

    for (let i = 0; i <= 4; i++) {
      const x = pad.l + (pw * i) / 4;
      const cVal = Math.round(cMin + ((cMax - cMin) * i) / 4);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.fillText(String(cVal), x - 16, h - 10);
    }

    ctx.fillStyle = ink;
    ctx.font = 'bold 11.5px Inter, sans-serif';
    ctx.fillText(`Global Memory Request Cycle vs. Latency (${visibleTxns.length} txns)`, pad.l, 14);

    const pts: { px: number; py: number; r: number; txn: MemTxn }[] = [];
    for (const txn of visibleTxns) {
      const px = pad.l + ((txn.reqCyc - cMin) / (cMax - cMin)) * pw;
      const py = pad.t + ph - (txn.latency / maxLat) * ph;
      const r = Math.min(7, Math.max(3, Math.sqrt(txn.size / 16) * 2.4));
      ctx.fillStyle = memStatusColor(txn.status);
      ctx.globalAlpha = 0.8;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fill();
      pts.push({ px, py, r, txn });
    }
    ctx.globalAlpha = 1;
    pointsRef.current = pts;
  }, [bundle.meta.cycleMin, bundle.meta.cycleMax, visibleTxns, theme]);

  const m = bundle.metrics;
  const hitCount = bundle.memTxns.filter((t) => t.status === 'L1_HIT').length;
  const missCount = bundle.memTxns.filter((t) => t.status === 'DRAM_MISS').length;
  const avgLat =
    bundle.memTxns.length > 0
      ? bundle.memTxns.reduce((s, t) => s + t.latency, 0) / bundle.memTxns.length
      : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div className="kpi-strip">
        <div className="kpi-card">
          <span className="kpi-label">Coalescing Ratio</span>
          <span className="kpi-value mono">{m.sectorsPerGmemLoad.toFixed(2)} sec/load</span>
          <span className="kpi-sub">
            {m.gmemLoadSectors.toLocaleString()} sectors across {m.gmemLoadInsts} loads
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">L1D Hit Rate</span>
          <span className="kpi-value mono">{(m.gmemL1HitRate * 100).toFixed(1)}%</span>
          <span className="kpi-sub">
            {m.gmemL1Hits.toLocaleString()} hits · {m.gmemL1Misses.toLocaleString()} misses
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Avg GMEM Txn Latency</span>
          <span className="kpi-value mono">{avgLat.toFixed(1)} cyc</span>
          <span className="kpi-sub">
            {hitCount} hit txns · {missCount} miss txns
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">LDST Structural Stalls</span>
          <span className="kpi-value mono">{m.ldstStallsTotal.toLocaleString()} cyc</span>
          <span className="kpi-sub">
            COAL {m.ldstCoal} · BK {m.ldstBkConf} · MSHR {m.ldstMshr} · SMEM {m.stallDepSmem}
          </span>
        </div>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Global Memory Transaction Latency Distribution</h2>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {(
              [
                ['all', 'All'],
                ['L1_HIT', 'L1_HIT'],
                ['DRAM_MISS', 'DRAM_MISS'],
                ['HIT_RESERVED', 'HIT_RESERVED'],
                ['GMEM_BYP', 'GMEM_BYP'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                className={`chip ${statusFilter === k ? 'active' : ''}`}
                onClick={() => setStatusFilter(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="canvas-box">
          <canvas
            ref={scatterRef}
            id="memory-scatter-canvas"
            style={{ width: '100%', height: 300, display: 'block', cursor: 'crosshair' }}
            onMouseMove={(e) => {
              const canvas = scatterRef.current;
              if (!canvas) return;
              const rect = canvas.getBoundingClientRect();
              const mx = e.clientX - rect.left;
              const my = e.clientY - rect.top;
              let best: { d: number; txn: MemTxn } | null = null;
              for (const p of pointsRef.current) {
                const d = Math.hypot(p.px - mx, p.py - my);
                if (d <= p.r + 5 && (!best || d < best.d)) best = { d, txn: p.txn };
              }
              setHoverTxn(best ? { x: e.clientX, y: e.clientY, txn: best.txn } : null);
            }}
            onMouseLeave={() => setHoverTxn(null)}
            onClick={() => {
              if (hoverTxn) {
                const inst = bundle._instByKid?.get(hoverTxn.txn.kid);
                if (inst) onJumpToInst(inst);
              }
            }}
          />
          {hoverTxn && (
            <div
              className="canvas-tooltip"
              style={{
                left: Math.min(window.innerWidth - 330, hoverTxn.x + 12),
                top: Math.min(window.innerHeight - 110, hoverTxn.y + 12),
              }}
            >
              <div className="mono" style={{ fontWeight: 700, color: memStatusColor(hoverTxn.txn.status) }}>
                {hoverTxn.txn.status} · {hoverTxn.txn.latency} cyc (click to inspect #{hoverTxn.txn.seq})
              </div>
              <div className="mono" style={{ fontSize: 11.5 }}>
                W{String(hoverTxn.txn.gw).padStart(2, '0')} · {hoverTxn.txn.pc} · addr {hoverTxn.txn.addr}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                req@{hoverTxn.txn.reqCyc} → resp@{hoverTxn.txn.respCyc} · size {hoverTxn.txn.size}B
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Per-PC Memory &amp; Coalescing Breakdown ({memPcs.length} PCs)</h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <label htmlFor="mem-sort-select" className="select-label">
              Sort
            </label>
            <select
              id="mem-sort-select"
              className="search-input"
              style={{ minWidth: 140, padding: '3px 7px' }}
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
            >
              <option value="sectors">Total Sectors</option>
              <option value="misses">L1 Misses</option>
              <option value="hits">L1 Hits</option>
              <option value="ldstStall">LDST Stalls</option>
              <option value="gmemStall">Dep GMEM Stalls</option>
              <option value="latency">Avg Latency</option>
            </select>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>PC</th>
                <th>Op / Space</th>
                <th>PTX Instruction</th>
                <th className="num">Issues</th>
                <th className="num">Sectors</th>
                <th className="num">L1 Hit%</th>
                <th className="num">Misses</th>
                <th className="num">Avg Lat</th>
                <th className="num">LDST Stall</th>
              </tr>
            </thead>
            <tbody>
              {memPcs.map((p) => {
                const probes = p.gmemL1Hits + p.gmemL1Misses + p.gmemL1HitReserved;
                const hitPct = probes > 0 ? `${((p.gmemL1Hits / probes) * 100).toFixed(1)}%` : '—';
                const avgL =
                  p.completedCount > 0 ? `${(p.execLatencySum / p.completedCount).toFixed(1)}c` : '—';
                return (
                  <tr
                    key={p.pc}
                    className="clickable"
                    onClick={() => onJumpToPc(p.pc)}
                    title="Filter Pipeline Timeline by this PC"
                  >
                    <td className="mono" style={{ fontWeight: 700, color: 'var(--accent-ink)' }}>
                      {p.pc}
                    </td>
                    <td className="mono">
                      {p.op}/{p.space}
                    </td>
                    <td className="mono" style={{ maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {p.ptx}
                    </td>
                    <td className="num mono">{p.issueCount}</td>
                    <td className="num mono">{p.gmemLoadSectors}</td>
                    <td className="num mono">{hitPct}</td>
                    <td className="num mono">{p.gmemL1Misses}</td>
                    <td className="num mono">{avgL}</td>
                    <td className="num mono">{p.ldstStall}</td>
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
