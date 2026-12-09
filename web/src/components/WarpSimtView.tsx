import { useEffect, useMemo, useRef, useState } from 'react';
import type { PipelineInst, VizBundle } from '../types/trace';

interface WarpSimtViewProps {
  bundle: VizBundle;
  theme: 'light' | 'dark';
  onJumpToInst: (inst: PipelineInst) => void;
  onJumpToWarp: (gw: number) => void;
}

export function WarpSimtView({
  bundle,
  theme,
  onJumpToInst,
  onJumpToWarp,
}: WarpSimtViewProps) {
  const [selectedGw, setSelectedGw] = useState<number>(bundle.warps[0]?.gw ?? 0);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{
    x: number;
    y: number;
    inst: PipelineInst;
    lane: number;
    active: boolean;
  } | null>(null);

  const effectiveGw = useMemo(
    () =>
      bundle.warps.some((w) => w.gw === selectedGw)
        ? selectedGw
        : (bundle.warps[0]?.gw ?? 0),
    [bundle.warps, selectedGw],
  );

  const warpInsts = useMemo(
    () => bundle.insts.filter((i) => !i.flushed && i.gw === effectiveGw),
    [bundle.insts, effectiveGw],
  );
  const selectedWarp = useMemo(
    () => bundle.warps.find((w) => w.gw === effectiveGw) ?? bundle.warps[0],
    [bundle.warps, effectiveGw],
  );

  // Draw 32-lane SIMT Activity Matrix Canvas
  useEffect(() => {
    const canvas = heatmapRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width));
    const leftPad = 56;
    const rightPad = 14;
    const topPad = 24;
    const bottomPad = 22;
    const rowH = 10;
    const h = topPad + 32 * rowH + bottomPad;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isDark = theme === 'dark';
    const bg = isDark ? '#11161d' : '#ffffff';
    const muted = isDark ? '#8b949e' : '#475569';
    const ink = isDark ? '#e6edf3' : '#0f172a';
    const grid = isDark ? '#242c37' : '#e2e8f0';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const plotW = Math.max(40, w - leftPad - rightPad);
    const nInst = warpInsts.length;

    // Lane Y-axis labels
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textBaseline = 'middle';
    for (let lane = 0; lane < 32; lane += 4) {
      const y = topPad + lane * rowH + rowH / 2;
      ctx.fillStyle = muted;
      ctx.fillText(`T${String(lane).padStart(2, '0')}`, 10, y);
    }
    ctx.fillStyle = ink;
    ctx.font = 'bold 11px Inter, sans-serif';
    ctx.fillText(
      `Warp W${String(effectiveGw).padStart(2, '0')} (${nInst} issued insts × 32 SIMT lanes)`,
      leftPad,
      12,
    );

    if (nInst > 0) {
      const colW = plotW / nInst;
      for (let col = 0; col < nInst; col++) {
        const inst = warpInsts[col];
        const x = leftPad + col * colW;
        const cw = Math.max(1, colW - (colW > 4 ? 0.6 : 0));
        const mask = inst.activeMask >>> 0;
        for (let lane = 0; lane < 32; lane++) {
          const active = ((mask >>> lane) & 1) === 1;
          ctx.fillStyle = active
            ? '#16a34a'
            : isDark
              ? 'rgba(239, 68, 68, 0.72)'
              : 'rgba(220, 38, 38, 0.68)';
          ctx.fillRect(x, topPad + lane * rowH, cw, rowH - 1);
        }
      }

      // X-axis instruction index ticks
      ctx.fillStyle = muted;
      ctx.font = '10px "JetBrains Mono", monospace';
      const step = Math.max(1, Math.ceil(nInst / 8));
      for (let idx = 0; idx < nInst; idx += step) {
        const x = leftPad + idx * colW;
        ctx.fillText(`i${idx}`, x, h - 10);
      }
    }

    ctx.strokeStyle = grid;
    ctx.strokeRect(leftPad, topPad, plotW, 32 * rowH);
  }, [warpInsts, effectiveGw, theme]);

  const handleHeatmapMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = heatmapRef.current;
    if (!canvas || warpInsts.length === 0) {
      setHoverInfo(null);
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const leftPad = 56;
    const rightPad = 14;
    const topPad = 24;
    const rowH = 10;
    const plotW = Math.max(1, rect.width - leftPad - rightPad);
    if (x < leftPad || x > leftPad + plotW || y < topPad || y >= topPad + 32 * rowH) {
      setHoverInfo(null);
      return;
    }
    const col = Math.min(
      warpInsts.length - 1,
      Math.max(0, Math.floor(((x - leftPad) / plotW) * warpInsts.length)),
    );
    const lane = Math.min(31, Math.max(0, Math.floor((y - topPad) / rowH)));
    const inst = warpInsts[col];
    const active = (((inst.activeMask >>> 0) >>> lane) & 1) === 1;
    setHoverInfo({ x: e.clientX, y: e.clientY, inst, lane, active });
  };

  const cycMin = bundle.meta.cycleMin;
  const cycSpan = Math.max(1, bundle.meta.cycleMax - cycMin);
  const maxLaneDeg =
    selectedWarp?.laneDegrees ? Math.max(1, ...selectedWarp.laneDegrees) : 1;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* Multi-Warp Execution Timeline & Stall Breakdown */}
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            Warp Execution Lifetimes &amp; Stall Composition ({bundle.warps.length} warps · Skew{' '}
            {bundle.metrics.warpLifetimeSkewRatio.toFixed(2)}x)
          </h2>
          <div style={{ display: 'flex', gap: 10, fontSize: 11.5, color: 'var(--muted)' }}>
            <span className="legend-item"><span className="dot" style={{ background: '#0284c7' }} />Issue</span>
            <span className="legend-item"><span className="dot" style={{ background: '#dc2626' }} />GMEM Stall</span>
            <span className="legend-item"><span className="dot" style={{ background: '#d97706' }} />ALU/SFU Stall</span>
            <span className="legend-item"><span className="dot" style={{ background: '#9f1239' }} />Barrier/SMEM</span>
          </div>
        </div>

        <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {bundle.warps.map((w) => {
            const leftPct = Math.max(0, ((w.firstCycle - cycMin) / cycSpan) * 100);
            const widthPct = Math.max(1.5, ((w.lastCycle - w.firstCycle + 1) / cycSpan) * 100);
            const totalSlots =
              w.issuedInsts +
              w.stallDepGmem +
              w.stallDepAlu +
              w.stallDepSfu +
              w.stallDepBarrier +
              w.stallDepSmem +
              w.stallResPipe +
              w.stallResRf +
              w.stallNotSelected +
              w.stallIbufEmpty;
            const denom = Math.max(1, totalSlots);
            const isSel = w.gw === effectiveGw;
            return (
              <div
                key={w.gw}
                onClick={() => setSelectedGw(w.gw)}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '115px minmax(0, 1fr) 160px',
                  alignItems: 'center',
                  gap: 10,
                  padding: '5px 8px',
                  borderRadius: 6,
                  cursor: 'pointer',
                  background: isSel ? 'var(--accent-soft)' : 'var(--bg-subtle)',
                  border: `1px solid ${isSel ? 'var(--accent)' : 'var(--border)'}`,
                }}
              >
                <div className="mono" style={{ fontSize: 12, fontWeight: 700 }}>
                  W{String(w.gw).padStart(2, '0')} · {(w.simtEfficiency * 100).toFixed(0)}%
                  {w.minDeg !== null && (
                    <span style={{ display: 'block', fontSize: 10.5, fontWeight: 500, color: 'var(--muted)' }}>
                      deg {w.minDeg}..{w.maxDeg}
                    </span>
                  )}
                </div>

                {/* Cycle timeline span + stacked stall fill */}
                <div style={{ position: 'relative', height: 18, background: 'var(--surface)', borderRadius: 4, border: '1px solid var(--border)' }}>
                  <div
                    style={{
                      position: 'absolute',
                      left: `${leftPct}%`,
                      width: `${Math.min(100 - leftPct, widthPct)}%`,
                      top: 2,
                      bottom: 2,
                      borderRadius: 3,
                      overflow: 'hidden',
                      display: 'flex',
                    }}
                  >
                    <div style={{ width: `${(w.issuedInsts / denom) * 100}%`, background: '#0284c7' }} />
                    <div style={{ width: `${(w.stallDepGmem / denom) * 100}%`, background: '#dc2626' }} />
                    <div style={{ width: `${((w.stallDepAlu + w.stallDepSfu) / denom) * 100}%`, background: '#d97706' }} />
                    <div style={{ width: `${((w.stallDepBarrier + w.stallDepSmem) / denom) * 100}%`, background: '#9f1239' }} />
                    <div style={{ flex: 1, background: '#64748b' }} />
                  </div>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 8 }}>
                  <span className="mono" style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                    {w.lifetimeCycles.toLocaleString()} cyc
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={(e) => {
                      e.stopPropagation();
                      onJumpToWarp(w.gw);
                    }}
                  >
                    Inspect
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* 32-Lane SIMT Activity Matrix */}
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            32-Lane SIMT Activity Heatmap · Warp W{String(effectiveGw).padStart(2, '0')}
          </h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 12 }}>
            <span className="legend-item"><span className="dot" style={{ background: '#16a34a' }} />Active Lane</span>
            <span className="legend-item"><span className="dot" style={{ background: '#dc2626' }} />Masked / Divergent Lane</span>
            <span style={{ color: 'var(--muted)' }}>Click any column to inspect instruction</span>
          </div>
        </div>

        <div className="canvas-box">
          <canvas
            ref={heatmapRef}
            id="simt-heatmap-canvas"
            style={{ width: '100%', height: 366, display: 'block', cursor: 'pointer' }}
            onMouseMove={handleHeatmapMove}
            onMouseLeave={() => setHoverInfo(null)}
            onClick={() => {
              if (hoverInfo) onJumpToInst(hoverInfo.inst);
            }}
          />
          {hoverInfo && (
            <div
              className="canvas-tooltip"
              style={{
                left: Math.min(window.innerWidth - 340, hoverInfo.x + 12),
                top: Math.min(window.innerHeight - 110, hoverInfo.y + 12),
              }}
            >
              <div className="mono" style={{ fontWeight: 700 }}>
                #{hoverInfo.inst.seq} · Lane T{String(hoverInfo.lane).padStart(2, '0')} (
                {hoverInfo.active ? 'ACTIVE' : 'MASKED'})
              </div>
              <div className="mono" style={{ fontSize: 11.5, color: 'var(--accent-ink)' }}>
                {hoverInfo.inst.pc} · {hoverInfo.inst.activeCnt}/32 active · cyc {hoverInfo.inst.issueCyc}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                {hoverInfo.inst.ptx}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* EDA Net-to-Warp Degree Mapper (when manifest nets exist) */}
      {selectedWarp?.laneDegrees && (
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              EDA Net-Degree Assignment · Warp W{String(effectiveGw).padStart(2, '0')} (deg{' '}
              {selectedWarp.minDeg}..{selectedWarp.maxDeg}, mean {selectedWarp.meanDeg})
            </h2>
            <span style={{ fontSize: 12, color: 'var(--muted)' }}>
              Each bar corresponds to Thread Lane 0–31 above: longer bars force sibling lanes into masked tail loops
            </span>
          </div>
          <div className="panel-body">
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(32, minmax(0, 1fr))',
                alignItems: 'end',
                gap: 3,
                height: 120,
                paddingTop: 12,
              }}
            >
              {selectedWarp.laneDegrees.map((deg, lane) => {
                const nid = selectedWarp.laneOrigNetIds?.[lane] ?? lane;
                const hPct = Math.max(4, Math.round((deg / maxLaneDeg) * 100));
                const highSkew = selectedWarp.minDeg !== null && deg > selectedWarp.minDeg * 2;
                return (
                  <div
                    key={lane}
                    title={`Lane T${lane}: Orig Net #${nid}, Degree=${deg} pins`}
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      height: '100%',
                      justifyContent: 'flex-end',
                    }}
                  >
                    <span className="mono" style={{ fontSize: 9.5, color: 'var(--muted)', marginBottom: 2 }}>
                      {deg}
                    </span>
                    <div
                      style={{
                        width: '100%',
                        height: `${hPct}%`,
                        borderRadius: '3px 3px 0 0',
                        background: highSkew ? '#dc2626' : '#0284c7',
                      }}
                    />
                    <span className="mono" style={{ fontSize: 9.5, color: 'var(--muted)', marginTop: 3 }}>
                      {lane}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
