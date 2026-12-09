import { useEffect, useRef, useState } from 'react';
import { getStageStyle, simtFillColor } from '../constants/colors';
import type { PipelineInst, VizBundle } from '../types/trace';

export type ArrowMode = 'focus' | 'all' | 'off';

interface TimelineCanvasProps {
  bundle: VizBundle;
  visibleInsts: PipelineInst[];
  viewStart: number;
  viewEnd: number;
  scrollRow: number;
  laneVisible: { l0: boolean; l1: boolean; l2: boolean; l3: boolean };
  arrowMode: ArrowMode;
  compactMode: boolean;
  relativeCycles: boolean;
  selectedKid: number | null;
  theme: 'light' | 'dark';
  onViewportChange: (newStart: number, newEnd: number) => void;
  onScrollRowChange: (newRow: number) => void;
  onSelectKid: (kid: number | null) => void;
}

interface HoverInfo {
  x: number;
  y: number;
  inst: PipelineInst;
  stageLabel: string;
}

const RULER_H = 30;
const LABEL_W_DESKTOP = 285;
const LABEL_W_MOBILE = 175;

export function TimelineCanvas({
  bundle,
  visibleInsts,
  viewStart,
  viewEnd,
  scrollRow,
  laneVisible,
  arrowMode,
  compactMode,
  relativeCycles,
  selectedKid,
  theme,
  onViewportChange,
  onScrollRowChange,
  onSelectKid,
}: TimelineCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [canvasSize, setCanvasSize] = useState({ w: 960, h: 540 });
  const [hover, setHover] = useState<HoverInfo | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const rowHeight = compactMode ? 24 : 52;
  const labelW = canvasSize.w < 680 ? LABEL_W_MOBILE : LABEL_W_DESKTOP;
  const maxVisibleRows = Math.max(4, Math.floor((canvasSize.h - RULER_H) / rowHeight));
  const clampedScrollRow = Math.max(
    0,
    Math.min(scrollRow, Math.max(0, visibleInsts.length - maxVisibleRows)),
  );

  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    vs: number;
    ve: number;
    sr: number;
  }>({ active: false, moved: false, startX: 0, startY: 0, vs: 0, ve: 0, sr: 0 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const ent of entries) {
        const w = Math.max(300, Math.floor(ent.contentRect.width));
        const h = Math.max(380, Math.min(620, Math.floor(window.innerHeight * 0.56)));
        setCanvasSize({ w, h });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Main Canvas draw loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { w, h } = canvasSize;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isDark = theme === 'dark';
    const bg = isDark ? '#11161d' : '#ffffff';
    const stripe = isDark ? '#161c24' : '#f8fafc';
    const rulerBg = isDark ? '#161b22' : '#f1f5f9';
    const gridCol = isDark ? '#242c37' : '#e2e8f0';
    const borderStrong = isDark ? '#39424f' : '#cbd5e1';
    const ink = isDark ? '#e6edf3' : '#0f172a';
    const muted = isDark ? '#8b949e' : '#475569';
    const accent = isDark ? '#38bdf8' : '#0284c7';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const plotX = labelW;
    const plotW = Math.max(80, w - plotX);
    const cycSpan = Math.max(1, viewEnd - viewStart);
    const pxPerCyc = plotW / cycSpan;
    const toX = (c: number) => plotX + (c - viewStart) * pxPerCyc;

    // 1. Cycle gridlines & Ruler background
    ctx.fillStyle = rulerBg;
    ctx.fillRect(0, 0, w, RULER_H);

    // Choose nice tick interval
    const targetTicks = Math.max(3, Math.floor(plotW / 95));
    const rawStep = cycSpan / targetTicks;
    const pow10 = Math.pow(10, Math.floor(Math.log10(Math.max(1, rawStep))));
    let step = pow10;
    if (rawStep / pow10 >= 5) step = 5 * pow10;
    else if (rawStep / pow10 >= 2) step = 2 * pow10;
    step = Math.max(1, Math.round(step));

    const baseOffset = relativeCycles ? bundle.meta.cycleMin : 0;
    const firstTick = Math.ceil(viewStart / step) * step;

    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textBaseline = 'middle';
    let lastLabelEnd = plotX;
    for (let t = firstTick; t <= viewEnd; t += step) {
      const tx = Math.round(toX(t)) + 0.5;
      if (tx < plotX || tx > w) continue;
      ctx.strokeStyle = gridCol;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, RULER_H);
      ctx.lineTo(tx, h);
      ctx.stroke();

      ctx.strokeStyle = borderStrong;
      ctx.beginPath();
      ctx.moveTo(tx, RULER_H - 6);
      ctx.lineTo(tx, RULER_H);
      ctx.stroke();

      const lbl = `${relativeCycles ? '+' : ''}${(t - baseOffset).toLocaleString()}`;
      const textX = tx + 4;
      const textW = ctx.measureText(lbl).width;
      if (textX >= lastLabelEnd && textX + textW < w - 4) {
        ctx.fillStyle = muted;
        ctx.fillText(lbl, textX, RULER_H / 2);
        lastLabelEnd = textX + textW + 14;
      }
    }

    // Ruler left header
    ctx.fillStyle = ink;
    ctx.font = 'bold 11.5px Inter, sans-serif';
    ctx.fillText(`Inst (${visibleInsts.length} matching)`, 10, RULER_H / 2);

    // Visible row slice
    const startIdx = clampedScrollRow;
    const endIdx = Math.min(visibleInsts.length, startIdx + maxVisibleRows + 1);
    const kidToRowY = new Map<number, number>();

    // Determine sub-lane heights inside row
    const activeLaneIds: ('l0' | 'l1' | 'l2' | 'l3')[] = [];
    if (laneVisible.l0) activeLaneIds.push('l0');
    if (laneVisible.l1) activeLaneIds.push('l1');
    if (laneVisible.l2) activeLaneIds.push('l2');
    if (laneVisible.l3) activeLaneIds.push('l3');
    const padY = compactMode ? 3 : 4;
    const innerH = rowHeight - padY * 2;
    const subCount = Math.max(1, activeLaneIds.length);
    const subGap = compactMode ? 1 : 2;
    const subH = Math.max(3, (innerH - subGap * (subCount - 1)) / subCount);

    // Draw rows inside plot area clipped
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, RULER_H, plotW, h - RULER_H);
    ctx.clip();

    for (let r = startIdx; r < endIdx; r++) {
      const inst = visibleInsts[r];
      const ry = RULER_H + (r - startIdx) * rowHeight;
      kidToRowY.set(inst.kid, ry);

      if (inst.kid === selectedKid) {
        ctx.fillStyle = isDark ? 'rgba(56, 189, 248, 0.14)' : 'rgba(2, 132, 199, 0.09)';
        ctx.fillRect(plotX, ry, plotW, rowHeight);
      } else if (r % 2 === 1) {
        ctx.fillStyle = stripe;
        ctx.fillRect(plotX, ry, plotW, rowHeight);
      }

      ctx.strokeStyle = gridCol;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotX, ry + rowHeight - 0.5);
      ctx.lineTo(w, ry + rowHeight - 0.5);
      ctx.stroke();

      // Skip stages completely outside visible cycles
      if (inst.retCyc < viewStart || inst.startCyc > viewEnd) continue;

      const drawStageBar = (
        x0: number,
        sy: number,
        bw: number,
        sh: number,
        fill: string,
        textColor: string,
        label: string,
        minLabelW: number,
        fontSpec: string,
      ) => {
        ctx.fillStyle = fill;
        ctx.fillRect(x0, sy, bw, sh);
        if (bw >= minLabelW && sh >= 8) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(x0, sy, bw, sh);
          ctx.clip();
          ctx.fillStyle = textColor;
          ctx.font = fontSpec;
          ctx.fillText(label, x0 + 3, sy + sh / 2 + 0.5);
          ctx.restore();
        }
      };

      let laneSlot = 0;
      if (laneVisible.l0) {
        const sy = ry + padY + laneSlot * (subH + subGap);
        for (const [s, e, stg] of inst.l0) {
          if (e < viewStart || s > viewEnd) continue;
          const x0 = Math.max(plotX, toX(s));
          const x1 = Math.min(w, toX(e));
          const bw = Math.max(1.5, x1 - x0);
          const style = getStageStyle(stg);
          drawStageBar(x0, sy, bw, subH, style.fill, style.text, stg, 20, 'bold 9.5px "JetBrains Mono", monospace');
        }
        laneSlot++;
      }

      if (laneVisible.l1) {
        const sy = ry + padY + laneSlot * (subH + subGap);
        for (const [s, e, stg] of inst.l1) {
          if (e < viewStart || s > viewEnd) continue;
          const x0 = Math.max(plotX, toX(s));
          const x1 = Math.min(w, toX(e));
          const bw = Math.max(1.5, x1 - x0);
          const style = getStageStyle(stg);
          drawStageBar(x0, sy, bw, subH, style.fill, style.text, stg, 28, 'bold 9px "JetBrains Mono", monospace');
        }
        laneSlot++;
      }

      if (laneVisible.l2) {
        const sy = ry + padY + laneSlot * (subH + subGap);
        for (const [s, e, stg] of inst.l2) {
          if (e < viewStart || s > viewEnd) continue;
          const x0 = Math.max(plotX, toX(s));
          const x1 = Math.min(w, toX(e));
          const bw = Math.max(1.5, x1 - x0);
          const style = getStageStyle(stg);
          drawStageBar(x0, sy, bw, subH, style.fill, style.text, stg, 34, 'bold 9px "JetBrains Mono", monospace');
        }
        laneSlot++;
      }

      if (laneVisible.l3) {
        const sy = ry + padY + laneSlot * (subH + subGap);
        for (const [s, e, actCnt] of inst.l3) {
          if (e < viewStart || s > viewEnd) continue;
          const x0 = Math.max(plotX, toX(s));
          const x1 = Math.min(w, toX(e));
          const bw = Math.max(1.5, x1 - x0);
          drawStageBar(x0, sy, bw, subH, simtFillColor(actCnt), '#FFFFFF', `${actCnt}/32`, 28, 'bold 9px "JetBrains Mono", monospace');
        }
      }
    }

    // 2. Bezier RAW Dependency Arrows
    if (arrowMode !== 'off') {
      const focusConsumers =
        selectedKid !== null ? new Set(bundle._consumersByKid?.get(selectedKid) || []) : null;
      const focusProducers =
        selectedKid !== null && bundle._instByKid?.get(selectedKid)
          ? new Set(bundle._instByKid.get(selectedKid)!.deps)
          : null;

      const drawArrow = (prod: PipelineInst, cons: PipelineInst, color: string, width: number) => {
        const py = kidToRowY.get(prod.kid);
        const cy = kidToRowY.get(cons.kid);
        if (py === undefined || cy === undefined) return;
        const pCyc = prod.completeCyc ?? prod.retCyc - 1;
        const cCyc = cons.execCyc ?? cons.issueCyc ?? cons.startCyc;
        const x1 = toX(pCyc);
        const y1 = py + padY + subH * 0.5;
        const x2 = toX(cCyc);
        const y2 = cy + padY + subH * 0.5;
        if ((x1 < plotX - 30 && x2 < plotX - 30) || (x1 > w + 30 && x2 > w + 30)) return;

        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        const cx = (x1 + x2) / 2;
        ctx.moveTo(x1, y1);
        ctx.bezierCurveTo(cx + 12, y1, cx - 12, y2, x2, y2);
        ctx.stroke();

        // Small arrowhead
        const angle = Math.atan2(y2 - y1, Math.max(4, x2 - x1));
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - 5 * Math.cos(angle - 0.5), y2 - 5 * Math.sin(angle - 0.5));
        ctx.lineTo(x2 - 5 * Math.cos(angle + 0.5), y2 - 5 * Math.sin(angle + 0.5));
        ctx.closePath();
        ctx.fill();
      };

      if (arrowMode === 'all') {
        for (let r = startIdx; r < endIdx; r++) {
          const cons = visibleInsts[r];
          if (cons.retCyc < viewStart || cons.startCyc > viewEnd) continue;
          for (const pkid of cons.deps) {
            const prod = bundle._instByKid?.get(pkid);
            if (!prod) continue;
            drawArrow(
              prod,
              cons,
              isDark ? 'rgba(148, 163, 184, 0.35)' : 'rgba(71, 85, 105, 0.28)',
              1,
            );
          }
        }
      }

      if (selectedKid !== null && bundle._instByKid?.get(selectedKid)) {
        const sel = bundle._instByKid.get(selectedKid)!;
        if (focusProducers) {
          for (const pkid of focusProducers) {
            const prod = bundle._instByKid.get(pkid);
            if (!prod) continue;
            const isColl = sel.depRegs.some((d) => d.prodKid === pkid);
            drawArrow(prod, sel, isColl ? '#dc2626' : accent, 2);
          }
        }
        if (focusConsumers) {
          for (const ckid of focusConsumers) {
            const cons = bundle._instByKid.get(ckid);
            if (!cons) continue;
            drawArrow(sel, cons, '#16a34a', 1.8);
          }
        }
      }
    }

    ctx.restore();

    // 3. Sticky Left Instruction Label Column
    ctx.fillStyle = isDark ? '#141921' : '#f8fafc';
    ctx.fillRect(0, RULER_H, labelW, h - RULER_H);

    for (let r = startIdx; r < endIdx; r++) {
      const inst = visibleInsts[r];
      const ry = RULER_H + (r - startIdx) * rowHeight;
      if (inst.kid === selectedKid) {
        ctx.fillStyle = isDark ? 'rgba(56, 189, 248, 0.18)' : 'rgba(2, 132, 199, 0.13)';
        ctx.fillRect(0, ry, labelW, rowHeight);
      }

      ctx.strokeStyle = gridCol;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, ry + rowHeight - 0.5);
      ctx.lineTo(labelW, ry + rowHeight - 0.5);
      ctx.stroke();

      // Tiny SIMT activity strip at left margin
      ctx.fillStyle = simtFillColor(inst.activeCnt);
      ctx.fillRect(0, ry + 2, 4, rowHeight - 4);

      const headerY = ry + (compactMode ? rowHeight / 2 : 14);
      ctx.fillStyle = ink;
      ctx.font = 'bold 11.5px "JetBrains Mono", monospace';
      const prefix = `#${inst.seq} W${String(inst.gw).padStart(2, '0')} ${inst.activeCnt}/32`;
      ctx.fillText(prefix, 9, headerY);

      ctx.fillStyle = accent;
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText(inst.pc, labelW - 56, headerY);

      if (!compactMode) {
        ctx.fillStyle = muted;
        ctx.font = '11px "JetBrains Mono", monospace';
        const snippet = (inst.ptx || inst.op).slice(0, labelW < 220 ? 22 : 34);
        ctx.fillText(snippet, 9, ry + 34);
      }
    }

    // Borders
    ctx.strokeStyle = borderStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(labelW + 0.5, 0);
    ctx.lineTo(labelW + 0.5, h);
    ctx.moveTo(0, RULER_H + 0.5);
    ctx.lineTo(w, RULER_H + 0.5);
    ctx.stroke();
  }, [
    bundle,
    visibleInsts,
    viewStart,
    viewEnd,
    clampedScrollRow,
    maxVisibleRows,
    laneVisible,
    arrowMode,
    compactMode,
    relativeCycles,
    selectedKid,
    theme,
    canvasSize,
    labelW,
    rowHeight,
  ]);

  const hitTestRow = (clientY: number): PipelineInst | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const y = clientY - rect.top;
    if (y < RULER_H) return null;
    const rowIdx = clampedScrollRow + Math.floor((y - RULER_H) / rowHeight);
    return visibleInsts[rowIdx] ?? null;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (e.ctrlKey || e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const px = Math.max(0, e.clientX - rect.left - labelW);
      const plotW = Math.max(1, rect.width - labelW);
      const span = Math.max(20, viewEnd - viewStart);
      if (e.ctrlKey || e.shiftKey) {
        const factor = e.deltaY > 0 ? 1.2 : 0.82;
        const nextSpan = Math.max(
          25,
          Math.min(bundle.meta.cycleMax - bundle.meta.cycleMin + 100, Math.round(span * factor)),
        );
        const anchorCyc = viewStart + (px / plotW) * span;
        const ns = Math.round(anchorCyc - (px / plotW) * nextSpan);
        const clampedStart = Math.max(bundle.meta.cycleMin - 40, ns);
        onViewportChange(clampedStart, clampedStart + nextSpan);
      } else {
        const dCyc = Math.round((e.deltaX / plotW) * span * 0.6);
        const ns = Math.max(bundle.meta.cycleMin - 40, viewStart + dCyc);
        onViewportChange(ns, ns + span);
      }
      return;
    }

    // Vertical scroll through visibleInsts
    if (visibleInsts.length > maxVisibleRows) {
      e.preventDefault();
      const step = e.deltaY > 0 ? 3 : -3;
      const maxRow = Math.max(0, visibleInsts.length - maxVisibleRows);
      onScrollRowChange(Math.max(0, Math.min(maxRow, clampedScrollRow + step)));
    }
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    setIsDragging(true);
    dragRef.current = {
      active: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      vs: viewStart,
      ve: viewEnd,
      sr: clampedScrollRow,
    };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();

    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.hypot(dx, dy) > 4) dragRef.current.moved = true;
      if (dragRef.current.moved) {
        const plotW = Math.max(1, rect.width - labelW);
        const span = dragRef.current.ve - dragRef.current.vs;
        const dCyc = Math.round((-dx / plotW) * span);
        const ns = Math.max(bundle.meta.cycleMin - 40, dragRef.current.vs + dCyc);
        onViewportChange(ns, ns + span);

        const dRows = Math.round(-dy / rowHeight);
        const maxRow = Math.max(0, visibleInsts.length - maxVisibleRows);
        onScrollRowChange(Math.max(0, Math.min(maxRow, dragRef.current.sr + dRows)));
        setHover(null);
        return;
      }
    }

    const inst = hitTestRow(e.clientY);
    if (!inst) {
      setHover(null);
      return;
    }
    const x = e.clientX - rect.left;
    let stageLabel = inst.ptx || inst.op;
    if (x > labelW) {
      const cyc = viewStart + ((x - labelW) / Math.max(1, rect.width - labelW)) * (viewEnd - viewStart);
      const hitL1 = inst.l1.find(([s, en]) => cyc >= s && cyc <= en);
      const hitL2 = inst.l2.find(([s, en]) => cyc >= s && cyc <= en);
      const hitL0 = inst.l0.find(([s, en]) => cyc >= s && cyc <= en);
      const parts: string[] = [];
      if (hitL0) parts.push(`${hitL0[2]} [${hitL0[0]}..${hitL0[1]}]`);
      if (hitL1) parts.push(`${hitL1[2]} (${hitL1[1] - hitL1[0]}c stall)`);
      if (hitL2) parts.push(`${hitL2[2]} (${hitL2[1] - hitL2[0]}c mem)`);
      if (parts.length > 0) stageLabel = parts.join(' | ');
    }
    setHover({ x: e.clientX, y: e.clientY, inst, stageLabel });
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (dragRef.current.active && !dragRef.current.moved) {
      const inst = hitTestRow(e.clientY);
      if (inst) onSelectKid(inst.kid);
    }
    dragRef.current.active = false;
    setIsDragging(false);
  };

  return (
    <div ref={containerRef} className="canvas-box">
      <canvas
        ref={canvasRef}
        id="pipeline-timeline-canvas"
        style={{
          width: '100%',
          height: canvasSize.h,
          display: 'block',
          cursor: isDragging ? 'grabbing' : 'grab',
        }}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          dragRef.current.active = false;
          setIsDragging(false);
          setHover(null);
        }}
      />

      {hover && (
        <div
          className="canvas-tooltip"
          style={{
            left: Math.min(window.innerWidth - 370, hover.x + 14),
            top: Math.min(window.innerHeight - 130, hover.y + 14),
          }}
        >
          <div className="mono" style={{ fontWeight: 700, marginBottom: 3 }}>
            #{hover.inst.seq} · W{String(hover.inst.gw).padStart(2, '0')} · {hover.inst.pc} ·{' '}
            {hover.inst.activeCnt}/32 lanes
          </div>
          <div className="mono" style={{ fontSize: 11.5, color: 'var(--accent-ink)', marginBottom: 2 }}>
            {hover.stageLabel}
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
            {hover.inst.ptx}
          </div>
        </div>
      )}
    </div>
  );
}
