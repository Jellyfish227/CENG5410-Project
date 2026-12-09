import { useEffect, useRef } from 'react';
import type { PipelineInst } from '../types/trace';

interface MinimapBarProps {
  insts: PipelineInst[];
  cycleMin: number;
  cycleMax: number;
  viewStart: number;
  viewEnd: number;
  theme: 'light' | 'dark';
  onViewportChange: (newStart: number, newEnd: number) => void;
}

export function MinimapBar({
  insts,
  cycleMin,
  cycleMax,
  viewStart,
  viewEnd,
  theme,
  onViewportChange,
}: MinimapBarProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragModeRef = useRef<'none' | 'move' | 'left' | 'right'>('none');
  const dragStartRef = useRef({ x: 0, vs: 0, ve: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = 44;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isDark = theme === 'dark';
    ctx.fillStyle = isDark ? '#11161d' : '#f1f5f9';
    ctx.fillRect(0, 0, w, h);

    const span = Math.max(1, cycleMax - cycleMin);
    const bins = Math.min(260, Math.max(60, Math.floor(w / 4)));
    const issueBin = new Float32Array(bins);
    const stallBin = new Float32Array(bins);
    const memBin = new Float32Array(bins);

    for (const inst of insts) {
      const iCyc = inst.issueCyc ?? inst.startCyc;
      const b0 = Math.min(bins - 1, Math.max(0, Math.floor(((iCyc - cycleMin) / span) * bins)));
      issueBin[b0] += 1;
      for (const [ss, se] of inst.l1) {
        const s0 = Math.min(bins - 1, Math.max(0, Math.floor(((ss - cycleMin) / span) * bins)));
        const s1 = Math.min(bins - 1, Math.max(s0, Math.floor(((se - cycleMin) / span) * bins)));
        for (let b = s0; b <= s1; b++) stallBin[b] += 1;
      }
      if (inst.l2.some((x) => x[2] === 'DRAM_MISS')) {
        memBin[b0] += 1;
      }
    }

    let maxVal = 1;
    for (let b = 0; b < bins; b++) {
      maxVal = Math.max(maxVal, issueBin[b] + stallBin[b] * 0.45);
    }

    const bw = w / bins;
    for (let b = 0; b < bins; b++) {
      const x = b * bw;
      const issH = (issueBin[b] / maxVal) * (h - 8);
      const stlH = ((stallBin[b] * 0.45) / maxVal) * (h - 8);
      if (stlH > 0.5) {
        ctx.fillStyle = isDark ? 'rgba(239, 68, 68, 0.55)' : 'rgba(220, 38, 38, 0.42)';
        ctx.fillRect(x, h - stlH, Math.max(1, bw - 0.5), stlH);
      }
      if (issH > 0.5) {
        ctx.fillStyle = isDark ? 'rgba(56, 189, 248, 0.72)' : 'rgba(2, 132, 199, 0.65)';
        ctx.fillRect(x, h - stlH - issH, Math.max(1, bw - 0.5), issH);
      }
      if (memBin[b] > 0) {
        ctx.fillStyle = '#ea580c';
        ctx.fillRect(x, 2, Math.max(1, bw - 0.5), 3);
      }
    }

    // Viewport brush
    const vx0 = ((viewStart - cycleMin) / span) * w;
    const vx1 = ((viewEnd - cycleMin) / span) * w;
    const vw = Math.max(8, vx1 - vx0);

    ctx.fillStyle = isDark ? 'rgba(15, 23, 42, 0.45)' : 'rgba(248, 250, 252, 0.55)';
    ctx.fillRect(0, 0, vx0, h);
    ctx.fillRect(vx0 + vw, 0, w - (vx0 + vw), h);

    ctx.strokeStyle = isDark ? '#38bdf8' : '#0284c7';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(vx0 + 0.75, 1, Math.max(6, vw - 1.5), h - 2);
  }, [insts, cycleMin, cycleMax, viewStart, viewEnd, theme]);

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const w = Math.max(1, rect.width);
    const span = Math.max(1, cycleMax - cycleMin);
    const vx0 = ((viewStart - cycleMin) / span) * w;
    const vx1 = ((viewEnd - cycleMin) / span) * w;

    if (Math.abs(x - vx0) < 7) {
      dragModeRef.current = 'left';
    } else if (Math.abs(x - vx1) < 7) {
      dragModeRef.current = 'right';
    } else if (x >= vx0 && x <= vx1) {
      dragModeRef.current = 'move';
    } else {
      // Jump center to click position
      const viewSpan = viewEnd - viewStart;
      const clickCyc = cycleMin + (x / w) * span;
      let ns = Math.round(clickCyc - viewSpan / 2);
      ns = Math.max(cycleMin, Math.min(cycleMax - viewSpan, ns));
      onViewportChange(ns, Math.min(cycleMax, ns + viewSpan));
      dragModeRef.current = 'move';
      dragStartRef.current = { x, vs: ns, ve: Math.min(cycleMax, ns + viewSpan) };
      return;
    }
    dragStartRef.current = { x, vs: viewStart, ve: viewEnd };
  };

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (dragModeRef.current === 'none' || !canvasRef.current) return;
      const rect = canvasRef.current.getBoundingClientRect();
      const dx = e.clientX - rect.left - dragStartRef.current.x;
      const dCyc = Math.round((dx / Math.max(1, rect.width)) * (cycleMax - cycleMin));
      const { vs, ve } = dragStartRef.current;
      const minWin = 20;
      if (dragModeRef.current === 'move') {
        const win = ve - vs;
        const ns = Math.max(cycleMin, Math.min(cycleMax - win, vs + dCyc));
        onViewportChange(ns, ns + win);
      } else if (dragModeRef.current === 'left') {
        const ns = Math.max(cycleMin, Math.min(ve - minWin, vs + dCyc));
        onViewportChange(ns, ve);
      } else if (dragModeRef.current === 'right') {
        const ne = Math.min(cycleMax, Math.max(vs + minWin, ve + dCyc));
        onViewportChange(vs, ne);
      }
    };
    const onUp = () => {
      dragModeRef.current = 'none';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [cycleMin, cycleMax, onViewportChange]);

  return (
    <div style={{ borderBottom: '1px solid var(--border)', position: 'relative' }}>
      <canvas
        ref={canvasRef}
        id="timeline-minimap"
        style={{ width: '100%', height: 44, display: 'block', cursor: 'ew-resize' }}
        onMouseDown={handleMouseDown}
        title="Click or drag to pan/resize visible cycle viewport"
      />
    </div>
  );
}
