import { Check, Copy, RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { VizBundle } from '../types/trace';

interface PprofViewProps {
  bundle: VizBundle;
  onJumpToPc: (pcHex: string) => void;
  onJumpToWarp: (gw: number) => void;
}

type ProfileMode = 'stall_attribution' | 'warp_slots';
type StallSampleType = 'total' | 'gmem' | 'alu' | 'other' | 'res';
type WarpSampleType = 'inactive' | 'active' | 'issued';

interface FlameNode {
  id: string;
  label: string;
  sublabel?: string;
  value: number;
  color: string;
  pc?: string;
  gw?: number;
  children: FlameNode[];
}

export function PprofView({ bundle, onJumpToPc, onJumpToWarp }: PprofViewProps) {
  const [profileMode, setProfileMode] = useState<ProfileMode>('stall_attribution');
  const [stallMetric, setStallMetric] = useState<StallSampleType>('total');
  const [warpMetric, setWarpMetric] = useState<WarpSampleType>('inactive');
  const [zoomNodeId, setZoomNodeId] = useState<string>('root');
  const [searchTerm, setSearchTerm] = useState('');
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [hoverFrame, setHoverFrame] = useState<{
    x: number;
    y: number;
    label: string;
    value: number;
    pct: number;
    sublabel?: string;
  } | null>(null);

  const rootTree = useMemo<FlameNode>(() => {
    if (profileMode === 'stall_attribution') {
      const edgesByCons = new Map<string, typeof bundle.stallEdges>();
      for (const e of bundle.stallEdges) {
        if (!edgesByCons.has(e.consumerPc)) edgesByCons.set(e.consumerPc, []);
        edgesByCons.get(e.consumerPc)!.push(e);
      }

      const categories: Record<string, { label: string; color: string; children: FlameNode[]; value: number }> = {
        DEP_GMEM: { label: 'DEP_GMEM', color: '#dc2626', children: [], value: 0 },
        DEP_ALU: { label: 'DEP_ALU / SFU', color: '#d97706', children: [], value: 0 },
        DEP_OTHER: { label: 'DEP_SMEM / BAR / OTHER', color: '#9f1239', children: [], value: 0 },
        RES_LDST: { label: 'RES_PIPE_RF_LDST', color: '#0284c7', children: [], value: 0 },
        NOT_SEL: { label: 'SCHED_NOT_SELECTED', color: '#64748b', children: [], value: 0 },
      };

      for (const p of bundle.pcs) {
        const gVal = stallMetric === 'total' || stallMetric === 'gmem' ? p.stallDepGmem : 0;
        const aVal = stallMetric === 'total' || stallMetric === 'alu' ? p.stallDepAlu : 0;
        const oVal = stallMetric === 'total' || stallMetric === 'other' ? p.stallDepOther : 0;
        const rVal = stallMetric === 'total' || stallMetric === 'res' ? p.stallRes + p.ldstStall : 0;
        const nVal = stallMetric === 'total' || stallMetric === 'res' ? p.stallNotSelected : 0;

        const addPcChild = (catKey: string, val: number, edgeTypeFilter?: string) => {
          if (val <= 0) return;
          const cat = categories[catKey];
          cat.value += val;
          const edges = (edgesByCons.get(p.pc) || []).filter((e) =>
            edgeTypeFilter ? e.producerType === edgeTypeFilter : true,
          );
          const edgeChildren: FlameNode[] = edges.slice(0, 6).map((e, idx) => ({
            id: `${catKey}:${p.pc}:${e.producerPc}:${idx}`,
            label: `WAIT_ON ${e.producerType} ${e.producerPc}`,
            sublabel: `Producer ${e.producerPc} -> Consumer ${p.pc}`,
            value: e.stallCycles,
            color: e.producerType === 'MEM_GLOBAL' ? '#ef4444' : '#f59e0b',
            pc: e.producerPc,
            children: [],
          }));
          cat.children.push({
            id: `${catKey}:${p.pc}`,
            label: `${p.pc} [${p.op}] ${p.ptx.slice(0, 28)}`,
            sublabel: p.ptx,
            value: val,
            color: cat.color,
            pc: p.pc,
            children: edgeChildren,
          });
        };

        addPcChild('DEP_GMEM', gVal, 'MEM_GLOBAL');
        addPcChild('DEP_ALU', aVal, 'SP_INT');
        addPcChild('DEP_OTHER', oVal);
        addPcChild('RES_LDST', rVal);
        addPcChild('NOT_SEL', nVal);
      }

      if (stallMetric === 'total' || stallMetric === 'other') {
        const pcOtherSum = bundle.pcs.reduce((s, p) => s + p.stallDepOther, 0);
        const warpOtherSum =
          bundle.metrics.stallDepBarrier +
          bundle.metrics.stallDepSmem +
          bundle.metrics.stallDepSfu +
          bundle.metrics.stallDepOther;
        const uncovered = Math.max(0, warpOtherSum - pcOtherSum);
        if (uncovered > 0) {
          categories.DEP_OTHER.value += uncovered;
          categories.DEP_OTHER.children.push({
            id: 'DEP_OTHER:BARRIER_UNATTRIBUTED',
            label:
              bundle.metrics.stallDepBarrier > 0
                ? 'CTA Barrier (__syncthreads, warp wait)'
                : 'Unattributed Dep Wait',
            value: uncovered,
            color: '#9f1239',
            children: [],
          });
        }
      }
      if (stallMetric === 'total' || stallMetric === 'res') {
        if (bundle.metrics.stallIbufEmpty > 0) {
          categories.RES_LDST.value += bundle.metrics.stallIbufEmpty;
          categories.RES_LDST.children.push({
            id: 'RES_LDST:IBUF_EMPTY',
            label: 'IBUF_EMPTY (ifetch / branch)',
            value: bundle.metrics.stallIbufEmpty,
            color: '#64748b',
            children: [],
          });
        }
      }

      const catList = Object.entries(categories)
        .filter(([, c]) => c.value > 0)
        .map(([k, c]) => ({
          id: `cat:${k}`,
          label: c.label,
          value: c.value,
          color: c.color,
          children: c.children.sort((a, b) => b.value - a.value),
        }))
        .sort((a, b) => b.value - a.value);

      const rootVal = Math.max(1, catList.reduce((s, c) => s + c.value, 0));
      return {
        id: 'root',
        label: `${bundle.meta.workload}::stalls`,
        value: rootVal,
        color: '#0369a1',
        children: catList,
      };
    } else {
      const buckets: Record<string, { label: string; color: string; children: FlameNode[]; value: number }> = {
        high_skew: { label: 'high_skew_spread>=16', color: '#dc2626', children: [], value: 0 },
        mild_skew: { label: 'mild_skew_spread<16', color: '#d97706', children: [], value: 0 },
        uniform: { label: 'uniform_or_microbench', color: '#16a34a', children: [], value: 0 },
      };

      for (const w of bundle.warps) {
        const val =
          warpMetric === 'inactive'
            ? w.inactiveLaneSlots
            : warpMetric === 'active'
              ? w.activeLaneSlots
              : w.issuedInsts;
        if (val <= 0) continue;
        const bKey =
          w.degSpread !== null
            ? w.degSpread >= 16
              ? 'high_skew'
              : w.degSpread > 0
                ? 'mild_skew'
                : 'uniform'
            : w.simtEfficiency < 0.75
              ? 'high_skew'
              : 'uniform';
        const b = buckets[bKey];
        b.value += val;
        b.children.push({
          id: `warp:${w.gw}`,
          label: `W${String(w.gw).padStart(2, '0')} (${(w.simtEfficiency * 100).toFixed(1)}% eff${w.minDeg !== null ? ` d[${w.minDeg}..${w.maxDeg}]` : ''})`,
          value: val,
          color: b.color,
          gw: w.gw,
          children: [],
        });
      }

      const bList = Object.entries(buckets)
        .filter(([, b]) => b.value > 0)
        .map(([k, b]) => ({
          id: `bucket:${k}`,
          label: b.label,
          value: b.value,
          color: b.color,
          children: b.children.sort((a, b2) => b2.value - a.value),
        }))
        .sort((a, b) => b.value - a.value);

      const rootVal = Math.max(1, bList.reduce((s, b) => s + b.value, 0));
      return {
        id: 'root',
        label: `${bundle.meta.workload}::warp_slots`,
        value: rootVal,
        color: '#0284c7',
        children: bList,
      };
    }
  }, [bundle, profileMode, stallMetric, warpMetric]);

  const zoomedNode = useMemo(() => {
    const findNode = (n: FlameNode): FlameNode | null => {
      if (n.id === zoomNodeId) return n;
      for (const c of n.children) {
        const hit = findNode(c);
        if (hit) return hit;
      }
      return null;
    };
    return findNode(rootTree) ?? rootTree;
  }, [rootTree, zoomNodeId]);

  // Flatten Flame/Icicle boxes for SVG
  const flameBoxes = useMemo(() => {
    const boxes: {
      id: string;
      depth: number;
      xPct: number;
      wPct: number;
      label: string;
      sublabel?: string;
      value: number;
      color: string;
      pc?: string;
      gw?: number;
    }[] = [];

    const walk = (node: FlameNode, depth: number, x0: number, span: number) => {
      if (span < 0.3) return;
      boxes.push({
        id: node.id,
        depth,
        xPct: x0,
        wPct: span,
        label: node.label,
        sublabel: node.sublabel,
        value: node.value,
        color: node.color,
        pc: node.pc,
        gw: node.gw,
      });
      const childSum = node.children.reduce((s, c) => s + c.value, 0);
      if (childSum <= 0 || depth >= 4) return;
      let cursor = x0;
      const norm = span / Math.max(node.value, childSum);
      for (const c of node.children) {
        const cw = c.value * norm;
        if (cw >= 0.35) walk(c, depth + 1, cursor, cw);
        cursor += cw;
      }
    };
    walk(zoomedNode, 0, 0, 100);
    return boxes;
  }, [zoomedNode]);

  // Top rows for pprof -top table
  const topRows = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (profileMode === 'stall_attribution') {
      const list = bundle.pcs
        .map((p) => {
          const val =
            stallMetric === 'total'
              ? p.stallDepGmem + p.stallDepAlu + p.stallDepOther + p.stallRes + p.ldstStall + p.stallNotSelected
              : stallMetric === 'gmem'
                ? p.stallDepGmem
                : stallMetric === 'alu'
                  ? p.stallDepAlu
                  : stallMetric === 'other'
                    ? p.stallDepOther
                    : p.stallRes + p.ldstStall + p.stallNotSelected;
          return {
            id: p.pc,
            label: `${p.pc} [${p.op}]`,
            detail: p.ptx,
            flat: val,
            pc: p.pc,
          };
        })
        .filter((r) => r.flat > 0 && (!q || r.id.includes(q) || r.detail.toLowerCase().includes(q)))
        .sort((a, b) => b.flat - a.flat);
      const tot = Math.max(1, list.reduce((s, r) => s + r.flat, 0));
      let running = 0;
      return {
        unit: 'cyc',
        total: tot,
        rows: list.slice(0, 24).map((r) => {
          running += r.flat;
          return { ...r, pct: (r.flat / tot) * 100, sumPct: (running / tot) * 100 };
        }),
      };
    } else {
      const list = bundle.warps
        .map((w) => {
          const val =
            warpMetric === 'inactive'
              ? w.inactiveLaneSlots
              : warpMetric === 'active'
                ? w.activeLaneSlots
                : w.issuedInsts;
          return {
            id: `W${String(w.gw).padStart(2, '0')}`,
            label: `GlobalWarp_W${String(w.gw).padStart(2, '0')} (SM${w.sm}.W${w.hwWarp})`,
            detail:
              w.minDeg !== null
                ? `deg ${w.minDeg}..${w.maxDeg} · mean ${w.meanDeg} · eff ${(w.simtEfficiency * 100).toFixed(1)}%`
                : `life ${w.lifetimeCycles} cyc · eff ${(w.simtEfficiency * 100).toFixed(1)}%`,
            flat: val,
            gw: w.gw,
          };
        })
        .filter((r) => r.flat > 0 && (!q || r.label.toLowerCase().includes(q) || r.detail.toLowerCase().includes(q)))
        .sort((a, b) => b.flat - a.flat);
      const tot = Math.max(1, list.reduce((s, r) => s + r.flat, 0));
      let running = 0;
      return {
        unit: warpMetric === 'issued' ? 'inst' : 'slots',
        total: tot,
        rows: list.map((r) => {
          running += r.flat;
          return { ...r, pct: (r.flat / tot) * 100, sumPct: (running / tot) * 100 };
        }),
      };
    }
  }, [bundle, profileMode, stallMetric, warpMetric, searchTerm]);

  // Producer -> Consumer Stall Dependency DAG (SVG)
  const topEdges = useMemo(
    () =>
      [...bundle.stallEdges]
        .filter((e) => e.producerPc !== '0x0')
        .sort((a, b) => b.stallCycles - a.stallCycles)
        .slice(0, 12),
    [bundle.stallEdges],
  );

  const dagLayout = useMemo(() => {
    const producers = Array.from(new Set(topEdges.map((e) => e.producerPc)));
    const consumers = Array.from(new Set(topEdges.map((e) => e.consumerPc)));
    const prodPos = new Map<string, number>();
    const consPos = new Map<string, number>();
    producers.forEach((p, idx) => prodPos.set(p, 36 + idx * 38));
    consumers.forEach((c, idx) => consPos.set(c, 36 + idx * 38));
    const h = Math.max(160, Math.max(producers.length, consumers.length) * 38 + 40);
    return { producers, consumers, prodPos, consPos, height: h };
  }, [topEdges]);

  const cliCmd =
    profileMode === 'stall_attribution'
      ? bundle.pprofCmds?.stallAttribution || 'go tool pprof -http=:8080 pprof_stall_attribution.pb.gz'
      : bundle.pprofCmds?.warpSlots || 'go tool pprof -http=:8080 pprof_warp_slots.pb.gz';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* pprof Control Bar */}
      <div className="toolbar">
        <div className="toolbar-group">
          <span className="select-label">Profile</span>
          <button
            id="pprof-mode-stall"
            type="button"
            className={`chip ${profileMode === 'stall_attribution' ? 'active' : ''}`}
            onClick={() => {
              setProfileMode('stall_attribution');
              setZoomNodeId('root');
            }}
          >
            Stall Attribution
          </button>
          <button
            id="pprof-mode-warp"
            type="button"
            className={`chip ${profileMode === 'warp_slots' ? 'active' : ''}`}
            onClick={() => {
              setProfileMode('warp_slots');
              setZoomNodeId('root');
            }}
          >
            Warp &amp; SIMT Slots
          </button>
        </div>

        <div className="toolbar-sep" />

        <div className="toolbar-group">
          <span className="select-label">Sample Type</span>
          {profileMode === 'stall_attribution' ? (
            <select
              id="pprof-sample-select"
              className="search-input"
              style={{ minWidth: 165, padding: '3px 7px' }}
              value={stallMetric}
              onChange={(e) => {
                setStallMetric(e.target.value as StallSampleType);
                setZoomNodeId('root');
              }}
            >
              <option value="total">stall_cycles (All)</option>
              <option value="gmem">dep_gmem_cycles</option>
              <option value="alu">dep_alu_cycles</option>
              <option value="other">dep_other (BAR/SMEM/SFU)</option>
              <option value="res">resource_and_sched_cycles</option>
            </select>
          ) : (
            <select
              id="pprof-sample-select"
              className="search-input"
              style={{ minWidth: 165, padding: '3px 7px' }}
              value={warpMetric}
              onChange={(e) => {
                setWarpMetric(e.target.value as WarpSampleType);
                setZoomNodeId('root');
              }}
            >
              <option value="inactive">inactive_divergence_slots</option>
              <option value="active">active_lane_slots</option>
              <option value="issued">issued_warp_insts</option>
            </select>
          )}
        </div>

        <input
          id="pprof-search"
          type="text"
          className="search-input"
          placeholder="Highlight PC / PTX / Warp..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
        />

        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 6 }}>
          <code className="meta-pill mono" style={{ maxWidth: 340, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {cliCmd}
          </code>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              void navigator.clipboard?.writeText(cliCmd);
              setCopiedCmd(true);
              setTimeout(() => setCopiedCmd(false), 1500);
            }}
          >
            {copiedCmd ? <Check size={13} /> : <Copy size={13} />}
            {copiedCmd ? 'Copied' : 'Copy CLI'}
          </button>
        </div>
      </div>

      {/* Interactive SVG Flame / Icicle Graph */}
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            Interactive Flame Graph ({zoomedNode.label} · {zoomedNode.value.toLocaleString()})
          </h2>
          {zoomNodeId !== 'root' && (
            <button
              id="pprof-reset-zoom"
              type="button"
              className="btn btn-sm"
              onClick={() => setZoomNodeId('root')}
            >
              <RotateCcw size={13} />
              Reset Zoom
            </button>
          )}
        </div>
        <div className="panel-body">
          <svg
            id="pprof-flame-svg"
            viewBox="0 0 1000 185"
            style={{ width: '100%', height: 190, display: 'block' }}
          >
            {flameBoxes.map((b) => {
              const x = b.xPct * 10;
              const w = Math.max(2, b.wPct * 10 - 1.2);
              const y = 8 + b.depth * 34;
              const matched =
                searchTerm.trim() !== '' &&
                b.label.toLowerCase().includes(searchTerm.trim().toLowerCase());
              const pct = (b.value / Math.max(1, rootTree.value)) * 100;
              return (
                <g
                  key={b.id}
                  style={{ cursor: 'pointer' }}
                  onClick={() => setZoomNodeId(b.id)}
                  onMouseMove={(e) =>
                    setHoverFrame({
                      x: e.clientX,
                      y: e.clientY,
                      label: b.label,
                      value: b.value,
                      pct,
                      sublabel: b.sublabel,
                    })
                  }
                  onMouseLeave={() => setHoverFrame(null)}
                >
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={28}
                    rx={3}
                    fill={matched ? '#eab308' : b.color}
                    fillOpacity={0.9}
                    stroke="var(--surface)"
                    strokeWidth={1}
                  />
                  {w > 56 && (
                    <text
                      x={x + 5}
                      y={y + 18}
                      fill={matched ? '#0f172a' : '#ffffff'}
                      fontSize="11.5"
                      fontFamily="JetBrains Mono, monospace"
                      fontWeight="600"
                    >
                      {b.label.slice(0, Math.floor(w / 7.5))}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
          {hoverFrame && (
            <div
              className="canvas-tooltip"
              style={{
                left: Math.min(window.innerWidth - 340, hoverFrame.x + 12),
                top: Math.min(window.innerHeight - 100, hoverFrame.y + 12),
              }}
            >
              <div className="mono" style={{ fontWeight: 700 }}>{hoverFrame.label}</div>
              <div className="mono" style={{ fontSize: 11.5, color: 'var(--accent-ink)' }}>
                {hoverFrame.value.toLocaleString()} ({hoverFrame.pct.toFixed(2)}% of total) · click to zoom
              </div>
              {hoverFrame.sublabel && (
                <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                  {hoverFrame.sublabel}
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      <div className="grid-2">
        {/* pprof -top Table */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">pprof -top Breakdown ({topRows.total.toLocaleString()} {topRows.unit})</h2>
            <span style={{ fontSize: 12, color: 'var(--muted)' }}>Click row to jump to Timeline</span>
          </div>
          <div className="table-wrap" style={{ maxHeight: 420 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th className="num">Flat</th>
                  <th className="num">Flat%</th>
                  <th className="num">Sum%</th>
                  <th>Node</th>
                  <th>Detail</th>
                </tr>
              </thead>
              <tbody>
                {topRows.rows.map((r) => (
                  <tr
                    key={r.id}
                    className="clickable"
                    onClick={() => {
                      if ('pc' in r && r.pc) onJumpToPc(r.pc);
                      else if ('gw' in r && r.gw !== undefined) onJumpToWarp(r.gw);
                    }}
                  >
                    <td className="num mono">{r.flat.toLocaleString()}</td>
                    <td className="num mono">{r.pct.toFixed(1)}%</td>
                    <td className="num mono">{r.sumPct.toFixed(1)}%</td>
                    <td className="mono" style={{ fontWeight: 700, color: 'var(--accent-ink)', whiteSpace: 'nowrap' }}>
                      {r.label}
                    </td>
                    <td className="mono" style={{ maxWidth: 240, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {r.detail}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Producer -> Consumer Dependency Stall DAG */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Producer → Consumer Stall Graph (Top {topEdges.length} Edges)</h2>
            <span style={{ fontSize: 12, color: 'var(--muted)' }}>Click PC node to filter Timeline</span>
          </div>
          <div className="panel-body">
            {topEdges.length === 0 ? (
              <div style={{ fontSize: 13, color: 'var(--muted)', padding: 16 }}>
                No scoreboard stall dependency edges recorded in this trace.
              </div>
            ) : (
              <svg
                id="pprof-dag-svg"
                viewBox={`0 0 640 ${dagLayout.height}`}
                style={{ width: '100%', height: Math.min(400, dagLayout.height), display: 'block' }}
              >
                <defs>
                  <marker id="arrow-gmem" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1 L 8 5 L 0 9 z" fill="#dc2626" />
                  </marker>
                  <marker id="arrow-alu" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1 L 8 5 L 0 9 z" fill="#d97706" />
                  </marker>
                </defs>

                <text x="16" y="16" fontSize="11.5" fontWeight="700" fill="var(--muted)">
                  PRODUCER PC
                </text>
                <text x="415" y="16" fontSize="11.5" fontWeight="700" fill="var(--muted)">
                  STALLED CONSUMER PC
                </text>

                {topEdges.map((e, idx) => {
                  const y1 = (dagLayout.prodPos.get(e.producerPc) ?? 40) + 12;
                  const y2 = (dagLayout.consPos.get(e.consumerPc) ?? 40) + 12;
                  const maxE = Math.max(1, topEdges[0].stallCycles);
                  const sw = 1.2 + (e.stallCycles / maxE) * 3.8;
                  const isGmem = e.producerType === 'MEM_GLOBAL';
                  const col = isGmem ? '#dc2626' : '#d97706';
                  return (
                    <g key={`${e.producerPc}-${e.consumerPc}-${idx}`}>
                      <path
                        d={`M 210 ${y1} C 310 ${y1}, 310 ${y2}, 410 ${y2}`}
                        fill="none"
                        stroke={col}
                        strokeOpacity={0.78}
                        strokeWidth={sw}
                        markerEnd={isGmem ? 'url(#arrow-gmem)' : 'url(#arrow-alu)'}
                      />
                      <text
                        x={310}
                        y={(y1 + y2) / 2 - 4}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontFamily="JetBrains Mono, monospace"
                        fontWeight="700"
                        fill={col}
                      >
                        {e.stallCycles.toLocaleString()}c
                      </text>
                    </g>
                  );
                })}

                {dagLayout.producers.map((pc) => {
                  const y = dagLayout.prodPos.get(pc) ?? 40;
                  const pm = bundle._pcByHex?.get(pc);
                  return (
                    <g key={`prod-${pc}`} style={{ cursor: 'pointer' }} onClick={() => onJumpToPc(pc)}>
                      <rect
                        x={16}
                        y={y}
                        width={194}
                        height={24}
                        rx={5}
                        fill="var(--bg-subtle)"
                        stroke="var(--border-strong)"
                      />
                      <text x={24} y={y + 16} fontSize="11.5" fontFamily="JetBrains Mono, monospace" fill="var(--ink)">
                        {pc} {pm?.op || ''} {pm?.ptx.slice(0, 14) || ''}
                      </text>
                    </g>
                  );
                })}

                {dagLayout.consumers.map((pc) => {
                  const y = dagLayout.consPos.get(pc) ?? 40;
                  const pm = bundle._pcByHex?.get(pc);
                  return (
                    <g key={`cons-${pc}`} style={{ cursor: 'pointer' }} onClick={() => onJumpToPc(pc)}>
                      <rect
                        x={415}
                        y={y}
                        width={210}
                        height={24}
                        rx={5}
                        fill="var(--bg-subtle)"
                        stroke="var(--border-strong)"
                      />
                      <text x={423} y={y + 16} fontSize="11.5" fontFamily="JetBrains Mono, monospace" fill="var(--ink)">
                        {pc} {pm?.op || ''} {pm?.ptx.slice(0, 15) || ''}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
