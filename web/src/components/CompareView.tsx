import { ArrowRight } from 'lucide-react';
import { useMemo } from 'react';
import type { TraceCatalogEntry, VizBundle } from '../types/trace';

interface CompareViewProps {
  catalog: TraceCatalogEntry[];
  customTraces: VizBundle[];
  loadedBundles: Map<string, VizBundle>;
  idA: string;
  idB: string;
  onSelectPair: (a: string, b: string) => void;
}

function fmtDelta(a: number, b: number, unit = '', lowerIsBetter = true): { text: string; cls: string } {
  const diff = b - a;
  const pct = a !== 0 ? (diff / a) * 100 : 0;
  const sign = diff > 0 ? '+' : '';
  const good = lowerIsBetter ? diff < 0 : diff > 0;
  const neutral = Math.abs(diff) < 1e-6;
  const cls = neutral ? '' : good ? 'kpi-delta-good' : 'kpi-delta-bad';
  const valStr = Number.isInteger(diff) ? `${sign}${diff.toLocaleString()}` : `${sign}${diff.toFixed(2)}`;
  const pctStr = a !== 0 ? ` (${sign}${pct.toFixed(1)}%)` : '';
  return { text: `${valStr}${unit}${pctStr}`, cls };
}

export function CompareView({
  catalog,
  customTraces,
  loadedBundles,
  idA,
  idB,
  onSelectPair,
}: CompareViewProps) {
  const a = loadedBundles.get(idA);
  const b = loadedBundles.get(idB);

  const presets: { id: string; label: string; a: string; b: string }[] = [
    {
      id: 'skewed_grouping',
      label: 'Skewed 512: Original vs. Degree-Grouped',
      a: 'skewed_512_orig',
      b: 'skewed_512_grouped',
    },
    {
      id: 'balanced_vs_skewed',
      label: '512 Nets: Balanced vs. Skewed',
      a: 'balanced_512_orig',
      b: 'skewed_512_orig',
    },
    {
      id: 'micro_pair',
      label: '1-Warp: Uniform vs. Skewed',
      a: 'micro_uniform',
      b: 'micro_skewed',
    },
    {
      id: 'mem_coal_pair',
      label: 'GMEM: Coalesced vs. Strided Gather',
      a: 'tc_mem_coalesced',
      b: 'tc_mem_strided_gather',
    },
    {
      id: 'sm90_skewed_pair',
      label: 'SM90 Skewed: Orig vs. Grouped (Mem Contention)',
      a: 'sm90_skewed',
      b: 'sm90_skewed_grouped',
    },
    {
      id: 'sm90_fft_pair',
      label: 'SM90 ISPD2015 FFT: Orig vs. Grouped',
      a: 'sm90_fft_sample256',
      b: 'sm90_fft_sample256_grouped',
    },
    {
      id: 'xplace_split_pair',
      label: 'XPlace Split: Stage 1 (Bounds) vs. Stage 3 (Grad)',
      a: 'split_bounds',
      b: 'split_gradient',
    },
  ];

  const allOptions = [
    ...catalog.map((c) => ({ id: c.id, title: c.title })),
    ...customTraces.map((c) => ({ id: c.id, title: c.title })),
  ];

  const pcDeltas = useMemo(() => {
    if (!a || !b) return [];
    const mapB = new Map(b.pcs.map((p) => [p.pc, p]));
    const rows: {
      pc: string;
      ptx: string;
      stallsA: number;
      stallsB: number;
      delta: number;
    }[] = [];
    for (const pa of a.pcs) {
      const pb = mapB.get(pa.pc);
      const sa = pa.stallDepGmem + pa.stallDepAlu + pa.stallDepOther + pa.stallRes + pa.ldstStall;
      const sb = pb ? pb.stallDepGmem + pb.stallDepAlu + pb.stallDepOther + pb.stallRes + pb.ldstStall : 0;
      if (sa > 0 || sb > 0) {
        rows.push({ pc: pa.pc, ptx: pa.ptx, stallsA: sa, stallsB: sb, delta: sb - sa });
      }
    }
    return rows.sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta)).slice(0, 12);
  }, [a, b]);

  const maxWarpLife = useMemo(() => {
    if (!a || !b) return 1;
    return Math.max(
      1,
      ...a.warps.map((w) => w.lifetimeCycles),
      ...b.warps.map((w) => w.lifetimeCycles),
    );
  }, [a, b]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* Pair & Preset Bar */}
      <div className="toolbar">
        <div className="toolbar-group">
          <label htmlFor="compare-select-a" className="select-label">
            Baseline (A)
          </label>
          <select
            id="compare-select-a"
            className="search-input"
            style={{ minWidth: 220 }}
            value={idA}
            onChange={(e) => onSelectPair(e.target.value, idB)}
          >
            {allOptions.map((o) => (
              <option key={o.id} value={o.id}>
                {o.title}
              </option>
            ))}
          </select>

          <ArrowRight size={14} style={{ color: 'var(--muted)' }} />

          <label htmlFor="compare-select-b" className="select-label">
            Candidate (B)
          </label>
          <select
            id="compare-select-b"
            className="search-input"
            style={{ minWidth: 220 }}
            value={idB}
            onChange={(e) => onSelectPair(idA, e.target.value)}
          >
            {allOptions.map((o) => (
              <option key={o.id} value={o.id}>
                {o.title}
              </option>
            ))}
          </select>
        </div>

        <div className="toolbar-group" style={{ marginLeft: 'auto' }}>
          {presets.map((p) => (
            <button
              key={p.id}
              id={`preset-${p.id}`}
              type="button"
              className={`chip ${idA === p.a && idB === p.b ? 'active' : ''}`}
              onClick={() => onSelectPair(p.a, p.b)}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {!a || !b ? (
        <div className="panel">
          <div className="panel-body" style={{ color: 'var(--muted)' }}>
            Loading selected comparison traces...
          </div>
        </div>
      ) : (
        <>
          {/* Delta KPI Cards */}
          <div className="kpi-strip">
            {(() => {
              const effDiff = (b.metrics.simtEfficiency - a.metrics.simtEfficiency) * 100;
              const effSign = effDiff > 0 ? '+' : '';
              const dInst = fmtDelta(a.metrics.issuedWarpInsts, b.metrics.issuedWarpInsts, '', true);
              const dInact = fmtDelta(a.metrics.inactiveLaneSlots, b.metrics.inactiveLaneSlots, '', true);
              const dStall = fmtDelta(a.metrics.stallCyclesTotal, b.metrics.stallCyclesTotal, 'c', true);
              const dGmem = fmtDelta(a.metrics.stallDepGmem, b.metrics.stallDepGmem, 'c', true);
              const dCyc = fmtDelta(a.meta.kernelCycles, b.meta.kernelCycles, 'c', true);
              const dMed = fmtDelta(a.metrics.warpLifetimeMedian, b.metrics.warpLifetimeMedian, 'c', true);
              const dSec = fmtDelta(a.metrics.sectorsPerGmemLoad, b.metrics.sectorsPerGmemLoad, '', true);
              return (
                <>
                  <div className="kpi-card">
                    <span className="kpi-label">SIMT Efficiency (A → B)</span>
                    <span className={`kpi-value mono ${effDiff > 0 ? 'kpi-delta-good' : effDiff < 0 ? 'kpi-delta-bad' : ''}`}>
                      {(a.metrics.simtEfficiency * 100).toFixed(1)}% → {(b.metrics.simtEfficiency * 100).toFixed(1)}%
                    </span>
                    <span className="kpi-sub mono">{effSign}{effDiff.toFixed(2)} pp</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Issued Warp Insts</span>
                    <span className="kpi-value mono">
                      {a.metrics.issuedWarpInsts.toLocaleString()} → {b.metrics.issuedWarpInsts.toLocaleString()}
                    </span>
                    <span className={`kpi-sub mono ${dInst.cls}`}>{dInst.text}</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Inactive Divergent Slots</span>
                    <span className="kpi-value mono">
                      {a.metrics.inactiveLaneSlots.toLocaleString()} → {b.metrics.inactiveLaneSlots.toLocaleString()}
                    </span>
                    <span className={`kpi-sub mono ${dInact.cls}`}>{dInact.text}</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Total Scheduler Stalls</span>
                    <span className="kpi-value mono">
                      {a.metrics.stallCyclesTotal.toLocaleString()} → {b.metrics.stallCyclesTotal.toLocaleString()}
                    </span>
                    <span className={`kpi-sub mono ${dStall.cls}`}>{dStall.text}</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">DEP_GMEM Stalls</span>
                    <span className="kpi-value mono">
                      {a.metrics.stallDepGmem.toLocaleString()} → {b.metrics.stallDepGmem.toLocaleString()}
                    </span>
                    <span className={`kpi-sub mono ${dGmem.cls}`}>{dGmem.text}</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Median Warp Life / Makespan</span>
                    <span className="kpi-value mono">
                      {a.metrics.warpLifetimeMedian} → {b.metrics.warpLifetimeMedian} cyc
                    </span>
                    <span className={`kpi-sub mono ${dMed.cls}`}>
                      {dMed.text} · makespan {dCyc.text} · {dSec.text} sec/ld
                    </span>
                  </div>
                </>
              );
            })()}
          </div>

          {/* Stacked Stall Breakdown Comparison */}
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Stall Cycle Breakdown Comparison (A vs. B)</h2>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, fontSize: 11.5, color: 'var(--muted)' }}>
                <span className="legend-item"><span className="dot" style={{ background: '#dc2626' }} />GMEM Dep</span>
                <span className="legend-item"><span className="dot" style={{ background: '#d97706' }} />ALU/SFU Dep</span>
                <span className="legend-item"><span className="dot" style={{ background: '#9f1239' }} />SMEM / Barrier</span>
                <span className="legend-item"><span className="dot" style={{ background: '#0284c7' }} />Res / Arb / IBuf</span>
              </div>
            </div>
            <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {(['Baseline A', 'Candidate B'] as const).map((lbl, idx) => {
                const tr = idx === 0 ? a : b;
                const m = tr.metrics;
                const maxStall = Math.max(1, a.metrics.stallCyclesTotal, b.metrics.stallCyclesTotal);
                const totalW = (m.stallCyclesTotal / maxStall) * 100;
                const tot = Math.max(1, m.stallCyclesTotal);
                const gPct = (m.stallDepGmem / tot) * 100;
                const aPct = ((m.stallDepAlu + m.stallDepSfu) / tot) * 100;
                const bPct = ((m.stallDepSmem + m.stallDepBarrier + m.stallDepOther) / tot) * 100;
                const rPct = Math.max(0, 100 - gPct - aPct - bPct);
                return (
                  <div
                    key={lbl}
                    style={{ display: 'grid', gridTemplateColumns: '260px 1fr 120px', gap: 10, alignItems: 'center' }}
                  >
                    <span className="mono" style={{ fontSize: 12, fontWeight: 700, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {lbl}: {tr.meta.workload} ({tr.meta.order})
                    </span>
                    <div style={{ height: 18, background: 'var(--bg-subtle)', borderRadius: 4, overflow: 'hidden', border: '1px solid var(--border)' }}>
                      <div style={{ width: `${totalW}%`, height: '100%', display: 'flex' }}>
                        <div style={{ width: `${gPct}%`, background: '#dc2626' }} title={`GMEM ${m.stallDepGmem}`} />
                        <div style={{ width: `${aPct}%`, background: '#d97706' }} title={`ALU/SFU ${m.stallDepAlu + m.stallDepSfu}`} />
                        <div style={{ width: `${bPct}%`, background: '#9f1239' }} title={`SMEM/BAR ${m.stallDepSmem + m.stallDepBarrier}`} />
                        <div style={{ width: `${rPct}%`, background: '#0284c7' }} title="Res/Arb" />
                      </div>
                    </div>
                    <span className="mono" style={{ textAlign: 'right', fontSize: 12 }}>
                      {m.stallCyclesTotal.toLocaleString()} cyc
                    </span>
                  </div>
                );
              })}
            </div>
          </section>

          <div className="grid-2">
            {/* Per-Warp Comparison Chart */}
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Per-Warp SIMT Efficiency &amp; Lifetime (A vs. B)</h2>
              </div>
              <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 420, overflowY: 'auto' }}>
                {Array.from({ length: Math.max(a.warps.length, b.warps.length) }, (_, idx) => {
                  const wa = a.warps[idx];
                  const wb = b.warps[idx];
                  const effA = wa ? wa.simtEfficiency * 100 : 0;
                  const effB = wb ? wb.simtEfficiency * 100 : 0;
                  const lifeA = wa ? (wa.lifetimeCycles / maxWarpLife) * 100 : 0;
                  const lifeB = wb ? (wb.lifetimeCycles / maxWarpLife) * 100 : 0;
                  return (
                    <div
                      key={idx}
                      style={{
                        display: 'grid',
                        gridTemplateColumns: '52px 1fr 1fr',
                        gap: 10,
                        alignItems: 'center',
                        fontSize: 11.5,
                        padding: '4px 0',
                        borderBottom: '1px solid var(--border)',
                      }}
                    >
                      <strong className="mono">W{String(idx).padStart(2, '0')}</strong>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }} className="mono">
                          <span>Eff A/B</span>
                          <span>
                            {effA.toFixed(0)}% → {effB.toFixed(0)}%
                          </span>
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                          <div style={{ height: 6, background: 'var(--bg-subtle)', borderRadius: 2 }}>
                            <div style={{ width: `${effA}%`, height: '100%', background: '#94a3b8', borderRadius: 2 }} />
                          </div>
                          <div style={{ height: 6, background: 'var(--bg-subtle)', borderRadius: 2 }}>
                            <div style={{ width: `${effB}%`, height: '100%', background: '#16a34a', borderRadius: 2 }} />
                          </div>
                        </div>
                      </div>

                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }} className="mono">
                          <span>Life A/B</span>
                          <span>
                            {wa?.lifetimeCycles ?? 0} → {wb?.lifetimeCycles ?? 0}c
                          </span>
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                          <div style={{ height: 6, background: 'var(--bg-subtle)', borderRadius: 2 }}>
                            <div style={{ width: `${lifeA}%`, height: '100%', background: '#94a3b8', borderRadius: 2 }} />
                          </div>
                          <div style={{ height: 6, background: 'var(--bg-subtle)', borderRadius: 2 }}>
                            <div style={{ width: `${lifeB}%`, height: '100%', background: '#0284c7', borderRadius: 2 }} />
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Top PC Stall Delta Table */}
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Largest Per-PC Stall Deltas (B − A)</h2>
              </div>
              <div className="table-wrap" style={{ maxHeight: 420 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>PC</th>
                      <th>PTX</th>
                      <th className="num">A Stalls</th>
                      <th className="num">B Stalls</th>
                      <th className="num">Delta</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pcDeltas.map((r) => (
                      <tr key={r.pc}>
                        <td className="mono" style={{ fontWeight: 700 }}>{r.pc}</td>
                        <td className="mono" style={{ maxWidth: 210, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {r.ptx}
                        </td>
                        <td className="num mono">{r.stallsA.toLocaleString()}</td>
                        <td className="num mono">{r.stallsB.toLocaleString()}</td>
                        <td className={`num mono ${r.delta < 0 ? 'kpi-delta-good' : r.delta > 0 ? 'kpi-delta-bad' : ''}`}>
                          {r.delta > 0 ? '+' : ''}
                          {r.delta.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
