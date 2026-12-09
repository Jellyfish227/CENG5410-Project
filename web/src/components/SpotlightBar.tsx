import { Compass } from 'lucide-react';
import type { SpotlightItem, VizBundle } from '../types/trace';

interface SpotlightBarProps {
  bundle: VizBundle;
  onApplySpotlight: (spot: SpotlightItem) => void;
}

export function SpotlightBar({ bundle, onApplySpotlight }: SpotlightBarProps) {
  const m = bundle.metrics;
  const effPct = (m.simtEfficiency * 100).toFixed(1);
  const effClass =
    m.simtEfficiency >= 0.7 ? 'kpi-delta-good' : m.simtEfficiency >= 0.4 ? 'kpi-delta-warn' : 'kpi-delta-bad';

  const catLabel =
    bundle.category === 'microbench'
      ? 'Microbenchmark'
      : bundle.category === 'eda_hpwl'
        ? 'DREAMPlace HPWL'
        : bundle.category === 'sm90_xplace'
          ? 'SM90 / XPlace'
          : 'Custom Upload';

  return (
    <>
      <section className="spotlight-strip" aria-label="Test Case Overview & Spotlights">
        <div className="spotlight-left">
          <div className="spotlight-title-row">
            <span className="category-tag">{catLabel}</span>
            <strong style={{ fontSize: 13.5 }}>{bundle.title}</strong>
            <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
              grid=[{bundle.meta.gridDim.join('x')}] block=[{bundle.meta.blockDim.join('x')}]
            </span>
          </div>
          <div className="spotlight-desc">{bundle.description}</div>
        </div>

        {bundle.spotlights.length > 0 && (
          <div className="spotlight-buttons">
            <span
              style={{
                fontSize: 11.5,
                fontWeight: 700,
                color: 'var(--muted)',
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                marginRight: 2,
              }}
            >
              Spotlights:
            </span>
            {bundle.spotlights.map((sp) => (
              <button
                key={sp.id}
                id={`spotlight-${sp.id}`}
                type="button"
                className="spotlight-btn"
                title={`${sp.summary} (cycles ${sp.cycleStart}-${sp.cycleEnd})`}
                onClick={() => onApplySpotlight(sp)}
              >
                <Compass size={13} />
                <span>{sp.label}</span>
              </button>
            ))}
          </div>
        )}
      </section>

      <section className="kpi-strip" aria-label="Pipeline Summary Metrics">
        <div className="kpi-card">
          <span className="kpi-label">Kernel Duration</span>
          <span className="kpi-value mono">{bundle.meta.kernelCycles.toLocaleString()} cyc</span>
          <span className="kpi-sub">
            Cycles {bundle.meta.cycleMin.toLocaleString()}–{bundle.meta.cycleMax.toLocaleString()}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">SIMT Efficiency</span>
          <span className={`kpi-value mono ${effClass}`}>{effPct}%</span>
          <span className="kpi-sub">
            {m.inactiveLaneSlots.toLocaleString()} inactive slots
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Issued Warp Insts</span>
          <span className="kpi-value mono">{m.issuedWarpInsts.toLocaleString()}</span>
          <span className="kpi-sub">
            {m.activeWarps} warps · skew {m.warpLifetimeSkewRatio.toFixed(2)}x
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Scheduler Stalls</span>
          <span className="kpi-value mono">{m.stallCyclesTotal.toLocaleString()} cyc</span>
          <span className="kpi-sub">
            GMEM {m.stallDepGmem.toLocaleString()} · ALU/SFU{' '}
            {(m.stallDepAlu + m.stallDepSfu).toLocaleString()}
            {m.stallDepBarrier > 0 ? ` · BAR ${m.stallDepBarrier.toLocaleString()}` : ''}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Memory Sectors / Load</span>
          <span className="kpi-value mono">{m.sectorsPerGmemLoad.toFixed(2)}</span>
          <span className="kpi-sub">
            {m.gmemLoadSectors.toLocaleString()} sectors · L1 hit {(m.gmemL1HitRate * 100).toFixed(1)}%
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">LDST / RAW Edges</span>
          <span className="kpi-value mono">{m.depEdgeCount.toLocaleString()} edges</span>
          <span className="kpi-sub">
            COAL {m.ldstCoal} · BK {m.ldstBkConf} · SMEM {m.stallDepSmem}
          </span>
        </div>
      </section>
    </>
  );
}
