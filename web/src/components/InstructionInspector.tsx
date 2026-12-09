import { ArrowDownRight, ArrowUpLeft, X } from 'lucide-react';
import { useState } from 'react';
import { getStageStyle, memStatusColor } from '../constants/colors';
import type { MemTxn, PipelineInst, VizBundle } from '../types/trace';

interface InstructionInspectorProps {
  bundle: VizBundle;
  inst: PipelineInst;
  onSelectKid: (kid: number, centerOnInst?: boolean) => void;
  onClose: () => void;
}

export function InstructionInspector({
  bundle,
  inst,
  onSelectKid,
  onClose,
}: InstructionInspectorProps) {
  const [selectedLane, setSelectedLane] = useState<number | null>(null);
  const instByKid = bundle._instByKid;
  const consumers = bundle._consumersByKid?.get(inst.kid) || [];
  const warp = bundle.warps.find((w) => w.gw === inst.gw);
  const instTxns: MemTxn[] = bundle.memTxns.filter((t) => t.kid === inst.kid);

  const totalDur = Math.max(1, inst.retCyc - inst.startCyc);
  const totalStalls = inst.l1.reduce((acc, s) => acc + (s[1] - s[0]), 0);

  return (
    <aside className="inspector-card" id="instruction-inspector" aria-label="Instruction Inspector">
      <div className="panel-header">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 7, flexWrap: 'wrap' }}>
            <strong className="mono" style={{ fontSize: 13.5 }}>
              #{inst.seq} · W{String(inst.gw).padStart(2, '0')}
            </strong>
            <span className="meta-pill mono">{inst.pc}</span>
            <span className="meta-pill mono">
              {inst.op}/{inst.space}
            </span>
            {inst.flushed ? (
              <span className="meta-pill" style={{ background: 'var(--danger-soft)', color: 'var(--danger)' }}>
                Flushed
              </span>
            ) : (
              <span className="meta-pill" style={{ background: 'var(--success-soft)', color: 'var(--success)' }}>
                {totalDur} cyc
              </span>
            )}
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--muted)', marginTop: 2 }} className="mono">
            SM{inst.sm}.W{inst.hwWarp} · cyc [{inst.startCyc}..{inst.retCyc}] · pipe {inst.execUnit || inst.pipe || '—'}
          </div>
        </div>

        <button
          id="inspector-close"
          type="button"
          className="btn btn-sm btn-icon"
          onClick={onClose}
          aria-label="Close inspector"
        >
          <X size={15} />
        </button>
      </div>

      <div className="inspector-body">
        <div className="inspector-section">
          <span className="inspector-label">PTX &amp; Source Mapping</span>
          <div className="ptx-box mono">{inst.ptx || '(no PTX text recorded)'}</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, fontSize: 12, color: 'var(--muted)' }} className="mono">
            <span>out: {inst.outRegs || '-'}</span>
            <span>in: {inst.inRegs || '-'}</span>
            {inst.src && <span>src: {inst.src}</span>}
          </div>
        </div>

        <div className="inspector-section">
          <span className="inspector-label">
            32-Lane SIMT Mask ({inst.activeCnt}/32 Active · {inst.liveCnt}/32 Live)
          </span>
          <div className="lane-grid" id="inspector-lane-grid">
            {Array.from({ length: 32 }, (_, lane) => {
              const isAct = ((inst.activeMask >>> lane) & 1) === 1;
              const deg = warp?.laneDegrees ? warp.laneDegrees[lane] : null;
              const netId = warp?.laneOrigNetIds ? warp.laneOrigNetIds[lane] : null;
              const titleParts = [`Lane ${lane}: ${isAct ? 'ACTIVE' : 'MASKED'}`];
              if (deg !== null && netId !== null && netId >= 0) {
                titleParts.push(`Net #${netId} (deg=${deg})`);
              }
              return (
                <button
                  key={lane}
                  type="button"
                  className={`lane-cell clickable mono ${isAct ? 'active' : 'inactive'}`}
                  title={titleParts.join(' · ')}
                  style={
                    selectedLane === lane
                      ? { outline: '2px solid var(--accent)', outlineOffset: 1 }
                      : undefined
                  }
                  onClick={() => setSelectedLane(lane)}
                >
                  {lane}
                  {deg !== null && deg > 0 && (
                    <span style={{ display: 'block', fontSize: 9.5, fontWeight: 500, opacity: 0.9 }}>
                      d{deg}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          {selectedLane !== null && (
            <div style={{ fontSize: 12, color: 'var(--ink-secondary)' }} className="mono">
              Lane {selectedLane}: {((inst.activeMask >>> selectedLane) & 1) === 1 ? 'ACTIVE' : 'MASKED / DIVERGENT'}
              {warp?.laneDegrees && warp.laneOrigNetIds && warp.laneOrigNetIds[selectedLane] >= 0
                ? ` · Net #${warp.laneOrigNetIds[selectedLane]} (degree ${warp.laneDegrees[selectedLane]})`
                : ''}
            </div>
          )}
        </div>

        <div className="inspector-section">
          <span className="inspector-label">
            Pipeline Lifecycle &amp; Stalls ({totalStalls} stall cycles)
          </span>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {inst.l0.map(([s, e, stg], idx) => {
              const st = getStageStyle(stg);
              const d = e - s;
              const pct = Math.max(4, Math.round((d / totalDur) * 100));
              return (
                <div
                  key={`l0-${idx}`}
                  style={{ display: 'grid', gridTemplateColumns: '62px 1fr auto', alignItems: 'center', gap: 8, fontSize: 11.5 }}
                >
                  <span className="mono" style={{ fontWeight: 700, color: st.fill }}>
                    {stg}
                  </span>
                  <div style={{ background: 'var(--bg-subtle)', borderRadius: 3, height: 10, overflow: 'hidden' }}>
                    <div style={{ width: `${pct}%`, height: '100%', background: st.fill }} />
                  </div>
                  <span className="mono" style={{ textAlign: 'right', color: 'var(--muted)', whiteSpace: 'nowrap' }}>
                    {d}c ({s}..{e})
                  </span>
                </div>
              );
            })}
          </div>

          {inst.l1.length > 0 && (
            <div style={{ marginTop: 4, display: 'flex', flexDirection: 'column', gap: 4 }}>
              {inst.l1.map(([s, e, stg, det], idx) => {
                const st = getStageStyle(stg);
                return (
                  <div
                    key={`l1-${idx}`}
                    style={{
                      background: 'var(--bg-subtle)',
                      border: '1px solid var(--border)',
                      borderRadius: 5,
                      padding: '4px 8px',
                      fontSize: 11.5,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700 }}>
                      <span className="mono" style={{ color: st.fill }}>
                        {stg} · {st.label}
                      </span>
                      <span className="mono">{e - s} cyc</span>
                    </div>
                    {det && (
                      <div className="mono" style={{ color: 'var(--muted)', fontSize: 11, wordBreak: 'break-all' }}>
                        {det}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="inspector-section">
          <span className="inspector-label">
            Dependencies ({inst.deps.length} Producers → {consumers.length} Consumers)
          </span>
          {inst.depRegs.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <span style={{ fontSize: 11.5, color: 'var(--muted)' }}>
                Scoreboard RAW collisions:
              </span>
              {inst.depRegs.map((dr, idx) => {
                const prod = instByKid?.get(dr.prodKid);
                return (
                  <button
                    key={`coll-${idx}`}
                    type="button"
                    className="dep-link-btn mono"
                    onClick={() => onSelectKid(dr.prodKid, true)}
                  >
                    <span>
                      <ArrowUpLeft size={12} style={{ verticalAlign: '-2px', marginRight: 4 }} />
                      {dr.reg} ← #{prod?.seq ?? dr.prodKid} ({dr.prodType})
                    </span>
                    <span style={{ color: 'var(--muted)' }}>{prod?.pc}</span>
                  </button>
                );
              })}
            </div>
          )}

          {inst.deps.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <span style={{ fontSize: 11.5, color: 'var(--muted)' }}>Upstream Producers:</span>
              {inst.deps.slice(0, 6).map((pkid) => {
                const prod = instByKid?.get(pkid);
                if (!prod) return null;
                return (
                  <button
                    key={`prod-${pkid}`}
                    type="button"
                    className="dep-link-btn mono"
                    onClick={() => onSelectKid(pkid, true)}
                  >
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      <ArrowUpLeft size={12} style={{ verticalAlign: '-2px', marginRight: 4 }} />
                      #{prod.seq} {prod.pc} {prod.op}
                    </span>
                    <span style={{ color: 'var(--muted)', flexShrink: 0 }}>@{prod.retCyc}</span>
                  </button>
                );
              })}
            </div>
          )}

          {consumers.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <span style={{ fontSize: 11.5, color: 'var(--muted)' }}>Downstream Consumers:</span>
              {consumers.slice(0, 6).map((ckid) => {
                const cons = instByKid?.get(ckid);
                if (!cons) return null;
                return (
                  <button
                    key={`cons-${ckid}`}
                    type="button"
                    className="dep-link-btn mono"
                    onClick={() => onSelectKid(ckid, true)}
                  >
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      <ArrowDownRight size={12} style={{ verticalAlign: '-2px', marginRight: 4 }} />
                      #{cons.seq} {cons.pc} {cons.op}
                    </span>
                    <span style={{ color: 'var(--muted)', flexShrink: 0 }}>@{cons.startCyc}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {(inst.l2.length > 0 || instTxns.length > 0) && (
          <div className="inspector-section">
            <span className="inspector-label">
              Memory Events ({instTxns.length} sector txns)
            </span>
            {inst.l2.map(([s, e, stg, det], idx) => (
              <div key={`l2-${idx}`} className="ptx-box mono" style={{ fontSize: 11.5 }}>
                <strong style={{ color: getStageStyle(stg).fill }}>{stg}</strong> [{s}..{e}] ({e - s} cyc)
                {det ? <div style={{ color: 'var(--muted)', marginTop: 2 }}>{det}</div> : null}
              </div>
            ))}
            {instTxns.slice(0, 8).map((t) => (
              <div
                key={t.id}
                className="mono"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: 11.5,
                  padding: '3px 6px',
                  background: 'var(--bg-subtle)',
                  borderRadius: 4,
                }}
              >
                <span style={{ color: memStatusColor(t.status), fontWeight: 700 }}>{t.status}</span>
                <span>{t.addr}</span>
                <span>{t.latency} cyc</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
}
