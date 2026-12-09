export interface StageStyle {
  fill: string;
  text: string;
  label: string;
  lane: 0 | 1 | 2 | 3;
}

// Semantic hardware pipeline colors calibrated for readability on both light & dark themes
export const STAGE_COLORS: Record<string, StageStyle> = {
  // Lane 0: Core instruction lifecycle
  F: { fill: '#94A3B8', text: '#0F172A', label: 'I-Fetch', lane: 0 },
  D: { fill: '#64748B', text: '#FFFFFF', label: 'Decode', lane: 0 },
  SCH: { fill: '#CBD5E1', text: '#0F172A', label: 'I-Buffer Wait', lane: 0 },
  IS: { fill: '#0284C7', text: '#FFFFFF', label: 'Issue', lane: 0 },
  OC: { fill: '#0369A1', text: '#FFFFFF', label: 'Operand Collector', lane: 0 },
  X_ALU: { fill: '#2563EB', text: '#FFFFFF', label: 'Exec INT/ALU', lane: 0 },
  X_FP: { fill: '#059669', text: '#FFFFFF', label: 'Exec FP32', lane: 0 },
  X_DP: { fill: '#0D9488', text: '#FFFFFF', label: 'Exec FP64', lane: 0 },
  X_SFU: { fill: '#0E7490', text: '#FFFFFF', label: 'Exec SFU', lane: 0 },
  X_MEM: { fill: '#0F766E', text: '#FFFFFF', label: 'Exec LDST/MEM', lane: 0 },
  WB: { fill: '#334155', text: '#FFFFFF', label: 'Writeback', lane: 0 },

  // Lane 1: Scheduler & LDST stalls
  STL_GMEM: { fill: '#DC2626', text: '#FFFFFF', label: 'Scoreboard: GMEM', lane: 1 },
  STL_ALU: { fill: '#D97706', text: '#FFFFFF', label: 'Scoreboard: SP/INT', lane: 1 },
  STL_SFU: { fill: '#C2410C', text: '#FFFFFF', label: 'Scoreboard: SFU', lane: 1 },
  STL_SMEM: { fill: '#EA580C', text: '#FFFFFF', label: 'Scoreboard: SMEM', lane: 1 },
  STL_TC: { fill: '#B45309', text: '#FFFFFF', label: 'Scoreboard: Tensor', lane: 1 },
  STL_BAR: { fill: '#9F1239', text: '#FFFFFF', label: 'CTA Barrier Wait', lane: 1 },
  STL_DEP: { fill: '#E11D48', text: '#FFFFFF', label: 'Scoreboard: Other', lane: 1 },
  STL_PIPE: { fill: '#CA8A04', text: '#FFFFFF', label: 'FU Pipe Busy', lane: 1 },
  STL_RF: { fill: '#A16207', text: '#FFFFFF', label: 'RF Port Busy', lane: 1 },
  STL_NSEL: { fill: '#64748B', text: '#FFFFFF', label: 'Not Selected (Arb)', lane: 1 },
  STL_IBUF: { fill: '#94A3B8', text: '#0F172A', label: 'IBuffer Empty', lane: 1 },
  MEM_COAL: { fill: '#B91C1C', text: '#FFFFFF', label: 'LDST Coalesce Stall', lane: 1 },
  MEM_BK: { fill: '#991B1B', text: '#FFFFFF', label: 'Bank / L1 Conflict', lane: 1 },
  MEM_MSHR: { fill: '#9A3412', text: '#FFFFFF', label: 'MSHR Full', lane: 1 },
  MEM_ICNT: { fill: '#7C2D12', text: '#FFFFFF', label: 'ICNT Push Stall', lane: 1 },
  MEM_PORT: { fill: '#B45309', text: '#FFFFFF', label: 'Data Port Stall', lane: 1 },

  // Lane 2: Memory hierarchy
  L1_LATQ: { fill: '#0284C7', text: '#FFFFFF', label: 'L1 Tag Queue', lane: 2 },
  L1_HIT: { fill: '#16A34A', text: '#FFFFFF', label: 'L1D Hit', lane: 2 },
  DRAM_MISS: { fill: '#EA580C', text: '#FFFFFF', label: 'L1 Miss / L2-DRAM', lane: 2 },
  GMEM_BYP: { fill: '#B45309', text: '#FFFFFF', label: 'GMEM Bypass / Atom', lane: 2 },
};

export function getStageStyle(stage: string): StageStyle {
  if (STAGE_COLORS[stage]) return STAGE_COLORS[stage];
  if (stage.startsWith('STL_')) {
    return { fill: '#DC2626', text: '#FFFFFF', label: stage, lane: 1 };
  }
  if (stage.startsWith('MEM_')) {
    return { fill: '#B91C1C', text: '#FFFFFF', label: stage, lane: 1 };
  }
  if (stage.startsWith('LANES_')) {
    return { fill: '#16A34A', text: '#FFFFFF', label: stage, lane: 3 };
  }
  return { fill: '#475569', text: '#FFFFFF', label: stage, lane: 0 };
}

export function simtFillColor(activeCnt: number): string {
  if (activeCnt >= 32) return '#15803D'; // emerald-700
  if (activeCnt >= 16) return '#0D9488'; // teal-600
  if (activeCnt >= 4) return '#D97706'; // amber-600
  if (activeCnt > 0) return '#DC2626'; // red-600
  return '#64748B';
}

export function memStatusColor(status: string): string {
  switch (status) {
    case 'L1_HIT':
      return '#16A34A';
    case 'DRAM_MISS':
      return '#EA580C';
    case 'HIT_RESERVED':
      return '#0284C7';
    default:
      return '#D97706';
  }
}

export const LEGEND_ITEMS: { key: string; label: string; color: string }[] = [
  { key: 'IS', label: 'Issue / OC', color: '#0284C7' },
  { key: 'X_ALU', label: 'Exec INT/FP/SFU', color: '#2563EB' },
  { key: 'X_MEM', label: 'Exec MEM', color: '#0F766E' },
  { key: 'STL_GMEM', label: 'GMEM Stall', color: '#DC2626' },
  { key: 'STL_ALU', label: 'ALU/SFU Stall', color: '#D97706' },
  { key: 'STL_BAR', label: 'Barrier / SMEM', color: '#9F1239' },
  { key: 'MEM_COAL', label: 'Coalesce / Bank', color: '#991B1B' },
  { key: 'L1_HIT', label: 'L1 Hit', color: '#16A34A' },
  { key: 'DRAM_MISS', label: 'DRAM Miss', color: '#EA580C' },
];
