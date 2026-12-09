export type TraceCategory = 'microbench' | 'eda_hpwl' | 'sm90_xplace' | 'custom';

export type StageTuple = [start: number, end: number, stage: string, detail?: string];
export type SimtTuple = [start: number, end: number, activeCnt: number];

export interface SpotlightItem {
  id: string;
  label: string;
  summary: string;
  cycleStart: number;
  cycleEnd: number;
  warpFilter?: number | null;
  highlightSeq?: number | null;
  highlightPc?: string | null;
}

export interface TraceMeta {
  workload: string;
  order: string;
  caseType?: string;
  axes?: string;
  kernelName: string;
  gridDim: [number, number, number];
  blockDim: [number, number, number];
  cycleMin: number;
  cycleMax: number;
  kernelCycles: number;
  simInsn: number;
  preprocessUs: number;
  numNets: number;
  numPins: number;
  maxAbsErr?: number;
  mismatches?: number;
}

export interface TraceMetrics {
  activeWarps: number;
  issuedWarpInsts: number;
  retiredInsts: number;
  flushedInsts: number;
  activeLaneSlots: number;
  inactiveLaneSlots: number;
  exitedLaneSlots: number;
  simtEfficiency: number;
  warpLifetimeMin: number;
  warpLifetimeMedian: number;
  warpLifetimeMax: number;
  warpLifetimeSkewRatio: number;
  stallCyclesTotal: number;
  stallDepGmem: number;
  stallDepSmem: number;
  stallDepAlu: number;
  stallDepSfu: number;
  stallDepBarrier: number;
  stallDepOther: number;
  stallResPipe: number;
  stallResRf: number;
  stallNotSelected: number;
  stallIbufEmpty: number;
  ldstStallsTotal: number;
  ldstCoal: number;
  ldstBkConf: number;
  ldstMshr: number;
  ldstIcnt: number;
  gmemLoadInsts: number;
  gmemLoadSectors: number;
  sectorsPerGmemLoad: number;
  gmemL1Hits: number;
  gmemL1Misses: number;
  gmemL1HitReserved: number;
  gmemL1HitRate: number;
  depEdgeCount: number;
}

export interface WarpMetric {
  gw: number;
  sm: number;
  hwWarp: number;
  lcta: number;
  cwarp: number;
  firstCycle: number;
  lastCycle: number;
  lifetimeCycles: number;
  issuedInsts: number;
  activeLaneSlots: number;
  inactiveLaneSlots: number;
  exitedLaneSlots: number;
  simtEfficiency: number;
  stallDepGmem: number;
  stallDepSmem: number;
  stallDepAlu: number;
  stallDepSfu: number;
  stallDepBarrier: number;
  stallDepOther: number;
  stallResPipe: number;
  stallResRf: number;
  stallNotSelected: number;
  stallIbufEmpty: number;
  ldstCoal: number;
  ldstBkConf: number;
  ldstMshr: number;
  ldstIcnt: number;
  gmemLoadInsts: number;
  gmemLoadSectors: number;
  gmemL1Hits: number;
  gmemL1Misses: number;
  gmemL1HitReserved: number;
  minDeg: number | null;
  maxDeg: number | null;
  meanDeg: number | null;
  degSpread: number | null;
  laneDegrees?: number[] | null;
  laneOrigNetIds?: number[] | null;
}

export interface PcMetric {
  pc: string;
  op: string;
  space: string;
  srcFile: string;
  srcLine: number;
  ptx: string;
  issueCount: number;
  activeLanesSum: number;
  inactiveLanesSum: number;
  stallDepGmem: number;
  stallDepAlu: number;
  stallDepOther: number;
  stallRes: number;
  stallNotSelected: number;
  ldstStall: number;
  gmemLoadSectors: number;
  gmemL1Hits: number;
  gmemL1Misses: number;
  gmemL1HitReserved: number;
  execLatencySum: number;
  completedCount: number;
}

export interface StallEdge {
  producerPc: string;
  consumerPc: string;
  producerType: string;
  stallCycles: number;
}

export interface DepRegLink {
  reg: string;
  prodKid: number;
  prodType: string;
}

export interface InstMemSummary {
  reqCount: number;
  hits: number;
  misses: number;
  hitReserved: number;
  bypass: number;
  sectors: number;
}

export interface PipelineInst {
  kid: number;
  seq: number;
  uid: number;
  sm: number;
  hwWarp: number;
  gw: number;
  pc: string;
  op: string;
  space: string;
  pipe: string;
  execUnit: string;
  ptx: string;
  src: string;
  outRegs: string;
  inRegs: string;
  activeCnt: number;
  activeMask: number;
  liveCnt: number;
  flushed: boolean;
  startCyc: number;
  decodeCyc: number | null;
  issueCyc: number | null;
  ocCyc: number | null;
  execCyc: number | null;
  completeCyc: number | null;
  retCyc: number;
  l0: StageTuple[];
  l1: StageTuple[];
  l2: StageTuple[];
  l3: SimtTuple[];
  deps: number[];
  depRegs: DepRegLink[];
  mem?: InstMemSummary;
}

export interface MemTxn {
  id: number;
  mfUid: number;
  reqCyc: number;
  probeCyc: number | null;
  respCyc: number;
  latency: number;
  gw: number;
  kid: number;
  seq: number;
  pc: string;
  addr: string;
  size: number;
  status: 'L1_HIT' | 'DRAM_MISS' | 'HIT_RESERVED' | 'GMEM_BYP';
  laneMask: number;
  secMask: string;
}

export interface VizBundle {
  version: 1;
  id: string;
  title: string;
  category: TraceCategory;
  subtitle: string;
  description: string;
  tags: string[];
  pprofCmds?: {
    warpSlots?: string;
    stallAttribution?: string;
  };
  spotlights: SpotlightItem[];
  meta: TraceMeta;
  metrics: TraceMetrics;
  warps: WarpMetric[];
  pcs: PcMetric[];
  stallEdges: StallEdge[];
  insts: PipelineInst[];
  memTxns: MemTxn[];
  // Derived indexes attached after loading/parsing
  _instByKid?: Map<number, PipelineInst>;
  _consumersByKid?: Map<number, number[]>;
  _pcByHex?: Map<string, PcMetric>;
}

export interface TraceCatalogEntry {
  id: string;
  title: string;
  category: TraceCategory;
  subtitle: string;
  tags: string[];
  url: string;
  kernelCycles: number;
  issuedWarpInsts: number;
  simtEfficiency: number;
  activeWarps: number;
  sectorsPerGmemLoad: number;
}
