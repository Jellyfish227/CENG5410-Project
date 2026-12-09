import type {
  MemTxn,
  PcMetric,
  PipelineInst,
  SimtTuple,
  StageTuple,
  StallEdge,
  VizBundle,
  WarpMetric,
} from '../types/trace';
import { hydrateBundle } from './parseVizBundle';

function unescapeKanata(s: string): string {
  return s.replace(/\\n/g, '\n').replace(/\\\\/g, '\\');
}

interface KanataOp {
  kid: number;
  seq: number;
  tid: number;
  startCyc: number;
  retCyc: number | null;
  flushed: boolean;
  label0: string;
  label1: string;
  openStages: Map<string, { start: number; lane: number; detail: string }>;
  l0: StageTuple[];
  l1: StageTuple[];
  l2: StageTuple[];
  l3: SimtTuple[];
  deps: number[];
  stageDetails: string[];
}

export function parseKanataLog(kanataText: string, nameHint = 'pipeline.kanata'): VizBundle {
  const lines = kanataText.split(/\r?\n/);
  if (lines.length === 0 || !lines[0].startsWith('Kanata\t')) {
    throw new Error('Not a valid Kanata 0004 file (expected "Kanata\\t0004" header).');
  }

  let curCyc = 0;
  const ops = new Map<number, KanataOp>();

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    const parts = line.split('\t');
    const cmd = parts[0];

    if (cmd === 'C=') {
      curCyc = parseInt(parts[1], 10) || 0;
    } else if (cmd === 'C') {
      curCyc += parseInt(parts[1], 10) || 0;
    } else if (cmd === 'I') {
      const kid = parseInt(parts[1], 10);
      const seq = parseInt(parts[2], 10);
      const tid = parseInt(parts[3], 10) || 0;
      ops.set(kid, {
        kid,
        seq,
        tid,
        startCyc: curCyc,
        retCyc: null,
        flushed: false,
        label0: '',
        label1: '',
        openStages: new Map(),
        l0: [],
        l1: [],
        l2: [],
        l3: [],
        deps: [],
        stageDetails: [],
      });
    } else if (cmd === 'L') {
      const kid = parseInt(parts[1], 10);
      const ltype = parseInt(parts[2], 10);
      const txt = unescapeKanata(parts.slice(3).join('\t'));
      const op = ops.get(kid);
      if (!op) continue;
      if (ltype === 0) op.label0 = op.label0 ? `${op.label0} ${txt}` : txt;
      else if (ltype === 1) op.label1 = op.label1 ? `${op.label1}\n${txt}` : txt;
      else if (ltype === 2) op.stageDetails.push(txt);
    } else if (cmd === 'S') {
      const kid = parseInt(parts[1], 10);
      const lane = parseInt(parts[2], 10) || 0;
      const stg = parts[3] || '';
      const op = ops.get(kid);
      if (!op) continue;
      op.openStages.set(`${lane}:${stg}`, { start: curCyc, lane, detail: '' });
    } else if (cmd === 'E') {
      const kid = parseInt(parts[1], 10);
      const lane = parseInt(parts[2], 10) || 0;
      const stg = parts[3] || '';
      const op = ops.get(kid);
      if (!op) continue;
      const st = op.openStages.get(`${lane}:${stg}`);
      const sCyc = st ? st.start : curCyc - 1;
      const eCyc = Math.max(sCyc + 1, curCyc);
      op.openStages.delete(`${lane}:${stg}`);
      if (lane === 0) op.l0.push([sCyc, eCyc, stg]);
      else if (lane === 1) op.l1.push([sCyc, eCyc, stg, stg]);
      else if (lane === 2) op.l2.push([sCyc, eCyc, stg, stg]);
      else if (lane === 3) {
        let act = 32;
        if (stg === 'LANES_1_TAIL') act = 1;
        else if (stg.startsWith('LANES_')) {
          const parsed = parseInt(stg.slice(6), 10);
          if (!Number.isNaN(parsed)) act = parsed;
        }
        op.l3.push([sCyc, eCyc, act]);
      }
    } else if (cmd === 'W') {
      const kid = parseInt(parts[1], 10);
      const prodKid = parseInt(parts[2], 10);
      const op = ops.get(kid);
      if (op && prodKid >= 0) op.deps.push(prodKid);
    } else if (cmd === 'R') {
      const kid = parseInt(parts[1], 10);
      const flushFlag = parseInt(parts[3], 10) || 0;
      const op = ops.get(kid);
      if (!op) continue;
      op.retCyc = curCyc;
      op.flushed = flushFlag === 1;
      // Close any unclosed openStages cleanly
      for (const st of op.openStages.values()) {
        if (curCyc > st.start) {
          if (st.lane === 0) op.l0.push([st.start, curCyc, 'X_ALU']);
          else if (st.lane === 1) op.l1.push([st.start, curCyc, 'STL_DEP', '']);
          else if (st.lane === 2) op.l2.push([st.start, curCyc, 'L1_HIT', '']);
        }
      }
      op.openStages.clear();
    }
  }

  const instOut: PipelineInst[] = [];
  const sortedOps = Array.from(ops.values()).sort((a, b) => a.kid - b.kid);
  const memTxns: MemTxn[] = [];

  for (const op of sortedOps) {
    const det = op.label1 || op.label0;
    const pcM = det.match(/pc=(0x[0-9a-f]+)/i) || op.label0.match(/(0x[0-9a-f]+)/i);
    const opM = det.match(/\bop=([A-Z0-9_]+)/);
    const spM = det.match(/\bspace=([A-Z0-9_]+)/);
    const smM = det.match(/\bsm=(\d+)/);
    const hwM = det.match(/\bhw_warp=(\d+)/);
    const gwM = det.match(/\bglobal_warp=(\d+)/);
    const actM = det.match(/\bactive=(\d+)\/32/) || op.label0.match(/\s(\d+)\/32/);
    const maskM = det.match(/\bmask=(0x[0-9a-f]+)/i);
    const liveM = det.match(/\blive=(\d+)\/32/);
    const outM = det.match(/\bout=([^\s\n]+)/);
    const inM = det.match(/\bin=([^\s\n]+)/);
    const srcM = det.match(/src=([^\n]+)/);
    const ptxM = det.match(/ptx=([^\n]+)/);

    const pc = pcM ? pcM[1].toLowerCase() : '0x0';
    const opCode = opM ? opM[1] : 'OTHER';
    const space = spM ? spM[1] : 'NONE';
    const sm = smM ? parseInt(smM[1], 10) : 0;
    const hwWarp = hwM ? parseInt(hwM[1], 10) : op.tid;
    const gw = gwM ? parseInt(gwM[1], 10) : op.tid;
    const activeCnt = actM ? parseInt(actM[1], 10) : op.l3[0]?.[2] ?? 32;
    const activeMask = maskM ? parseInt(maskM[1], 16) >>> 0 : 0xffffffff >>> 0;
    const liveCnt = liveM ? parseInt(liveM[1], 10) : 32;
    const issueStg = op.l0.find((s) => s[2] === 'IS');
    const execStg = op.l0.find((s) => s[2].startsWith('X_'));
    const wbStg = op.l0.find((s) => s[2] === 'WB');
    const decStg = op.l0.find((s) => s[2] === 'D');
    const retCyc = op.retCyc ?? Math.max(op.startCyc + 1, curCyc);

    if (op.l2.length > 0) {
      const firstMem = op.l2[0];
      const lastMem = op.l2[op.l2.length - 1];
      const hasMiss = op.l2.some((s) => s[2] === 'DRAM_MISS');
      const hasByp = op.l2.some((s) => s[2] === 'GMEM_BYP');
      memTxns.push({
        id: memTxns.length,
        mfUid: op.kid,
        reqCyc: firstMem[0],
        probeCyc: op.l2.length > 1 ? op.l2[1][0] : null,
        respCyc: lastMem[1],
        latency: Math.max(1, lastMem[1] - firstMem[0]),
        gw,
        kid: op.kid,
        seq: op.seq,
        pc,
        addr: pc,
        size: 32,
        status: hasByp ? 'GMEM_BYP' : hasMiss ? 'DRAM_MISS' : 'L1_HIT',
        laneMask: activeMask,
        secMask: '0x1',
      });
    }

    instOut.push({
      kid: op.kid,
      seq: op.seq,
      uid: op.seq,
      sm,
      hwWarp,
      gw,
      pc,
      op: opCode,
      space,
      pipe: execStg ? execStg[2] : '',
      execUnit: execStg ? execStg[2] : '',
      ptx: ptxM ? ptxM[1] : op.label0,
      src: srcM ? srcM[1] : '',
      outRegs: outM ? outM[1] : '-',
      inRegs: inM ? inM[1] : '-',
      activeCnt,
      activeMask,
      liveCnt,
      flushed: op.flushed,
      startCyc: op.startCyc,
      decodeCyc: decStg ? decStg[0] : op.startCyc,
      issueCyc: issueStg ? issueStg[0] : op.startCyc,
      ocCyc: null,
      execCyc: execStg ? execStg[0] : null,
      completeCyc: wbStg ? wbStg[0] : retCyc - 1,
      retCyc,
      l0: op.l0,
      l1: op.l1,
      l2: op.l2,
      l3: op.l3,
      deps: op.deps,
      depRegs: [],
    });
  }

  // Synthesize warps & PCs
  const warpsByGw = new Map<number, PipelineInst[]>();
  const pcsMap = new Map<string, PcMetric>();
  for (const inst of instOut) {
    if (inst.flushed) continue;
    if (!warpsByGw.has(inst.gw)) warpsByGw.set(inst.gw, []);
    warpsByGw.get(inst.gw)!.push(inst);

    let pm = pcsMap.get(inst.pc);
    if (!pm) {
      pm = {
        pc: inst.pc,
        op: inst.op,
        space: inst.space,
        srcFile: inst.src,
        srcLine: 0,
        ptx: inst.ptx,
        issueCount: 0,
        activeLanesSum: 0,
        inactiveLanesSum: 0,
        stallDepGmem: 0,
        stallDepAlu: 0,
        stallDepOther: 0,
        stallRes: 0,
        stallNotSelected: 0,
        ldstStall: 0,
        gmemLoadSectors: 0,
        gmemL1Hits: 0,
        gmemL1Misses: 0,
        gmemL1HitReserved: 0,
        execLatencySum: 0,
        completedCount: 0,
      };
      pcsMap.set(inst.pc, pm);
    }
    pm.issueCount += 1;
    pm.activeLanesSum += inst.activeCnt;
    pm.inactiveLanesSum += Math.max(0, 32 - inst.activeCnt);
    if (inst.l2.length > 0) {
      if (inst.l2.some((x) => x[2] === 'DRAM_MISS')) pm.gmemL1Misses += 1;
      else pm.gmemL1Hits += 1;
      pm.gmemLoadSectors += 1;
    }
    if (inst.completeCyc !== null && inst.issueCyc !== null) {
      pm.execLatencySum += Math.max(1, inst.completeCyc - inst.issueCyc);
      pm.completedCount += 1;
    }
    for (const [ss, se, stg] of inst.l1) {
      const d = se - ss;
      if (stg === 'STL_GMEM') pm.stallDepGmem += d;
      else if (stg === 'STL_ALU') pm.stallDepAlu += d;
      else if (stg.startsWith('MEM_')) pm.ldstStall += d;
      else if (stg === 'STL_NSEL') pm.stallNotSelected += d;
      else if (stg === 'STL_PIPE' || stg === 'STL_RF') pm.stallRes += d;
      else pm.stallDepOther += d;
    }
  }

  const warpsOut: WarpMetric[] = [];
  for (const [gw, list] of Array.from(warpsByGw.entries()).sort((a, b) => a[0] - b[0])) {
    const fc = Math.min(...list.map((x) => x.startCyc));
    const lc = Math.max(...list.map((x) => x.retCyc));
    const wAct = list.reduce((s, x) => s + x.activeCnt, 0);
    let sG = 0, sS = 0, sA = 0, sF = 0, sB = 0, sO = 0, sP = 0, sR = 0, sN = 0, sI = 0, lC = 0, lB = 0;
    for (const inst of list) {
      for (const [ss, se, stg] of inst.l1) {
        const d = se - ss;
        if (stg === 'STL_GMEM') sG += d;
        else if (stg === 'STL_SMEM') sS += d;
        else if (stg === 'STL_ALU') sA += d;
        else if (stg === 'STL_SFU') sF += d;
        else if (stg === 'STL_BAR') sB += d;
        else if (stg === 'STL_PIPE') sP += d;
        else if (stg === 'STL_RF') sR += d;
        else if (stg === 'STL_NSEL') sN += d;
        else if (stg === 'STL_IBUF') sI += d;
        else if (stg === 'MEM_COAL') lC += d;
        else if (stg === 'MEM_BK') lB += d;
        else sO += d;
      }
    }
    warpsOut.push({
      gw,
      sm: list[0].sm,
      hwWarp: list[0].hwWarp,
      lcta: 0,
      cwarp: gw,
      firstCycle: fc,
      lastCycle: lc,
      lifetimeCycles: lc - fc + 1,
      issuedInsts: list.length,
      activeLaneSlots: wAct,
      inactiveLaneSlots: list.reduce((s, x) => s + Math.max(0, x.liveCnt - x.activeCnt), 0),
      exitedLaneSlots: list.reduce((s, x) => s + Math.max(0, 32 - x.liveCnt), 0),
      simtEfficiency: list.length > 0 ? wAct / (32 * list.length) : 0,
      stallDepGmem: sG,
      stallDepSmem: sS,
      stallDepAlu: sA,
      stallDepSfu: sF,
      stallDepBarrier: sB,
      stallDepOther: sO,
      stallResPipe: sP,
      stallResRf: sR,
      stallNotSelected: sN,
      stallIbufEmpty: sI,
      ldstCoal: lC,
      ldstBkConf: lB,
      ldstMshr: 0,
      ldstIcnt: 0,
      gmemLoadInsts: list.filter((x) => x.l2.length > 0).length,
      gmemLoadSectors: list.filter((x) => x.l2.length > 0).length,
      gmemL1Hits: list.filter((x) => x.l2.some((z) => z[2] === 'L1_HIT')).length,
      gmemL1Misses: list.filter((x) => x.l2.some((z) => z[2] === 'DRAM_MISS')).length,
      gmemL1HitReserved: 0,
      minDeg: null,
      maxDeg: null,
      meanDeg: null,
      degSpread: null,
    });
  }

  // Reconstruct stall edges from W dependencies + stalls
  const edgeMap = new Map<string, StallEdge>();
  for (const inst of instOut) {
    if (inst.deps.length === 0 || inst.l1.length === 0) continue;
    const stallCyc = inst.l1.reduce((a, s) => a + (s[1] - s[0]), 0);
    if (stallCyc <= 0) continue;
    const prod = instOut[inst.deps[inst.deps.length - 1]];
    if (!prod) continue;
    const ptype = prod.op === 'LD' ? 'MEM_GLOBAL' : 'SP_INT';
    const ek = `${prod.pc}->${inst.pc}:${ptype}`;
    const cur = edgeMap.get(ek) || {
      producerPc: prod.pc,
      consumerPc: inst.pc,
      producerType: ptype,
      stallCycles: 0,
    };
    cur.stallCycles += stallCyc;
    edgeMap.set(ek, cur);
  }

  const cycMin = instOut.reduce((m, i) => Math.min(m, i.startCyc), Infinity);
  const cycMax = instOut.reduce((m, i) => Math.max(m, i.retCyc), 0);
  const safeMin = Number.isFinite(cycMin) ? cycMin : 0;
  const safeMax = Math.max(safeMin + 10, cycMax);
  const lifetimes = warpsOut.map((w) => w.lifetimeCycles).sort((a, b) => a - b);
  const sumF = (fn: (w: WarpMetric) => number) => warpsOut.reduce((s, w) => s + fn(w), 0);
  const totalIssued = sumF((w) => w.issuedInsts);
  const totalAct = sumF((w) => w.activeLaneSlots);
  const gLoads = sumF((w) => w.gmemLoadInsts);
  const gHits = sumF((w) => w.gmemL1Hits);
  const gMiss = sumF((w) => w.gmemL1Misses);
  const depEdgeCount = instOut.reduce((s, x) => s + x.deps.length, 0);

  return hydrateBundle({
    version: 1,
    id: `kanata_${Date.now()}_${nameHint.replace(/[^a-zA-Z0-9_-]/g, '_')}`,
    title: `Uploaded Konata · ${nameHint}`,
    category: 'custom',
    subtitle: `${warpsOut.length} warps · ${instOut.length} ops · ${depEdgeCount} W-edges · parsed from Kanata 0004`,
    description: `Client-side parsed Kanata 0004 pipeline log (${nameHint}).`,
    tags: ['Uploaded Konata 0004', 'Client-Parsed'],
    spotlights: [
      {
        id: 'kanata_open',
        label: 'Opening Window',
        summary: 'First 500 cycles in Kanata log.',
        cycleStart: safeMin,
        cycleEnd: Math.min(safeMax, safeMin + 500),
      },
    ],
    meta: {
      workload: nameHint,
      order: 'kanata',
      kernelName: nameHint,
      gridDim: [1, 1, 1],
      blockDim: [Math.max(32, warpsOut.length * 32), 1, 1],
      cycleMin: safeMin,
      cycleMax: safeMax,
      kernelCycles: safeMax - safeMin,
      simInsn: totalAct,
      preprocessUs: 0,
      numNets: 0,
      numPins: 0,
    },
    metrics: {
      activeWarps: warpsOut.length,
      issuedWarpInsts: totalIssued,
      retiredInsts: instOut.filter((i) => !i.flushed).length,
      flushedInsts: instOut.filter((i) => i.flushed).length,
      activeLaneSlots: totalAct,
      inactiveLaneSlots: sumF((w) => w.inactiveLaneSlots),
      exitedLaneSlots: sumF((w) => w.exitedLaneSlots),
      simtEfficiency: totalIssued > 0 ? totalAct / (totalIssued * 32) : 0,
      warpLifetimeMin: lifetimes[0] || 0,
      warpLifetimeMedian: lifetimes[Math.floor(lifetimes.length / 2)] || 0,
      warpLifetimeMax: lifetimes[lifetimes.length - 1] || 0,
      warpLifetimeSkewRatio:
        lifetimes.length > 0 && lifetimes[0] > 0
          ? lifetimes[lifetimes.length - 1] / lifetimes[0]
          : 0,
      stallCyclesTotal: sumF(
        (w) =>
          w.stallDepGmem +
          w.stallDepSmem +
          w.stallDepAlu +
          w.stallDepSfu +
          w.stallDepBarrier +
          w.stallDepOther +
          w.stallResPipe +
          w.stallResRf +
          w.stallNotSelected +
          w.stallIbufEmpty,
      ),
      stallDepGmem: sumF((w) => w.stallDepGmem),
      stallDepSmem: sumF((w) => w.stallDepSmem),
      stallDepAlu: sumF((w) => w.stallDepAlu),
      stallDepSfu: sumF((w) => w.stallDepSfu),
      stallDepBarrier: sumF((w) => w.stallDepBarrier),
      stallDepOther: sumF((w) => w.stallDepOther),
      stallResPipe: sumF((w) => w.stallResPipe),
      stallResRf: sumF((w) => w.stallResRf),
      stallNotSelected: sumF((w) => w.stallNotSelected),
      stallIbufEmpty: sumF((w) => w.stallIbufEmpty),
      ldstStallsTotal: sumF((w) => w.ldstCoal + w.ldstBkConf),
      ldstCoal: sumF((w) => w.ldstCoal),
      ldstBkConf: sumF((w) => w.ldstBkConf),
      ldstMshr: 0,
      ldstIcnt: 0,
      gmemLoadInsts: gLoads,
      gmemLoadSectors: gLoads,
      sectorsPerGmemLoad: gLoads > 0 ? 1 : 0,
      gmemL1Hits: gHits,
      gmemL1Misses: gMiss,
      gmemL1HitReserved: 0,
      gmemL1HitRate: gHits + gMiss > 0 ? gHits / (gHits + gMiss) : 0,
      depEdgeCount,
    },
    warps: warpsOut,
    pcs: Array.from(pcsMap.values()),
    stallEdges: Array.from(edgeMap.values()),
    insts: instOut,
    memTxns,
  });
}
