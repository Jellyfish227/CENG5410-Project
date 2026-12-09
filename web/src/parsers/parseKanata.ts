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

  const sortedOps = Array.from(ops.values()).sort((a, b) => a.kid - b.kid);
  const warpStateOps: KanataOp[] = [];
  const memReqOps: KanataOp[] = [];
  const realOps: KanataOp[] = [];

  for (const op of sortedOps) {
    if (op.label0.startsWith('Warp state:')) {
      warpStateOps.push(op);
    } else if (op.label0.startsWith('MEM_REQUEST ')) {
      memReqOps.push(op);
    } else {
      realOps.push(op);
    }
  }

  const realKidSet = new Set(realOps.map((o) => o.kid));
  const instOut: PipelineInst[] = [];
  const instByKid = new Map<number, PipelineInst>();
  const memTxns: MemTxn[] = [];
  const warpNetsMap = new Map<number, { laneDegrees: number[]; laneOrigNetIds: number[] }>();

  const inferPtxFields = (rawLabel: string): {
    op: string;
    space: string;
    execUnit: string;
    ptx: string;
    src: string;
    outRegs: string;
    inRegs: string;
  } => {
    let ptx = rawLabel;
    let src = '';
    const pm = rawLabel.match(/^PC=0x[0-9a-f]+\s+\(([^)]+)\)\s*(.*)$/i);
    if (pm) {
      const srcFull = pm[1];
      src = srcFull.split('/').pop() || srcFull;
      ptx = pm[2];
    }
    const cleanPtx = ptx
      .replace(/\s+\[(?:PTX-replayed|completion outside)[^\]]*\]/g, '')
      .replace(/\s+active=\d+\/32.*$/, '')
      .replace(/;+$/, '')
      .trim();
    const body = cleanPtx.replace(/^@!?\s*%p\d+\s+/, '');
    const mnem = (body.split(/\s+/)[0] || '').toLowerCase();

    let opCode = 'ALU';
    let space = 'NONE';
    let execUnit = 'X_ALU';
    if (mnem.startsWith('ld.')) {
      opCode = 'LD';
      execUnit = 'X_MEM';
      if (mnem.includes('.global')) space = 'GLOBAL';
      else if (mnem.includes('.param')) space = 'PARAM';
      else if (mnem.includes('.shared')) space = 'SHARED';
      else if (mnem.includes('.local')) space = 'LOCAL';
      else if (mnem.includes('.const')) space = 'CONST';
    } else if (mnem.startsWith('st.')) {
      opCode = 'ST';
      execUnit = 'X_MEM';
      if (mnem.includes('.global')) space = 'GLOBAL';
      else if (mnem.includes('.shared')) space = 'SHARED';
      else if (mnem.includes('.local')) space = 'LOCAL';
    } else if (/^(ex2|rcp|rsqrt|sqrt|sin|cos|lg2)\./.test(mnem)) {
      opCode = 'SFU';
      execUnit = 'X_SFU';
    } else if (mnem.startsWith('bra') || mnem.startsWith('ret') || mnem.startsWith('exit')) {
      opCode = 'BRANCH';
      execUnit = 'X_ALU';
    } else if (mnem.includes('.f64')) {
      opCode = 'FP';
      execUnit = 'X_DP';
    } else if (mnem.includes('.f32') || mnem.includes('.f16')) {
      opCode = 'FP';
      execUnit = 'X_FP';
    } else if (/\.(s32|u32|s64|u64|b32|b64)\b/.test(mnem)) {
      opCode = 'INT';
      execUnit = 'X_ALU';
    }

    let outRegs = '-';
    let inRegs = '-';
    const parts = body.split(/\s+(.+)/);
    if (parts[1]) {
      const regRe = /%[a-z]+\d+/g;
      if (mnem.startsWith('st.') || mnem.startsWith('bra')) {
        const ins = Array.from(new Set(parts[1].match(regRe) || []));
        if (ins.length) inRegs = ins.join(',');
      } else {
        const commaIdx = parts[1].indexOf(',');
        if (commaIdx > 0) {
          const outs = Array.from(new Set(parts[1].slice(0, commaIdx).match(regRe) || []));
          const ins = Array.from(new Set(parts[1].slice(commaIdx + 1).match(regRe) || []));
          if (outs.length) outRegs = outs.join(',');
          if (ins.length) inRegs = ins.join(',');
        }
      }
    }

    return { op: opCode, space, execUnit, ptx: cleanPtx || rawLabel, src, outRegs, inRegs };
  };

  const mapArcStateStage = (reason: string): string => {
    switch (reason) {
      case 'scoreboard_global_local':
        return 'STL_GMEM';
      case 'scoreboard_shared':
        return 'STL_SMEM';
      case 'scoreboard_sp_int':
        return 'STL_ALU';
      case 'scoreboard_sfu':
        return 'STL_SFU';
      case 'scoreboard_tensor':
        return 'STL_TC';
      case 'barrier':
      case 'membar':
        return 'STL_BAR';
      case 'math_pipe_throttle':
      case 'mio_throttle':
      case 'pipe_stall_other':
        return 'STL_PIPE';
      case 'not_selected':
        return 'STL_NSEL';
      case 'no_instruction':
        return 'STL_IBUF';
      default:
        return 'STL_DEP';
    }
  };

  for (const op of realOps) {
    const det = op.label1 || op.label0;
    const pcM = det.match(/pc=(0x[0-9a-f]+)/i) || op.label0.match(/(0x[0-9a-f]+)/i);
    const opM = det.match(/\bop=([A-Z0-9_]+)/);
    const spM = det.match(/\bspace=([A-Z0-9_]+)/);
    const smM = det.match(/\bsm=(\d+)/);
    const hwM = det.match(/\bhw_warp=(\d+)/);
    const gwM = det.match(/\bglobal_warp=(\d+)/);
    const actM = det.match(/\bactive=(\d+)\/32/) || op.label0.match(/\s(\d+)\/32/);
    const maskM = det.match(/\bmask=(?:0x)?([0-9a-f]+)/i);
    const liveM = det.match(/\blive=(\d+)\/32/);
    const outM = det.match(/\bout=([^\s\n]+)/);
    const inM = det.match(/\bin=([^\s\n]+)/);
    const srcM = det.match(/src=([^\n]+)/);
    const ptxM = det.match(/ptx=([^\n]+)/);

    const inferred = !opM ? inferPtxFields(op.label0) : null;
    const pc = pcM ? pcM[1].toLowerCase() : '0x0';
    const opCode = opM ? opM[1] : inferred!.op;
    const space = spM ? spM[1] : inferred!.space;
    const sm = smM ? parseInt(smM[1], 10) : 0;
    const hwWarp = hwM ? parseInt(hwM[1], 10) : op.tid;
    const gw = gwM ? parseInt(gwM[1], 10) : op.tid;
    const activeCnt = actM ? parseInt(actM[1], 10) : op.l3[0]?.[2] ?? 32;
    const activeMask = maskM ? parseInt(maskM[1], 16) >>> 0 : 0xffffffff >>> 0;
    const liveCnt = liveM ? parseInt(liveM[1], 10) : 32;

    if (inferred) {
      for (const st of op.l0) {
        if (st[2] === 'X') st[2] = inferred.execUnit;
      }
    }

    if (!warpNetsMap.has(gw)) {
      const mNets = op.label0.match(/\bnets=\[([^\]]*)\]/);
      const mDeg = op.label0.match(/\bdegree=\[([^\]]*)\]/);
      if (mNets && mDeg) {
        const nets = mNets[1].split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => !Number.isNaN(n));
        const degs = mDeg[1].split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => !Number.isNaN(n));
        const laneDegrees: number[] = [];
        const laneOrigNetIds: number[] = [];
        for (let k = 0; k < Math.min(nets.length, degs.length); k++) {
          laneDegrees.push(degs[k], degs[k]);
          laneOrigNetIds.push(nets[k], nets[k]);
        }
        while (laneDegrees.length < 32) {
          laneDegrees.push(0);
          laneOrigNetIds.push(-1);
        }
        warpNetsMap.set(gw, {
          laneDegrees: laneDegrees.slice(0, 32),
          laneOrigNetIds: laneOrigNetIds.slice(0, 32),
        });
      }
    }

    const issueStg = op.l0.find((s) => s[2] === 'IS');
    const execStg = op.l0.find((s) => s[2].startsWith('X'));
    const wbStg = op.l0.find((s) => s[2] === 'WB');
    const decStg = op.l0.find((s) => s[2] === 'D');
    const retCyc = op.retCyc ?? Math.max(op.startCyc + 1, curCyc);

    if (op.l3.length === 0) {
      op.l3.push([op.startCyc, retCyc, activeCnt]);
    }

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

    const instRec: PipelineInst = {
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
      ptx: ptxM ? ptxM[1] : inferred ? inferred.ptx : op.label0,
      src: srcM ? srcM[1] : inferred ? inferred.src : '',
      outRegs: outM ? outM[1] : inferred ? inferred.outRegs : '-',
      inRegs: inM ? inM[1] : inferred ? inferred.inRegs : '-',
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
      deps: op.deps.filter((d) => realKidSet.has(d) && d !== op.kid),
      depRegs: [],
    };
    instOut.push(instRec);
    instByKid.set(instRec.kid, instRec);
  }

  // Attach arc_hw MEM_REQUEST pseudo-ops onto their parent instruction & memTxns
  for (const mop of memReqOps) {
    const parentKid = mop.deps.find((d) => instByKid.has(d));
    const parent = parentKid !== undefined ? instByKid.get(parentKid) : undefined;
    const reqCyc = mop.startCyc;
    const endCyc = mop.l0[0]?.[1] ?? mop.retCyc ?? reqCyc + 1;
    const respCyc = Math.max(reqCyc + 1, endCyc - 1);
    const lat = Math.max(1, respCyc - reqCyc);
    const status = lat <= 60 ? 'L1_HIT' : 'DRAM_MISS';
    const addrM = mop.label0.match(/\baddress=(0x[0-9a-f]+)/i);
    const addr = addrM ? addrM[1].toLowerCase() : parent?.pc ?? '0x0';

    memTxns.push({
      id: memTxns.length,
      mfUid: mop.seq,
      reqCyc,
      probeCyc: Math.min(reqCyc + 20, respCyc),
      respCyc,
      latency: lat,
      gw: parent?.gw ?? mop.tid,
      kid: parent?.kid ?? mop.kid,
      seq: parent?.seq ?? mop.seq,
      pc: parent?.pc ?? '0x0',
      addr,
      size: 32,
      status,
      laneMask: parent?.activeMask ?? (0xffffffff >>> 0),
      secMask: '0x1',
    });

    if (parent) {
      if (parent.l2.length < 4) {
        parent.l2.push([reqCyc, Math.max(reqCyc + 1, respCyc), status, `${status} ${addr} (${lat} cyc)`]);
      } else {
        const last = parent.l2[parent.l2.length - 1];
        last[1] = Math.max(last[1], respCyc);
        if (status === 'DRAM_MISS') last[2] = 'DRAM_MISS';
        last[3] = `${status} (aggregated requests)`;
      }
      parent.retCyc = Math.max(parent.retCyc, respCyc + 1);
    }
  }

  // Attach arc_hw Warp state pseudo-ops onto instructions by warp tid
  if (warpStateOps.length > 0 && instOut.length > 0) {
    const instsByTid = new Map<number, PipelineInst[]>();
    for (const inst of instOut) {
      const arr = instsByTid.get(inst.hwWarp) || [];
      arr.push(inst);
      instsByTid.set(inst.hwWarp, arr);
    }
    for (const arr of instsByTid.values()) {
      arr.sort((a, b) => (a.issueCyc ?? a.startCyc) - (b.issueCyc ?? b.startCyc));
    }
    const stallsByTid = new Map<number, { start: number; end: number; reason: string }[]>();
    for (const wop of warpStateOps) {
      const reason = wop.label0.slice('Warp state:'.length).trim();
      if (!reason || reason === 'selected') continue;
      const end = wop.l0[0]?.[1] ?? wop.retCyc ?? wop.startCyc + 1;
      if (end <= wop.startCyc) continue;
      const arr = stallsByTid.get(wop.tid) || [];
      arr.push({ start: wop.startCyc, end, reason });
      stallsByTid.set(wop.tid, arr);
    }
    for (const [tid, stalls] of stallsByTid.entries()) {
      const targetList = instsByTid.get(tid) || instOut;
      if (targetList.length === 0) continue;
      stalls.sort((a, b) => a.start - b.start);
      let sIdx = 0;
      let prevCyc = stalls[0].start;
      for (const inst of targetList) {
        const issueC = inst.issueCyc ?? inst.startCyc;
        let minStall = inst.startCyc;
        while (sIdx < stalls.length && stalls[sIdx].start < issueC) {
          const st = stalls[sIdx];
          if (st.end <= prevCyc) {
            sIdx += 1;
            continue;
          }
          const cs = Math.max(st.start, prevCyc);
          const ce = Math.min(st.end, issueC);
          if (ce > cs) {
            const code = mapArcStateStage(st.reason);
            inst.l1.push([cs, ce, code, `Warp state: ${st.reason} (${ce - cs} cyc)`]);
            minStall = Math.min(minStall, cs);
          }
          if (st.end <= issueC) sIdx += 1;
          else break;
        }
        if (minStall < issueC) {
          inst.startCyc = Math.min(inst.startCyc, minStall);
          if (!inst.l0.some((x) => x[2] === 'SCH')) {
            inst.l0.unshift([minStall, issueC, 'SCH']);
          }
        }
        prevCyc = issueC;
      }
      // Attach any trailing stalls after last issue onto last instruction
      const lastInst = targetList[targetList.length - 1];
      while (sIdx < stalls.length) {
        const st = stalls[sIdx];
        const cs = Math.max(st.start, prevCyc);
        if (st.end > cs) {
          lastInst.l1.push([cs, st.end, mapArcStateStage(st.reason), `Warp state: ${st.reason}`]);
        }
        sIdx += 1;
      }
    }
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
      let missC = 0;
      let hitC = 0;
      for (const x of inst.l2) {
        if (x[2] === 'DRAM_MISS') missC += 1;
        else if (x[2] === 'L1_HIT') hitC += 1;
      }
      pm.gmemL1Misses += missC;
      pm.gmemL1Hits += hitC;
      pm.gmemLoadSectors += inst.l2.length;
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
    const netMeta = warpNetsMap.get(gw);
    const validDegs = (netMeta?.laneDegrees || []).filter((x) => x > 0);
    const minDeg = validDegs.length ? Math.min(...validDegs) : null;
    const maxDeg = validDegs.length ? Math.max(...validDegs) : null;
    const meanDeg = validDegs.length
      ? Math.round((validDegs.reduce((a, b) => a + b, 0) / validDegs.length) * 100) / 100
      : null;
    const degSpread = minDeg !== null && maxDeg !== null ? maxDeg - minDeg : null;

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
      minDeg,
      maxDeg,
      meanDeg,
      degSpread,
      laneDegrees: netMeta?.laneDegrees ?? null,
      laneOrigNetIds: netMeta?.laneOrigNetIds ?? null,
    });
  }

  // Reconstruct stall edges from W dependencies + stalls
  const edgeMap = new Map<string, StallEdge>();
  for (const inst of instOut) {
    if (inst.deps.length === 0 || inst.l1.length === 0) continue;
    const stallCyc = inst.l1.reduce((a, s) => a + (s[1] - s[0]), 0);
    if (stallCyc <= 0) continue;
    const prod = instByKid.get(inst.deps[inst.deps.length - 1]);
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
