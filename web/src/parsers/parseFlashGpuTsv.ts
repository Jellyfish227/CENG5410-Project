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

const LDST_SHORT_STAGE: Record<string, string> = {
  COAL_STALL: 'MEM_COAL',
  BK_CONF: 'MEM_BK',
  MSHR_RC_FAIL: 'MEM_MSHR',
  ICNT_RC_FAIL: 'MEM_ICNT',
  WB_ICNT_RC_FAIL: 'MEM_WBICNT',
  DATA_PORT_STALL: 'MEM_PORT',
};

const PIPE_TO_XSTAGE: Record<string, string> = {
  SP: 'X_FP',
  DP: 'X_DP',
  INTP: 'X_ALU',
  INT: 'X_ALU',
  SFU: 'X_SFU',
  MEM: 'X_MEM',
  LDST: 'X_MEM',
  X_FP: 'X_FP',
  X_DP: 'X_DP',
  X_ALU: 'X_ALU',
  X_SFU: 'X_SFU',
  X_MEM: 'X_MEM',
};

export async function readUploadedTextOrGzip(file: File): Promise<string> {
  if (file.name.endsWith('.gz')) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('This browser lacks DecompressionStream("gzip"); please upload an unzipped .tsv.');
    }
    const ds = new DecompressionStream('gzip');
    const decompressed = file.stream().pipeThrough(ds);
    return await new Response(decompressed).text();
  }
  return await file.text();
}

function parseKvExtra(extra: string): Record<string, string> {
  const out: Record<string, string> = {};
  if (!extra || extra === '-') return out;
  for (const part of extra.split(';')) {
    const eq = part.indexOf('=');
    if (eq > 0) {
      out[part.slice(0, eq)] = part.slice(eq + 1);
    }
  }
  return out;
}

function stageFromStall(cat: string, reason: string): string {
  if (cat === 'DEP_BARRIER') return 'STL_BAR';
  if (cat === 'DEP_SCOREBOARD') {
    if (reason === 'MEM_GLOBAL') return 'STL_GMEM';
    if (reason === 'MEM_SHARED') return 'STL_SMEM';
    if (reason === 'SP_INT') return 'STL_ALU';
    if (reason === 'SFU') return 'STL_SFU';
    if (reason === 'TENSOR') return 'STL_TC';
    return 'STL_DEP';
  }
  if (cat === 'RES_PIPE') return 'STL_PIPE';
  if (cat === 'RES_RF') return 'STL_RF';
  if (cat === 'NOT_SELECTED') return 'STL_NSEL';
  if (cat === 'IBUF_EMPTY') return 'STL_IBUF';
  return `STL_${cat.slice(0, 6) || 'OTH'}`;
}

function mapPipeStage(pipe: string, execUnit: string, op: string): string {
  if (execUnit && execUnit !== '-') {
    if (execUnit.includes('X')) return execUnit;
    if (PIPE_TO_XSTAGE[execUnit]) return PIPE_TO_XSTAGE[execUnit];
  }
  if (PIPE_TO_XSTAGE[pipe]) return PIPE_TO_XSTAGE[pipe];
  if (op === 'LD' || op === 'ST' || op === 'LDSM' || op === 'STMATRIX') return 'X_MEM';
  if (op === 'SFU') return 'X_SFU';
  if (op === 'DP') return 'X_DP';
  if (op === 'SP') return 'X_FP';
  return 'X_ALU';
}

function groupContiguousStalls(
  events: [number, string, string][],
  minCyc: number,
  maxCyc: number,
): StageTuple[] {
  const filtered = events
    .filter(([c]) => c >= minCyc && c < maxCyc)
    .sort((a, b) => a[0] - b[0]);
  if (filtered.length === 0) return [];
  const groups: StageTuple[] = [];
  let curS = filtered[0][0];
  let curE = curS + 1;
  let curStg = filtered[0][1];
  let curDet = filtered[0][2];
  for (let idx = 1; idx < filtered.length; idx++) {
    const [c, stg, det] = filtered[idx];
    if (c < curE) continue;
    if (c === curE && stg === curStg) {
      curE = c + 1;
      if (det && det !== '-' && !curDet.includes(det) && curDet.length < 80) {
        curDet = curDet === '-' ? det : `${curDet}, ${det}`;
      }
    } else {
      groups.push([curS, curE, curStg, curDet]);
      curS = c;
      curE = c + 1;
      curStg = stg;
      curDet = det;
    }
  }
  groups.push([curS, curE, curStg, curDet]);
  return groups;
}

interface RawInst {
  sm: number;
  warp: number;
  seq: number;
  uid: number;
  pc: string;
  op: string;
  space: string;
  latency: number;
  ptx: string;
  src: string;
  outRegs: string;
  inRegs: string;
  ifetchCyc: number | null;
  decodeCyc: number | null;
  flushCyc: number | null;
  flushReason: string;
  issueCyc: number | null;
  pipe: string;
  activeCnt: number;
  activeMask: number;
  liveCnt: number;
  lcta: number;
  cwarp: number;
  ocCyc: number | null;
  execCyc: number | null;
  execUnit: string;
  accessCount: number;
  completeCyc: number | null;
  stalls: [number, string, string][];
  ldstStalls: [number, string, string][];
  gmemReqs: { cyc: number; mfUid: string; addr: string; size: number; status: string }[];
  gmemProbes: { cyc: number; status: string }[];
  gmemResps: { cyc: number }[];
  depSeqs: Set<number>;
  depColls: { reg: string; pseq: number; ptype: string }[];
  gw?: number;
  kid?: number;
  retCyc?: number;
}

export function parseFlashGpuTsv(
  tsvText: string,
  nameHint = 'uploaded_trace',
  summaryJsonText?: string,
  manifestJsonText?: string,
): VizBundle {
  const summary = summaryJsonText ? JSON.parse(summaryJsonText) : {};
  const manifest = manifestJsonText ? JSON.parse(manifestJsonText) : {};
  let blockDimX = Number(manifest.block_dim || 0);
  const kernels = Array.isArray(summary.kernels) ? summary.kernels : [];
  if (kernels.length > 0 && blockDimX <= 0) {
    blockDimX = Number(kernels[0].block_dim?.[0] || 512);
  }
  if (blockDimX <= 0) blockDimX = 512;
  const warpsPerCta = Math.max(1, Math.ceil(blockDimX / 32));

  const warpDegMap = new Map<
    number,
    { minDeg: number; maxDeg: number; meanDeg: number; degSpread: number; laneDegs: number[]; laneNets: number[] }
  >();
  if (Array.isArray(manifest.nets)) {
    const byWarp = new Map<number, [number, number, number][]>();
    for (const n of manifest.nets) {
      const gw = Number(n.global_warp_id);
      if (!byWarp.has(gw)) byWarp.set(gw, []);
      byWarp.get(gw)!.push([Number(n.lane_id), Number(n.degree), Number(n.orig_net_id)]);
    }
    for (const [gw, items] of byWarp.entries()) {
      const laneDegs = new Array(32).fill(0);
      const laneNets = new Array(32).fill(-1);
      const degs: number[] = [];
      for (const [lane, deg, nid] of items) {
        if (lane >= 0 && lane < 32) {
          laneDegs[lane] = deg;
          laneNets[lane] = nid;
        }
        degs.push(deg);
      }
      warpDegMap.set(gw, {
        minDeg: Math.min(...degs),
        maxDeg: Math.max(...degs),
        meanDeg: degs.reduce((a, b) => a + b, 0) / degs.length,
        degSpread: Math.max(...degs) - Math.min(...degs),
        laneDegs,
        laneNets,
      });
    }
  }

  const smWarpMeta = new Map<string, { gw: number; lcta: number; cwarp: number; dyn: number }>();
  for (const w of summary.warps || []) {
    const sm = Number(w.sm_id);
    const warp = Number(w.warp_id);
    const lcta = Number(w.logical_cta_id ?? -1);
    const cwarp = Number(w.cta_warp_id ?? -1);
    const dyn = Number(w.dyn_warp_id ?? warp);
    const gw = lcta >= 0 && cwarp >= 0 ? lcta * warpsPerCta + cwarp : dyn;
    smWarpMeta.set(`${sm}:${warp}`, { gw, lcta, cwarp, dyn });
  }

  const pcMetaMap = new Map<string, any>();
  for (const p of summary.pcs || []) {
    pcMetaMap.set(String(p.pc).toLowerCase(), p);
  }

  const ifetchWindows = new Map<string, number[]>();
  const insts = new Map<string, RawInst>();
  const uidToKey = new Map<string, string>();
  const mfRecords = new Map<string, any>();
  const respsByKey = new Map<string, number[]>();
  let kernelNameFromTrace = 'computeHPWL';

  const ensureInst = (sm: number, warp: number, seq: number): RawInst => {
    const k = `${sm}:${warp}:${seq}`;
    let rec = insts.get(k);
    if (!rec) {
      rec = {
        sm,
        warp,
        seq,
        uid: 0,
        pc: '0x0',
        op: 'OTHER',
        space: 'NONE',
        latency: 1,
        ptx: '',
        src: '',
        outRegs: '-',
        inRegs: '-',
        ifetchCyc: null,
        decodeCyc: null,
        flushCyc: null,
        flushReason: '',
        issueCyc: null,
        pipe: '',
        activeCnt: 32,
        activeMask: 0xffffffff >>> 0,
        liveCnt: 32,
        lcta: -1,
        cwarp: -1,
        ocCyc: null,
        execCyc: null,
        execUnit: '',
        accessCount: 0,
        completeCyc: null,
        stalls: [],
        ldstStalls: [],
        gmemReqs: [],
        gmemProbes: [],
        gmemResps: [],
        depSeqs: new Set<number>(),
        depColls: [],
      };
      insts.set(k, rec);
    }
    return rec;
  };

  const lines = tsvText.split(/\r?\n/);
  for (const rawLine of lines) {
    if (!rawLine || rawLine.startsWith('#')) continue;
    const parts = rawLine.split('\t');
    if (parts.length < 12) continue;
    const [ev, cycS, smS, warpS, seqS, uidS, pcS, a1, a2, a3, a4, extra] = parts;
    const cyc = parseInt(cycS, 10);
    const sm = parseInt(smS, 10);
    const warp = parseInt(warpS, 10);
    const seq = parseInt(seqS, 10);
    const uid = parseInt(uidS, 10);
    const pc = pcS.toLowerCase();

    if (ev === 'KERNEL_START') {
      if (a3 && a3 !== '-') kernelNameFromTrace = a3;
    } else if (ev === 'WARP_INIT') {
      const lcta = parseInt(a2, 10);
      const cwarp = parseInt(a3, 10);
      const dyn = parseInt(a4, 10);
      const gw = lcta >= 0 && cwarp >= 0 ? lcta * warpsPerCta + cwarp : dyn;
      smWarpMeta.set(`${sm}:${warp}`, { gw, lcta, cwarp, dyn });
    } else if (ev === 'IFETCH') {
      const fk = `${sm}:${warp}:${pc}`;
      if (!ifetchWindows.has(fk)) ifetchWindows.set(fk, []);
      ifetchWindows.get(fk)!.push(cyc);
    } else if (ev === 'DECODE') {
      const rec = ensureInst(sm, warp, seq);
      rec.decodeCyc = cyc;
      rec.pc = pc;
      rec.op = a2;
      rec.space = a3;
      rec.latency = Math.max(1, parseInt(a4, 10) || 1);
      const kv = parseKvExtra(extra);
      rec.outRegs = kv.out || '-';
      rec.inRegs = kv.in || '-';
      rec.src = kv.src || '';
      rec.ptx = kv.ptx || pcMetaMap.get(pc)?.ptx || '';
      const cand = ifetchWindows.get(`${sm}:${warp}:${pc}`);
      if (cand) {
        while (cand.length > 0 && cand[0] < cyc - 200) cand.shift();
        if (cand.length > 0 && cand[0] < cyc) rec.ifetchCyc = cand.shift()!;
      }
    } else if (ev === 'IBUF_FLUSH') {
      if (seq !== 0) {
        const rec = ensureInst(sm, warp, seq);
        rec.flushCyc = cyc;
        rec.flushReason = a2;
        if (rec.pc === '0x0') rec.pc = pc;
      }
    } else if (ev === 'STALL') {
      if (seq === 0) continue;
      const rec = ensureInst(sm, warp, seq);
      if (rec.pc === '0x0' && pc !== '0x0') rec.pc = pc;
      const stg = stageFromStall(a1, a2);
      let det = `${a1}:${a2}`;
      if (extra && extra !== '-') {
        det += ` (${extra})`;
        for (const tok of extra.split(',')) {
          const m = tok.trim().match(/^(r\d+):uid(\d+):seq(\d+):(.+)$/);
          if (m) {
            const pseq = parseInt(m[3], 10);
            if (pseq > 0 && pseq !== seq) {
              rec.depSeqs.add(pseq);
              rec.depColls.push({ reg: m[1], pseq, ptype: m[4] });
            }
          }
        }
      }
      rec.stalls.push([cyc, stg, det]);
    } else if (ev === 'ISSUE') {
      if (seq === 0) continue;
      const rec = ensureInst(sm, warp, seq);
      rec.uid = uid;
      rec.pc = pc;
      rec.issueCyc = cyc;
      rec.pipe = a2;
      rec.activeCnt = parseInt(a3, 10) || 32;
      rec.activeMask = (parseInt(a4, 16) >>> 0) || 0;
      const kv = parseKvExtra(extra);
      rec.liveCnt = kv.live ? parseInt(kv.live, 10) : 32;
      if (kv.lcta !== undefined && kv.cwarp !== undefined) {
        rec.lcta = parseInt(kv.lcta, 10);
        rec.cwarp = parseInt(kv.cwarp, 10);
      }
      if (kv.op && rec.op === 'OTHER') rec.op = kv.op;
      if (kv.space && rec.space === 'NONE') rec.space = kv.space;
      if (!rec.ptx && pcMetaMap.has(pc)) {
        const pm = pcMetaMap.get(pc);
        rec.ptx = pm.ptx || '';
        if (!rec.src && pm.src_file) rec.src = `${pm.src_file}:${pm.src_line || 0}`;
      }
      if (uid > 0) uidToKey.set(`${sm}:${uid}`, `${sm}:${warp}:${seq}`);
    } else if (ev === 'OC_READY') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec) rec.ocCyc = cyc;
    } else if (ev === 'EXEC_START') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec) {
        if (rec.execCyc === null) rec.execCyc = cyc;
        rec.execUnit = a1;
        rec.accessCount = parseInt(a2, 10) || 0;
      }
    } else if (ev === 'LDST_STALL') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec) {
        const stg = LDST_SHORT_STAGE[a1] || `MEM_${a1.slice(0, 6)}`;
        rec.ldstStalls.push([cyc, stg, `${a1} (rem=${a2})`]);
      }
    } else if (ev === 'GMEM_REQ') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec && key) {
        rec.gmemReqs.push({ cyc, mfUid: a1, addr: a2, size: parseInt(a3, 10) || 32, status: a4 });
        const mfNum = parseInt(a1, 10);
        if (mfNum > 0) {
          const kv = parseKvExtra(extra);
          mfRecords.set(`${sm}:${mfNum}`, {
            mfUid: mfNum,
            reqCyc: cyc,
            probeCyc: null,
            respCyc: null,
            key,
            pc,
            addr: a2,
            size: parseInt(a3, 10) || 32,
            status:
              a4 === 'BYPASS_ICNT'
                ? 'GMEM_BYP'
                : a4 === 'MISS' || a4 === 'HIT_RESERVED'
                  ? 'DRAM_MISS'
                  : 'L1_HIT',
            laneMask: kv.lane ? parseInt(kv.lane, 16) >>> 0 : 0xffffffff,
            secMask: kv.sec || '0x0',
          });
        }
      }
    } else if (ev === 'GMEM_L1_PROBE') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec) rec.gmemProbes.push({ cyc, status: a3 });
      const mfNum = parseInt(a1, 10);
      const mfr = mfRecords.get(`${sm}:${mfNum}`);
      if (mfr) {
        mfr.probeCyc = cyc;
        if (a3 === 'HIT') mfr.status = 'L1_HIT';
        else if (a3 === 'HIT_RESERVED') mfr.status = 'HIT_RESERVED';
        else if (a3 === 'MISS') mfr.status = 'DRAM_MISS';
      }
    } else if (ev === 'GMEM_RESP') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec) rec.gmemResps.push({ cyc });
      const mfNum = parseInt(a1, 10);
      if (mfNum > 0 && mfRecords.has(`${sm}:${mfNum}`)) {
        mfRecords.get(`${sm}:${mfNum}`).respCyc = cyc;
      } else if (key) {
        if (!respsByKey.has(key)) respsByKey.set(key, []);
        respsByKey.get(key)!.push(cyc);
      }
    } else if (ev === 'COMPLETE') {
      const key = uid > 0 ? uidToKey.get(`${sm}:${uid}`) : `${sm}:${warp}:${seq}`;
      const rec = key ? insts.get(key) : undefined;
      if (rec) rec.completeCyc = cyc;
    }
  }

  interface PreparedRow {
    raw: RawInst;
    key: string;
    gw: number;
    startCyc: number;
    retCyc: number;
    flushed: boolean;
    l0: StageTuple[];
    l1: StageTuple[];
    l2: StageTuple[];
    l3: SimtTuple[];
    mem?: PipelineInst['mem'];
  }

  const prepared: PreparedRow[] = [];
  for (const [key, rec] of insts.entries()) {
    if (rec.decodeCyc === null && rec.issueCyc === null) continue;
    if (rec.issueCyc === null && rec.flushCyc === null) continue;
    const wm = smWarpMeta.get(`${rec.sm}:${rec.warp}`);
    const gw =
      rec.lcta >= 0 && rec.cwarp >= 0
        ? rec.lcta * warpsPerCta + rec.cwarp
        : (wm?.gw ?? rec.warp);
    rec.gw = gw;

    if (rec.issueCyc === null && rec.flushCyc !== null) {
      const sCyc = rec.ifetchCyc ?? rec.decodeCyc ?? rec.flushCyc;
      const fCyc = Math.max(sCyc + 1, rec.flushCyc);
      const dCyc = rec.decodeCyc ?? sCyc;
      const l0: StageTuple[] =
        rec.ifetchCyc !== null && rec.ifetchCyc < dCyc
          ? [
              [rec.ifetchCyc, dCyc, 'F'],
              [dCyc, fCyc, 'D'],
            ]
          : [[sCyc, fCyc, 'D']];
      const l1 = groupContiguousStalls(rec.stalls, dCyc, fCyc);
      rec.retCyc = fCyc;
      prepared.push({
        raw: rec,
        key,
        gw,
        startCyc: sCyc,
        retCyc: fCyc,
        flushed: true,
        l0,
        l1,
        l2: [],
        l3: [],
      });
      continue;
    }

    const issueCyc = rec.issueCyc!;
    const decodeCyc = rec.decodeCyc ?? issueCyc;
    let startCyc = rec.ifetchCyc !== null && rec.ifetchCyc < decodeCyc ? rec.ifetchCyc : decodeCyc;
    if (startCyc > issueCyc) startCyc = issueCyc;

    const ocCyc = rec.ocCyc;
    let execCyc = rec.execCyc;
    if (execCyc === null) {
      execCyc = ocCyc !== null && ocCyc > issueCyc ? ocCyc : issueCyc + 1;
    }
    if (execCyc < issueCyc) execCyc = issueCyc;

    const maxResp = rec.gmemResps.reduce((m, r) => Math.max(m, r.cyc), 0);
    const maxReq = rec.gmemReqs.reduce((m, r) => Math.max(m, r.cyc), 0);
    const maxLdst = rec.ldstStalls.reduce((m, s) => Math.max(m, s[0]), 0);
    let compCyc = rec.completeCyc;
    if (compCyc === null) {
      compCyc = Math.max(execCyc + rec.latency, maxResp, maxReq, maxLdst);
    }
    if (compCyc <= execCyc) {
      compCyc = Math.max(execCyc + 1, maxResp + 1, maxLdst + 1);
    }
    let retCyc = Math.max(compCyc + 1, maxResp + 1, maxLdst + 1);

    const l0: StageTuple[] = [];
    let cur = startCyc;
    if (rec.ifetchCyc !== null && rec.ifetchCyc < decodeCyc) {
      l0.push([rec.ifetchCyc, decodeCyc, 'F']);
      cur = decodeCyc;
    }
    if (issueCyc > cur) {
      const dEnd = Math.min(issueCyc, cur + 1);
      l0.push([cur, dEnd, 'D']);
      if (dEnd < issueCyc) l0.push([dEnd, issueCyc, 'SCH']);
      cur = issueCyc;
    }
    if (execCyc > cur) {
      if (ocCyc !== null && ocCyc > cur && ocCyc < execCyc) {
        l0.push([cur, ocCyc, 'IS']);
        l0.push([ocCyc, execCyc, 'OC']);
      } else {
        l0.push([cur, execCyc, 'IS']);
      }
      cur = execCyc;
    }
    const xStage = mapPipeStage(rec.pipe, rec.execUnit, rec.op);
    const xEnd = Math.max(cur + 1, compCyc);
    if (xEnd >= retCyc) retCyc = xEnd + 1;
    l0.push([cur, xEnd, xStage]);
    l0.push([xEnd, retCyc, 'WB']);

    const l1: StageTuple[] = [];
    let l1Cursor = startCyc;
    for (const [ss, se, sname, sdet] of groupContiguousStalls(rec.stalls, decodeCyc, issueCyc)) {
      if (ss >= l1Cursor && se > ss) {
        l1.push([ss, se, sname, sdet]);
        l1Cursor = se;
      }
    }
    for (const [ss, se, sname, sdet] of groupContiguousStalls(
      rec.ldstStalls,
      Math.max(l1Cursor, cur),
      retCyc,
    )) {
      if (ss >= l1Cursor && se > ss) {
        l1.push([ss, se, sname, sdet]);
        l1Cursor = se;
      }
    }

    const l2: StageTuple[] = [];
    let memInfo: PipelineInst['mem'] | undefined;
    if (rec.gmemReqs.length > 0) {
      const reqMin = Math.max(
        cur,
        rec.gmemReqs.reduce((m, r) => Math.min(m, r.cyc), Infinity),
      );
      const probeMin =
        rec.gmemProbes.length > 0
          ? rec.gmemProbes.reduce((m, p) => Math.min(m, p.cyc), Infinity)
          : null;
      const respMax =
        rec.gmemResps.length > 0
          ? rec.gmemResps.reduce((m, r) => Math.max(m, r.cyc), 0)
          : compCyc - 1;
      const memEnd = Math.min(retCyc, Math.max(reqMin + 1, respMax + 1, compCyc));
      const statuses = rec.gmemReqs.map((r) => r.status).concat(rec.gmemProbes.map((p) => p.status));
      const nHit = statuses.filter((x) => x === 'HIT').length;
      const nMiss = statuses.filter((x) => x === 'MISS').length;
      const nHres = statuses.filter((x) => x === 'HIT_RESERVED').length;
      const nByp = rec.gmemReqs.filter((r) => r.status === 'BYPASS_ICNT').length;
      const det = `reqs=${rec.gmemReqs.length} hit=${nHit} miss=${nMiss} hres=${nHres} byp=${nByp}`;
      if (nByp > 0 && nHit === 0 && nMiss === 0) {
        l2.push([reqMin, memEnd, 'GMEM_BYP', det]);
      } else if (probeMin !== null && reqMin < probeMin && probeMin < memEnd) {
        l2.push([reqMin, probeMin, 'L1_LATQ', det]);
        l2.push([probeMin, memEnd, nMiss > 0 || nHres > 0 ? 'DRAM_MISS' : 'L1_HIT', det]);
      } else {
        l2.push([reqMin, memEnd, nMiss > 0 || nHres > 0 ? 'DRAM_MISS' : 'L1_HIT', det]);
      }
      memInfo = {
        reqCount: rec.gmemReqs.length,
        hits: nHit,
        misses: nMiss,
        hitReserved: nHres,
        bypass: nByp,
        sectors: Math.max(rec.accessCount, rec.gmemReqs.length),
      };
    }

    const l3: SimtTuple[] = [[issueCyc, xEnd, rec.activeCnt]];
    rec.retCyc = retCyc;
    prepared.push({
      raw: rec,
      key,
      gw,
      startCyc,
      retCyc,
      flushed: false,
      l0,
      l1,
      l2,
      l3,
      mem: memInfo,
    });
  }

  prepared.sort(
    (a, b) =>
      a.startCyc - b.startCyc ||
      a.raw.sm - b.raw.sm ||
      a.raw.warp - b.raw.warp ||
      a.raw.seq - b.raw.seq,
  );

  const seqToKid = new Map<string, number>();
  prepared.forEach((p, kid) => {
    p.raw.kid = kid;
    seqToKid.set(p.key, kid);
  });

  const lastWriter = new Map<string, number>();
  for (const p of prepared) {
    if (p.flushed) continue;
    const r = p.raw;
    if (r.inRegs && r.inRegs !== '-') {
      for (const reg of r.inRegs.split(',')) {
        const tr = reg.trim();
        if (!tr) continue;
        const pseq = lastWriter.get(`${r.sm}:${r.warp}:${tr}`);
        if (pseq !== undefined && pseq !== r.seq) r.depSeqs.add(pseq);
      }
    }
    if (r.outRegs && r.outRegs !== '-') {
      for (const reg of r.outRegs.split(',')) {
        const tr = reg.trim();
        if (tr) lastWriter.set(`${r.sm}:${r.warp}:${tr}`, r.seq);
      }
    }
  }

  let depEdgeCount = 0;
  const instOut: PipelineInst[] = [];
  for (let kid = 0; kid < prepared.length; kid++) {
    const p = prepared[kid];
    const r = p.raw;
    const depKids = Array.from(r.depSeqs)
      .sort((a, b) => a - b)
      .map((pseq) => seqToKid.get(`${r.sm}:${r.warp}:${pseq}`))
      .filter((pk): pk is number => pk !== undefined && pk < kid);
    if (!p.flushed) depEdgeCount += depKids.length;

    const seenColl = new Set<string>();
    const depRegs: PipelineInst['depRegs'] = [];
    for (const c of r.depColls) {
      const pkid = seqToKid.get(`${r.sm}:${r.warp}:${c.pseq}`);
      if (pkid !== undefined && pkid < kid && !seenColl.has(`${c.reg}:${pkid}`)) {
        seenColl.add(`${c.reg}:${pkid}`);
        depRegs.push({ reg: c.reg, prodKid: pkid, prodType: c.ptype });
      }
    }

    instOut.push({
      kid,
      seq: r.seq,
      uid: r.uid,
      sm: r.sm,
      hwWarp: r.warp,
      gw: p.gw,
      pc: r.pc,
      op: r.op,
      space: r.space,
      pipe: r.pipe,
      execUnit: r.execUnit,
      ptx: r.ptx,
      src: r.src,
      outRegs: r.outRegs,
      inRegs: r.inRegs,
      activeCnt: r.activeCnt,
      activeMask: r.activeMask,
      liveCnt: r.liveCnt,
      flushed: p.flushed,
      startCyc: p.startCyc,
      decodeCyc: r.decodeCyc,
      issueCyc: r.issueCyc,
      ocCyc: r.ocCyc,
      execCyc: r.execCyc,
      completeCyc: r.completeCyc,
      retCyc: p.retCyc,
      l0: p.l0,
      l1: p.l1,
      l2: p.l2,
      l3: p.l3,
      deps: depKids,
      depRegs,
      ...(p.mem ? { mem: p.mem } : {}),
    });
  }

  const memTxns: MemTxn[] = [];
  for (const mfr of mfRecords.values()) {
    const instObj = insts.get(mfr.key);
    if (!instObj || instObj.kid === undefined) continue;
    let respCyc = mfr.respCyc;
    if (respCyc === null) {
      const kr = respsByKey.get(mfr.key);
      if (kr && kr.length > 0) respCyc = Math.max(...kr);
      else if (instObj.completeCyc !== null) respCyc = instObj.completeCyc;
      else respCyc = (instObj.retCyc ?? mfr.reqCyc + 1) - 1;
    }
    if (respCyc < mfr.reqCyc) respCyc = mfr.reqCyc + 1;
    memTxns.push({
      id: 0,
      mfUid: mfr.mfUid,
      reqCyc: mfr.reqCyc,
      probeCyc: mfr.probeCyc,
      respCyc,
      latency: respCyc - mfr.reqCyc,
      gw: instObj.gw ?? instObj.warp,
      kid: instObj.kid,
      seq: instObj.seq,
      pc: mfr.pc,
      addr: mfr.addr,
      size: mfr.size,
      status: mfr.status,
      laneMask: mfr.laneMask,
      secMask: mfr.secMask,
    });
  }
  memTxns.sort((a, b) => a.reqCyc - b.reqCyc || a.mfUid - b.mfUid);
  memTxns.forEach((t, idx) => {
    t.id = idx;
  });

  // Synthesize warps & PCs from trace if summary.json was omitted
  let warpsOut: WarpMetric[] = [];
  if (Array.isArray(summary.warps) && summary.warps.length > 0) {
    warpsOut = summary.warps.map((w: any) => {
      const lcta = Number(w.logical_cta_id ?? -1);
      const cwarp = Number(w.cta_warp_id ?? -1);
      const gw = lcta >= 0 && cwarp >= 0 ? lcta * warpsPerCta + cwarp : Number(w.dyn_warp_id ?? w.warp_id);
      const wIssued = Number(w.issued_insts);
      const wAct = Number(w.active_lane_slots_issued);
      const wd = warpDegMap.get(gw);
      return {
        gw,
        sm: Number(w.sm_id),
        hwWarp: Number(w.warp_id),
        lcta,
        cwarp,
        firstCycle: Number(w.first_cycle),
        lastCycle: Number(w.last_cycle),
        lifetimeCycles: Number(w.lifetime_cycles),
        issuedInsts: wIssued,
        activeLaneSlots: wAct,
        inactiveLaneSlots: Number(w.inactive_lane_slots_issued),
        exitedLaneSlots: Number(w.exited_lane_slots_issued),
        simtEfficiency: wIssued > 0 ? wAct / (32 * wIssued) : 0,
        stallDepGmem: Number(w.stall_dep_gmem_cycles),
        stallDepSmem: Number(w.stall_dep_shared_cycles),
        stallDepAlu: Number(w.stall_dep_alu_cycles),
        stallDepSfu: Number(w.stall_dep_sfu_cycles),
        stallDepBarrier: Number(w.stall_dep_barrier_cycles),
        stallDepOther: Number(w.stall_dep_other_cycles),
        stallResPipe: Number(w.stall_res_pipe_cycles),
        stallResRf: Number(w.stall_res_rf_cycles),
        stallNotSelected: Number(w.stall_not_selected_cycles),
        stallIbufEmpty: Number(w.stall_ibuf_empty_cycles),
        ldstCoal: Number(w.ldst_coal_stall_cycles),
        ldstBkConf: Number(w.ldst_bk_conf_cycles),
        ldstMshr: Number(w.ldst_mshr_stall_cycles),
        ldstIcnt: Number(w.ldst_icnt_stall_cycles),
        gmemLoadInsts: Number(w.gmem_load_insts),
        gmemLoadSectors: Number(w.gmem_load_sectors),
        gmemL1Hits: Number(w.gmem_l1_hits),
        gmemL1Misses: Number(w.gmem_l1_misses),
        gmemL1HitReserved: Number(w.gmem_l1_hit_reserved),
        minDeg: wd?.minDeg ?? null,
        maxDeg: wd?.maxDeg ?? null,
        meanDeg: wd ? Number(wd.meanDeg.toFixed(2)) : null,
        degSpread: wd?.degSpread ?? null,
        laneDegrees: wd?.laneDegs ?? null,
        laneOrigNetIds: wd?.laneNets ?? null,
      };
    });
  } else {
    const byGw = new Map<number, PipelineInst[]>();
    for (const inst of instOut) {
      if (inst.flushed) continue;
      if (!byGw.has(inst.gw)) byGw.set(inst.gw, []);
      byGw.get(inst.gw)!.push(inst);
    }
    for (const [gw, list] of Array.from(byGw.entries()).sort((a, b) => a[0] - b[0])) {
      const fc = Math.min(...list.map((x) => x.startCyc));
      const lc = Math.max(...list.map((x) => x.retCyc));
      const wAct = list.reduce((s, x) => s + x.activeCnt, 0);
      const wInact = list.reduce((s, x) => s + Math.max(0, x.liveCnt - x.activeCnt), 0);
      const wExit = list.reduce((s, x) => s + Math.max(0, 32 - x.liveCnt), 0);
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
        inactiveLaneSlots: wInact,
        exitedLaneSlots: wExit,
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
        gmemLoadInsts: list.filter((x) => x.op === 'LD' && x.space === 'GLOBAL').length,
        gmemLoadSectors: list.reduce((s, x) => s + (x.mem?.sectors || 0), 0),
        gmemL1Hits: list.reduce((s, x) => s + (x.mem?.hits || 0), 0),
        gmemL1Misses: list.reduce((s, x) => s + (x.mem?.misses || 0), 0),
        gmemL1HitReserved: list.reduce((s, x) => s + (x.mem?.hitReserved || 0), 0),
        minDeg: warpDegMap.get(gw)?.minDeg ?? null,
        maxDeg: warpDegMap.get(gw)?.maxDeg ?? null,
        meanDeg: warpDegMap.get(gw)?.meanDeg ?? null,
        degSpread: warpDegMap.get(gw)?.degSpread ?? null,
        laneDegrees: warpDegMap.get(gw)?.laneDegs ?? null,
        laneOrigNetIds: warpDegMap.get(gw)?.laneNets ?? null,
      });
    }
  }

  let pcsOut: PcMetric[] = [];
  if (Array.isArray(summary.pcs) && summary.pcs.length > 0) {
    pcsOut = summary.pcs.map((p: any) => ({
      pc: String(p.pc).toLowerCase(),
      op: p.op,
      space: p.space,
      srcFile: p.src_file || '',
      srcLine: Number(p.src_line || 0),
      ptx: p.ptx || '',
      issueCount: Number(p.issue_count),
      activeLanesSum: Number(p.active_lanes_sum),
      inactiveLanesSum: Number(p.inactive_lanes_sum),
      stallDepGmem: Number(p.stall_dep_gmem_cycles),
      stallDepAlu: Number(p.stall_dep_alu_cycles),
      stallDepOther: Number(p.stall_dep_other_cycles),
      stallRes: Number(p.stall_res_cycles),
      stallNotSelected: Number(p.stall_not_selected_cycles),
      ldstStall: Number(p.ldst_stall_cycles),
      gmemLoadSectors: Number(p.gmem_load_sectors),
      gmemL1Hits: Number(p.gmem_l1_hits),
      gmemL1Misses: Number(p.gmem_l1_misses),
      gmemL1HitReserved: Number(p.gmem_l1_hit_reserved),
      execLatencySum: Number(p.exec_latency_sum),
      completedCount: Number(p.completed_count),
    }));
  } else {
    const byPc = new Map<string, PcMetric>();
    for (const inst of instOut) {
      if (inst.flushed) continue;
      let pm = byPc.get(inst.pc);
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
        byPc.set(inst.pc, pm);
      }
      pm.issueCount += 1;
      pm.activeLanesSum += inst.activeCnt;
      pm.inactiveLanesSum += Math.max(0, 32 - inst.activeCnt);
      pm.gmemLoadSectors += inst.mem?.sectors || 0;
      pm.gmemL1Hits += inst.mem?.hits || 0;
      pm.gmemL1Misses += inst.mem?.misses || 0;
      pm.gmemL1HitReserved += inst.mem?.hitReserved || 0;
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
    pcsOut = Array.from(byPc.values());
  }

  let edgesOut: StallEdge[] = [];
  if (Array.isArray(summary.stall_edges) && summary.stall_edges.length > 0) {
    edgesOut = summary.stall_edges.map((e: any) => ({
      producerPc: String(e.producer_pc).toLowerCase(),
      consumerPc: String(e.consumer_pc).toLowerCase(),
      producerType: e.producer_type,
      stallCycles: Number(e.stall_cycles),
    }));
  } else {
    const edgeAgg = new Map<string, StallEdge>();
    for (const inst of instOut) {
      for (const dr of inst.depRegs) {
        const prod = instOut[dr.prodKid];
        if (!prod) continue;
        const ek = `${prod.pc}->${inst.pc}:${dr.prodType}`;
        const val = inst.l1
          .filter((s) => s[2].startsWith('STL_'))
          .reduce((a, s) => a + (s[1] - s[0]), 0);
        if (val > 0) {
          const cur = edgeAgg.get(ek) || {
            producerPc: prod.pc,
            consumerPc: inst.pc,
            producerType: dr.prodType,
            stallCycles: 0,
          };
          cur.stallCycles += val;
          edgeAgg.set(ek, cur);
        }
      }
    }
    edgesOut = Array.from(edgeAgg.values());
  }

  const cycMin = instOut.reduce((m, i) => Math.min(m, i.startCyc), Infinity);
  const cycMax = instOut.reduce((m, i) => Math.max(m, i.retCyc), 0);
  const safeMin = Number.isFinite(cycMin) ? cycMin : 0;
  const safeMax = Math.max(safeMin + 10, cycMax);
  const lifetimes = warpsOut.filter((w) => w.issuedInsts > 0).map((w) => w.lifetimeCycles).sort((a, b) => a - b);
  const medianLife =
    lifetimes.length === 0
      ? 0
      : lifetimes.length % 2 === 1
        ? lifetimes[(lifetimes.length - 1) / 2]
        : (lifetimes[lifetimes.length / 2 - 1] + lifetimes[lifetimes.length / 2]) / 2;

  const sumF = (fn: (w: WarpMetric) => number) => warpsOut.reduce((s, w) => s + fn(w), 0);
  const totalIssued = sumF((w) => w.issuedInsts);
  const totalAct = sumF((w) => w.activeLaneSlots);
  const gLoads = sumF((w) => w.gmemLoadInsts);
  const gSecs = sumF((w) => w.gmemLoadSectors);
  const gHits = sumF((w) => w.gmemL1Hits);
  const gMiss = sumF((w) => w.gmemL1Misses);
  const gHres = sumF((w) => w.gmemL1HitReserved);
  const gProbes = gHits + gMiss + gHres;
  const sGmem = sumF((w) => w.stallDepGmem);
  const sSmem = sumF((w) => w.stallDepSmem);
  const sAlu = sumF((w) => w.stallDepAlu);
  const sSfu = sumF((w) => w.stallDepSfu);
  const sBar = sumF((w) => w.stallDepBarrier);
  const sOth = sumF((w) => w.stallDepOther);
  const sPipe = sumF((w) => w.stallResPipe);
  const sRf = sumF((w) => w.stallResRf);
  const sNsel = sumF((w) => w.stallNotSelected);
  const sIbuf = sumF((w) => w.stallIbufEmpty);
  const lCoal = sumF((w) => w.ldstCoal);
  const lBk = sumF((w) => w.ldstBkConf);
  const lMshr = sumF((w) => w.ldstMshr);
  const lIcnt = sumF((w) => w.ldstIcnt);
  const k0 = kernels[0] || {};

  return hydrateBundle({
    version: 1,
    id: `custom_${Date.now()}_${nameHint.replace(/[^a-zA-Z0-9_-]/g, '_')}`,
    title: `Uploaded · ${nameHint}`,
    category: 'custom',
    subtitle: `${warpsOut.length} warps · ${instOut.length} instructions · parsed client-side from TSV`,
    description: `Client-side parsed FlashGPU-Sim trace (${nameHint}).`,
    tags: ['Uploaded TSV', summaryJsonText ? '+summary.json' : 'trace-only'],
    spotlights: [
      {
        id: 'opening',
        label: 'Opening Window',
        summary: 'First 600 cycles of uploaded trace.',
        cycleStart: safeMin,
        cycleEnd: Math.min(safeMax, safeMin + 600),
      },
    ],
    meta: {
      workload: manifest.workload || nameHint,
      order: manifest.order || 'uploaded',
      kernelName: k0.name || kernelNameFromTrace,
      gridDim: k0.grid_dim || [1, 1, 1],
      blockDim: k0.block_dim || [blockDimX, 1, 1],
      cycleMin: safeMin,
      cycleMax: safeMax,
      kernelCycles: Number(k0.kernel_cycles || safeMax - safeMin),
      simInsn: Number(k0.sim_insn || 0),
      preprocessUs: Number(manifest.preprocess_us || 0),
      numNets: Number(manifest.num_nets || 0),
      numPins: Number(manifest.num_pins || 0),
    },
    metrics: {
      activeWarps: lifetimes.length,
      issuedWarpInsts: totalIssued,
      retiredInsts: instOut.filter((i) => !i.flushed).length,
      flushedInsts: instOut.filter((i) => i.flushed).length,
      activeLaneSlots: totalAct,
      inactiveLaneSlots: sumF((w) => w.inactiveLaneSlots),
      exitedLaneSlots: sumF((w) => w.exitedLaneSlots),
      simtEfficiency: totalIssued > 0 ? totalAct / (totalIssued * 32) : 0,
      warpLifetimeMin: lifetimes[0] || 0,
      warpLifetimeMedian: medianLife,
      warpLifetimeMax: lifetimes[lifetimes.length - 1] || 0,
      warpLifetimeSkewRatio:
        lifetimes.length > 0 && lifetimes[0] > 0
          ? lifetimes[lifetimes.length - 1] / lifetimes[0]
          : 0,
      stallCyclesTotal: sGmem + sSmem + sAlu + sSfu + sBar + sOth + sPipe + sRf + sNsel + sIbuf,
      stallDepGmem: sGmem,
      stallDepSmem: sSmem,
      stallDepAlu: sAlu,
      stallDepSfu: sSfu,
      stallDepBarrier: sBar,
      stallDepOther: sOth,
      stallResPipe: sPipe,
      stallResRf: sRf,
      stallNotSelected: sNsel,
      stallIbufEmpty: sIbuf,
      ldstStallsTotal: lCoal + lBk + lMshr + lIcnt,
      ldstCoal: lCoal,
      ldstBkConf: lBk,
      ldstMshr: lMshr,
      ldstIcnt: lIcnt,
      gmemLoadInsts: gLoads,
      gmemLoadSectors: gSecs,
      sectorsPerGmemLoad: gLoads > 0 ? gSecs / gLoads : 0,
      gmemL1Hits: gHits,
      gmemL1Misses: gMiss,
      gmemL1HitReserved: gHres,
      gmemL1HitRate: gProbes > 0 ? gHits / gProbes : 0,
      depEdgeCount,
    },
    warps: warpsOut,
    pcs: pcsOut,
    stallEdges: edgesOut,
    insts: instOut,
    memTxns,
  });
}
