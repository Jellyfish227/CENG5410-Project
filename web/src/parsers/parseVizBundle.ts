import type { PcMetric, PipelineInst, VizBundle } from '../types/trace';

export function hydrateBundle(bundle: VizBundle): VizBundle {
  const instByKid = new Map<number, PipelineInst>();
  const consumersByKid = new Map<number, number[]>();
  const pcByHex = new Map<string, PcMetric>();

  for (const inst of bundle.insts) {
    instByKid.set(inst.kid, inst);
    for (const prodKid of inst.deps) {
      let arr = consumersByKid.get(prodKid);
      if (!arr) {
        arr = [];
        consumersByKid.set(prodKid, arr);
      }
      arr.push(inst.kid);
    }
  }

  for (const pc of bundle.pcs) {
    pcByHex.set(pc.pc.toLowerCase(), pc);
  }

  bundle._instByKid = instByKid;
  bundle._consumersByKid = consumersByKid;
  bundle._pcByHex = pcByHex;
  return bundle;
}

export function parseVizBundleJson(rawText: string): VizBundle {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    throw new Error(`Invalid JSON in .viz.json bundle: ${(err as Error).message}`);
  }
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Bundle root must be a JSON object.');
  }
  const obj = parsed as Partial<VizBundle>;
  if (!Array.isArray(obj.insts) || !Array.isArray(obj.warps) || !obj.meta || !obj.metrics) {
    throw new Error('Missing required VizBundle fields (meta, metrics, warps, insts).');
  }
  if (!Array.isArray(obj.pcs)) obj.pcs = [];
  if (!Array.isArray(obj.stallEdges)) obj.stallEdges = [];
  if (!Array.isArray(obj.memTxns)) obj.memTxns = [];
  if (!Array.isArray(obj.spotlights)) obj.spotlights = [];
  if (!Array.isArray(obj.tags)) obj.tags = ['Custom Bundle'];
  return hydrateBundle(obj as VizBundle);
}
