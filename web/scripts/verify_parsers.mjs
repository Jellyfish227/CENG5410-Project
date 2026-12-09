import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { build } from 'rolldown';

const webDir = path.resolve(import.meta.dirname, '..');
const repoRoot = path.resolve(webDir, '..');

await build({
  input: [
    path.join(webDir, 'src/parsers/parseVizBundle.ts'),
    path.join(webDir, 'src/parsers/parseFlashGpuTsv.ts'),
    path.join(webDir, 'src/parsers/parseKanata.ts'),
  ],
  output: {
    dir: '/tmp/fgsim_parsers_out',
    format: 'esm',
  },
});

const { parseVizBundleJson } = await import('/tmp/fgsim_parsers_out/parseVizBundle.js');
const { parseFlashGpuTsv } = await import('/tmp/fgsim_parsers_out/parseFlashGpuTsv.js');
const { parseKanataLog } = await import('/tmp/fgsim_parsers_out/parseKanata.js');

// 1. Test parseVizBundleJson
const bundlePath = path.join(webDir, 'public/traces/micro_skewed.viz.json');
const b1 = parseVizBundleJson(fs.readFileSync(bundlePath, 'utf-8'));
assert.equal(b1.insts.length, 237);
assert.ok(b1._instByKid.size === 237);
assert.ok(b1._consumersByKid.size > 0);
assert.ok(b1.memTxns.length >= 45);
console.log(`PASS parseVizBundleJson: insts=${b1.insts.length}, memTxns=${b1.memTxns.length}`);

// 2. Test parseFlashGpuTsv against trace.tsv.gz + summary.json + manifest.json
const tsvText = zlib.gunzipSync(
  fs.readFileSync(path.join(repoRoot, 'traces/micro_skewed_ON/trace.tsv.gz')),
).toString('utf-8');
const sumText = fs.readFileSync(
  path.join(repoRoot, 'traces/micro_skewed_ON/summary.json'),
  'utf-8',
);
const manText = fs.readFileSync(
  path.join(repoRoot, 'traces/micro_skewed_ON/manifest.json'),
  'utf-8',
);
const b2 = parseFlashGpuTsv(tsvText, 'micro_skewed', sumText, manText);
assert.equal(b2.insts.length, b1.insts.length);
assert.equal(b2.metrics.depEdgeCount, b1.metrics.depEdgeCount);
assert.equal(b2.memTxns.length, b1.memTxns.length);
assert.equal(b2.warps[0].laneDegrees.length, 32);
assert.equal(b2.warps[0].laneDegrees[31], 18);
console.log(
  `PASS parseFlashGpuTsv: insts=${b2.insts.length}, depEdges=${b2.metrics.depEdgeCount}, memTxns=${b2.memTxns.length}`,
);

// Also test smem_bank_barrier without summary.json (trace-only mode!)
const tsvBar = zlib.gunzipSync(
  fs.readFileSync(path.join(repoRoot, 'traces/tc_smem_bank_barrier_ON/trace.tsv.gz')),
).toString('utf-8');
const bBar = parseFlashGpuTsv(tsvBar, 'smem_bank_barrier');
assert.ok(bBar.insts.length === 1448);
assert.ok(bBar.metrics.stallDepBarrier > 4000);
assert.ok(bBar.metrics.ldstBkConf > 1000);
assert.ok(bBar.metrics.stallDepSmem > 2500);
console.log(
  `PASS parseFlashGpuTsv (trace-only barrier/smem): insts=${bBar.insts.length}, bar=${bBar.metrics.stallDepBarrier}, bk=${bBar.metrics.ldstBkConf}, smem=${bBar.metrics.stallDepSmem}`,
);

// 3. Test parseKanataLog against pipeline.kanata
const kanText = fs.readFileSync(
  path.join(repoRoot, 'traces/micro_skewed_ON/viz/pipeline.kanata'),
  'utf-8',
);
const b3 = parseKanataLog(kanText, 'micro_skewed.kanata');
assert.equal(b3.insts.length, 237);
assert.equal(b3.metrics.depEdgeCount, b1.metrics.depEdgeCount);
const tailLoads = b3.insts.filter((x) => x.activeCnt === 1 && x.op === 'LD' && x.space === 'GLOBAL');
assert.ok(tailLoads.length >= 16);
assert.equal(tailLoads[0].activeMask >>> 0, 0x80000000);
console.log(
  `PASS parseKanataLog: insts=${b3.insts.length}, depEdges=${b3.metrics.depEdgeCount}, tailLoads=${tailLoads.length}`,
);

// 4. Test parseVizBundleJson on converted SM90_H100 / XPlace bundle
const sm90Path = path.join(webDir, 'public/traces/sm90_skewed_grouped.viz.json');
const bSm90 = parseVizBundleJson(fs.readFileSync(sm90Path, 'utf-8'));
assert.equal(bSm90.category, 'sm90_xplace');
assert.equal(bSm90.insts.length, 537);
assert.equal(bSm90.memTxns.length, 1673);
assert.ok(bSm90.metrics.simtEfficiency > 0.98);
assert.equal(bSm90.warps[0].laneDegrees.length, 32);
console.log(
  `PASS parseVizBundleJson (SM90 grouped): insts=${bSm90.insts.length}, memTxns=${bSm90.memTxns.length}, simt=${(bSm90.metrics.simtEfficiency * 100).toFixed(2)}%`,
);

// 5. Test parseKanataLog on arc_hw timeline.kanata logs (SM90 skewed + split_bounds)
const arcKanSkewed = fs.readFileSync(
  path.join(repoRoot, 'traces/arc_hw_samples/sm90_skewed_sm7w1.kanata'),
  'utf-8',
);
const bArc1 = parseKanataLog(arcKanSkewed, 'sm90_skewed_sm7w1.kanata');
assert.equal(bArc1.insts.length, 537);
assert.ok(!bArc1.insts.some((x) => x.ptx.includes('Warp state:') || x.ptx.includes('MEM_REQUEST')));
assert.ok(bArc1.memTxns.length >= 400);
assert.ok(bArc1.metrics.stallDepGmem > 10000);
assert.ok(bArc1.insts.some((x) => x.activeMask !== 0 && x.activeCnt < 32));
assert.equal(bArc1.warps[0].laneDegrees.length, 32);
console.log(
  `PASS parseKanataLog (arc_hw SM90 skewed): insts=${bArc1.insts.length}, memTxns=${bArc1.memTxns.length}, gmemStall=${bArc1.metrics.stallDepGmem}`,
);

const arcKanSplit = fs.readFileSync(
  path.join(repoRoot, 'traces/arc_hw_samples/split_bounds_trace1.kanata'),
  'utf-8',
);
const bArc2 = parseKanataLog(arcKanSplit, 'split_bounds_trace1.kanata');
assert.equal(bArc2.insts.length, 148);
assert.ok(bArc2.memTxns.length >= 90);
assert.ok(bArc2.metrics.stallDepGmem > 2500);
console.log(
  `PASS parseKanataLog (arc_hw split_bounds): insts=${bArc2.insts.length}, memTxns=${bArc2.memTxns.length}, gmemStall=${bArc2.metrics.stallDepGmem}`,
);

