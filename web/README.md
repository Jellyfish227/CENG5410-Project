# FlashGPU-Sim Pipeline Inspector (`web/`)

Interactive React 19 + TypeScript + Vite + HTML5 Canvas frontend for exploring FlashGPU-Sim (`SM7_QV100` & `SM90_H100`) instruction pipelines, scheduler and LDST stalls, RAW dependencies, global/shared memory events, SIMT divergence, and `pprof`-style hotspot profiles.

## Quick Start

```bash
cd web
npm install
npm run dev
```

## Build, Lint & Parser Verification

```bash
cd web
npm run build
npm run lint
node scripts/verify_parsers.mjs
```

## Regenerating Bundled Traces (16 Traces Total)

From the repository root, rebuild the 9 `SM7_QV100` traces and merge the 7 `SM90_H100` / XPlace split traces (`tools/arc_trace_to_web_bundle.py`):

```bash
python3 tools/trace_to_web_bundle.py --build-all-web
python3 tools/arc_trace_to_web_bundle.py --arc-root /tmp/arc_hw/arc_hw --build-sm90-web
```

## Drag-and-Drop Formats & URL Deep-Linking

- **Supported upload formats**:
  - `.viz.json` prebuilt web bundles
  - Raw FlashGPU-Sim `trace.tsv` or `trace.tsv.gz` (optionally dropped alongside `summary.json` and `manifest.json`)
  - 4-lane `Kanata 0004` (`pipeline.kanata`) and `arc_hw` `SM90_H100` (`timeline.kanata`) logs (`.kanata` or `.log`)
- **URL query parameters**:
  - `?trace=<trace_id>` — select any bundled trace on load
  - `?tab=<timeline|warp|memory|pprof|compare>` — open directly on a specific view
  - `?a=<trace_a>&b=<trace_b>` — pre-populate the **Compare** view (`?tab=compare`)

Examples:
- `?trace=micro_skewed&tab=warp`
- `?trace=tc_smem_bank_barrier&tab=timeline`
- `?trace=split_gradient&tab=timeline`
- `?tab=compare&a=skewed_512_orig&b=skewed_512_grouped`
- `?tab=compare&a=sm90_skewed&b=sm90_skewed_grouped`
- `?tab=compare&a=sm90_fft_sample256&b=sm90_fft_sample256_grouped`

## Related Documentation

- [Repository Overview](../README.md)
- [Verified Test Cases & Spotlight Guide](../docs/TEST_CASES.md)
