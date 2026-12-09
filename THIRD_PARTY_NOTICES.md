# Third-Party Licenses & Upstream Attributions

Original instrumentation hooks, trace converters, microbenchmarks, documentation, and web visualizer code in this repository are licensed under the [BSD 3-Clause License](LICENSE). This project also builds upon, integrates with, or targets the following open-source projects, benchmarks, and formats:

## 1. FlashGPU-Sim & GPGPU-Sim (BSD-3-Clause)
- **Applies to**: `flashgpu_sim_patch/` (hooks targeting `FlashGPU-Sim` commit `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`), `patches/arc_hw/` (`SM90_H100` event observer patches), and `sim_config/gpgpusim.config` (`SM7_QV100` simulator configuration).
- **Upstream**:
  - https://github.com/FlashGPU-Sim/FlashGPU-Sim
  - https://github.com/accel-sim/accel-sim-framework
- **Notice**: FlashGPU-Sim builds upon GPGPU-Sim (`Copyright (c) 2009-2011 Tor M. Aamodt and The University of British Columbia`, BSD-3-Clause `COPYRIGHT`).

## 2. Konata (BSD-2-Clause)
- **Applies to**: `Kanata 0004` trace format emitted by `tools/trace_to_viz.py` and `patches/arc_hw/convert_trace.py`, parsed by `web/src/parsers/parseKanata.ts`, and validated using `konata-cli` / `OnikiriParser`.
- **Upstream**: https://github.com/shioyadan/Konata (`Copyright (C) 2016-2026 Ryota Shioya`, BSD-2-Clause `LICENSE.md`).

## 3. Google `pprof` (Apache-2.0)
- **Applies to**: `perftools.profiles.Profile` `.pb.gz` encoder (`tools/pprof_writer.py`) and `go tool pprof` profile inspection.
- **Upstream**: https://github.com/google/pprof (Apache License, Version 2.0).

## 4. DREAMPlace (BSD-3-Clause)
- **Applies to**: Algorithmic formulation of `computeHPWL<float>` in `workloads/hpwl_harness.cu`.
- **Upstream**: https://github.com/limbo018/DREAMPlace (BSD-3-Clause).

## 5. XPlace (BSD-3-Clause)
- **Applies to**: Fused wirelength kernel extraction (`experiments/hpwl_split/original_fused.cuh`, `experiments/hpwl_split/source_manifest.json`), 3-stage kernel split benchmarks (`experiments/hpwl_split/`), and A100 runtime hotspot profiling wrappers (`scripts/profiling/`, `results/xplace_profiling/`).
- **Upstream**: https://github.com/cuhk-eda/Xplace (pinned commit `49cf66bc75ba9908f145bb6686f03cde692367cf`, full upstream license retained in [`licenses/XPlace-LICENSE`](licenses/XPlace-LICENSE)).

## 6. ISPD 2015 Placement Contest Benchmarks & OpenROAD
- **Applies to**: Circuit topologies and netlist snapshots derived from the ISPD 2015 Detailed-Routing-Driven Placement Contest (`mgc_fft_1`, `mgc_des_perf_1`, `mgc_matrix_mult_1`; upstream archive SHA256 `af4a352fdadddf359b8cf997c113b3b0608f57b97ca5b23267c01039837575d9`) exported via OpenROAD/OpenDB (`results/sm90_h100_study/`, `results/hpwl_split/`, `results/xplace_profiling/`).
- **Upstream**: http://www.ispd.cc/contests/15/ispd2015_contest.html and https://github.com/The-OpenROAD-Project/OpenROAD (BSD-3-Clause).

## 7. Web UI Runtime Dependencies (`web/`)
- `react` & `react-dom` (`^19.3.1`): MIT License
- `lucide-react` (`^1.89.0`): ISC License
