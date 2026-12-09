# Third-Party Licenses & Upstream Attributions

Original instrumentation hooks, trace converters, microbenchmarks, documentation, and web visualizer code in this repository are licensed under the [BSD 3-Clause License](LICENSE). This project also builds upon, integrates with, or targets the following open-source projects and formats:

## 1. FlashGPU-Sim & GPGPU-Sim (BSD-3-Clause)
- **Applies to**: `flashgpu_sim_patch/` (hooks and extensions targeting `FlashGPU-Sim` commit `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`) and `sim_config/gpgpusim.config` (`SM7_QV100` simulator configuration).
- **Upstream**:
  - https://github.com/FlashGPU-Sim/FlashGPU-Sim
  - https://github.com/accel-sim/accel-sim-framework
- **Notice**: FlashGPU-Sim builds upon GPGPU-Sim (`Copyright (c) 2009-2011 Tor M. Aamodt and The University of British Columbia`, BSD-3-Clause `COPYRIGHT`).

## 2. Konata (BSD-2-Clause)
- **Applies to**: `Kanata 0004` trace format emitted by `tools/trace_to_viz.py`, parsed by `web/src/parsers/parseKanata.ts`, and validated using `konata-cli`.
- **Upstream**: https://github.com/shioyadan/Konata (`Copyright (C) 2016-2026 Ryota Shioya`, BSD-2-Clause `LICENSE.md`).

## 3. Google `pprof` (Apache-2.0)
- **Applies to**: `perftools.profiles.Profile` `.pb.gz` encoder (`tools/pprof_writer.py`) and `go tool pprof` profile inspection.
- **Upstream**: https://github.com/google/pprof (Apache License, Version 2.0).

## 4. DREAMPlace (BSD-3-Clause)
- **Applies to**: Algorithmic formulation of `computeHPWL<float>` in `workloads/hpwl_harness.cu`.
- **Upstream**: https://github.com/limbo018/DREAMPlace (BSD-3-Clause).

## 5. Web UI Runtime Dependencies (`web/`)
- `react` & `react-dom` (`^19.3.1`): MIT License
- `lucide-react` (`^1.89.0`): ISC License
