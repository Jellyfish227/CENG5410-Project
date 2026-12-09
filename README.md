# CENG5410 Project — FlashGPU-Sim Pipeline Tracing & DREAMPlace `computeHPWL` Case Study

This repository contains the instrumentation, benchmarks, trace-to-visualization converters, verified simulation traces, and case-study results investigating how VLSI net-degree distribution and net ordering affect GPU pipeline efficiency in DREAMPlace [`computeHPWL`](workloads/hpwl_harness.cu) on **FlashGPU-Sim (`SM7_QV100`)**.

## Repository Layout

- **`results/`**
  - [`CASE_STUDY_REPORT.md`](results/CASE_STUDY_REPORT.md): Full Option 2 analysis (micro-benchmark ground truth, 512-net balanced vs. skewed vs. degree-grouped comparison, per-warp breakdown, zero-cycle perturbation overhead benchmark, and `go tool pprof` excerpts).
  - [`comparison_table.csv`](results/comparison_table.csv): Tabulated metrics across all 5 core configurations.
  - [`verification_report.json`](results/verification_report.json): Automated 4-gate verification record (`hpwl_harness` CPU verification, exact 0-cycle/0-instruction perturbation, micro-benchmark lane-mask checks, `konata-cli`, and `go tool pprof -top`).
- **`flashgpu_sim_patch/`**
  - [`BASE_COMMIT.txt`](flashgpu_sim_patch/BASE_COMMIT.txt): Upstream `FlashGPU-Sim` commit hash.
  - [`flashgpu_sim_hooks.patch`](flashgpu_sim_patch/flashgpu_sim_hooks.patch): Non-intrusive scoreboard, scheduler, execution-unit, and global-memory pipeline hooks (`gpu-sim.cc`, `scoreboard.{h,cc}`, `shader.{h,cc}`).
  - [`src/gpgpu-sim/pipeline_viz_trace.{h,cc}`](flashgpu_sim_patch/src/gpgpu-sim/): Per-SM summary accumulators and TSV event tracer (`FGSIM_PIPE_TRACE_*`).
- **`workloads/`**
  - [`hpwl_harness.cu`](workloads/hpwl_harness.cu) & [`Makefile`](workloads/Makefile): Standalone CUDA `computeHPWL<float>` harness (`sm_70`, `--cudart shared`) supporting `--order original|degree_grouped` (with isolated `preprocess_us` timing), CPU per-net reference check, and CTA/warp manifest export.
  - [`gen_netlists.py`](workloads/gen_netlists.py) & `netlists/`: Synthetic controlled netlists (`micro_uniform`, `micro_skewed`, `balanced_512`, `skewed_512`).
- **`sim_config/gpgpusim.config`**: `SM7_QV100` simulator config adapted for FlashGPU-Sim's 7-tuple tensor latency parser.
- **`tools/`**
  - [`trace_to_viz.py`](tools/trace_to_viz.py): Converts TSV traces + summaries + manifests into 4-lane `Kanata 0004` (`pipeline.kanata`), Google `pprof` `.pb.gz` profiles, 32-lane `warp_timeline.json`, and `metrics.json`.
  - [`pprof_writer.py`](tools/pprof_writer.py): Pure-Python `perftools.profiles.Profile` encoder.
- **`scripts/`**
  - [`run_experiments.py`](scripts/run_experiments.py): End-to-end simulation, conversion, overhead benchmark, and 4-gate validation runner.
  - [`generate_report.py`](scripts/generate_report.py): Generates `results/CASE_STUDY_REPORT.md` from `verification_report.json`.
- **`traces/<run>/`**: Verified simulation outputs (`manifest.json`, `summary.json`, gzipped raw `trace.tsv.gz`, and `viz/{pipeline.kanata,pprof_warp_slots.pb.gz,pprof_stall_attribution.pb.gz,warp_timeline.json,metrics.json}`) for:
  - `micro_uniform_ON`
  - `micro_skewed_ON`
  - `balanced_512_orig_ON`
  - `skewed_512_orig_ON`
  - `skewed_512_grouped_ON`
  - `skewed_512_overhead_BOUNDED_TRACE`

## Quick Inspection of Captured Visualizations

1. **Google `pprof` Profiles** (requires Go / `go tool pprof`):
   ```bash
   go tool pprof -top traces/skewed_512_orig_ON/viz/pprof_warp_slots.pb.gz
   go tool pprof -sample_index=inactive_divergence_slots -top traces/skewed_512_orig_ON/viz/pprof_warp_slots.pb.gz
   go tool pprof -top traces/skewed_512_orig_ON/viz/pprof_stall_attribution.pb.gz
   # Interactive flame-graph / web UI:
   go tool pprof -http=:8080 traces/skewed_512_orig_ON/viz/pprof_stall_attribution.pb.gz
   ```
2. **Konata (`Kanata 0004` 4-lane pipeline logs)**:
   Open any `traces/<run>/viz/pipeline.kanata` file in [Konata](https://github.com/shioyadan/Konata) (`File -> Open`).
   - **Lane 0**: Core pipeline (`F`, `D`, `SCH`, `IS`, `OC`, `X_ALU`/`X_FP`/`X_SFU`/`X_MEM`, `WB`) with `W` dependency arrows.
   - **Lane 1**: Scheduler stalls (`STL_GMEM`, `STL_ALU`, `STL_PIPE`, `STL_RF`, `STL_NSEL`) & LDST stalls (`MEM_COAL`, `MEM_BK`).
   - **Lane 2**: Global memory events (`L1_LATQ`, `L1_HIT`, `DRAM_MISS`).
   - **Lane 3**: Active-lane utilization (`LANES_32`, `LANES_1_TAIL`, etc.).
