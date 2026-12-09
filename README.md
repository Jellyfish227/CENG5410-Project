# CENG5410 Project — FlashGPU-Sim Pipeline Instrumentation, EDA Case Study & Interactive Visualizer

This repository implements a unified, three-stage workflow for **FlashGPU-Sim (`SM7_QV100`)**:

1. **Stage 1 — Simulator Instrumentation & Trace Capture (`flashgpu_sim_patch/`)**: Non-intrusive, zero-cycle-perturbation hooks inside FlashGPU-Sim capturing instruction lifecycle stages, scheduler/LDST stalls, RAW dependencies, L1/DRAM memory events, and 32-lane SIMT masks.
2. **Stage 2 — Trace Conversion & DREAMPlace [`computeHPWL`](workloads/hpwl_harness.cu) Case Study (`tools/`, `workloads/`, `results/`)**: End-to-end `Kanata`/`pprof` conversion and quantitative analysis showing how VLSI net-degree skew causes SIMT tail divergence and how `degree_grouped` reordering improves pipeline efficiency.
3. **Stage 3 — Interactive Pipeline Visualizer & GitHub Pages Web App (`web/`)**: A React 19 + TypeScript + Vite + HTML5 Canvas web application making all **9 verified traces** (4 targeted pipeline microbenchmarks + 5 `computeHPWL` workloads) and user-dropped trace files directly explorable in the browser.

---

## Interactive Web UI Quick Start (Stage 3)

- **Live Site (GitHub Pages)**: [https://www.chyu.dev/CENG5410-Project/](https://www.chyu.dev/CENG5410-Project/) (`https://jellyfish227.github.io/CENG5410-Project/` redirects automatically with query parameters preserved). Pushes touching `web/**` or [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) rebuild and deploy `web/dist/` automatically via GitHub Actions.

```bash
cd web
npm install
npm run dev
```

Verify the TypeScript/Vite production build, `oxlint`, and client-side trace parsers:

```bash
cd web
npm run build
npm run lint
node scripts/verify_parsers.mjs
```

### Web UI Capabilities (`web/`)

- **5 Interactive Views**:
  - **Pipeline Timeline** (`tab=timeline`, HTML5 Canvas): 4-lane Konata-style cycle timeline (`Lane 0`: Core stages `F -> D -> SCH -> IS -> OC -> X_* -> WB` with toggleable `W` RAW dependency arrows; `Lane 1`: Scheduler & LDST stalls `STL_*`, `MEM_COAL`, `MEM_BK`; `Lane 2`: `L1_LATQ` -> `L1_HIT` / `DRAM_MISS`; `Lane 3`: Active-lane SIMT masks), keyboard/wheel zoom & pan (`+`/`-`, `f`, `d`, `Esc`), search/warp filter, instruction inspector, and **17 Spotlight presets**.
  - **Warp & SIMT** (`tab=warp`): Warp occupancy, lifetime skew, active/inactive lane slots, and per-lane net-degree visualization with jump-to-timeline actions.
  - **Memory Events** (`tab=memory`): Global memory transaction & cache hit/miss distribution, sector coalescing, and per-PC memory/LDST latency breakdown.
  - **pprof Profiler** (`tab=pprof`): Interactive `pprof`-style hotspot attribution tables (stalls and SIMT slot consumption by PC and warp) linking back to timeline instructions/warps.
  - **Compare** (`tab=compare`): Side-by-side metric, stall, SIMT, and memory deltas across any two bundled or uploaded traces.
- **Local File Drop / Load**: Drag-and-drop or browse local `.viz.json` bundles, raw `trace.tsv` / `trace.tsv.gz` files (optionally paired with `summary.json` and `manifest.json`), or Konata `.kanata` / `.log` files directly in the browser.
- **Light / Dark Themes & URL Deep-Linking**: Supports `?trace=`, `?tab=`, `?a=`, and `?b=` parameters (works both on the live GitHub Pages deployment and locally):
  - [Warp Divergence (`micro_skewed` · Warp & SIMT)](https://www.chyu.dev/CENG5410-Project/?trace=micro_skewed&tab=warp) (`?trace=micro_skewed&tab=warp`)
  - [Barrier & SMEM Bank Conflicts (`tc_smem_bank_barrier` · Pipeline Timeline)](https://www.chyu.dev/CENG5410-Project/?trace=tc_smem_bank_barrier&tab=timeline) (`?trace=tc_smem_bank_barrier&tab=timeline`)
  - [DREAMPlace Optimization (`skewed_512_orig` vs. `skewed_512_grouped`)](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=skewed_512_orig&b=skewed_512_grouped) (`?tab=compare&a=skewed_512_orig&b=skewed_512_grouped`)
  - [Coalesced vs. Strided Gather (`tc_mem_coalesced` vs. `tc_mem_strided_gather`)](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather) (`?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather`)

See [`docs/TEST_CASES.md`](docs/TEST_CASES.md) for the complete catalog, exact verified metrics across all 9 test cases, spotlight windows, and regeneration instructions.

---

## Repository Layout

- **`web/`**: React 19 + TypeScript + Vite + HTML5 Canvas interactive pipeline visualizer:
  - `src/`: Timeline Canvas, Warp & SIMT, Memory Events, `pprof` Profiler, Compare views, light/dark Graphite themes, and browser parsers (`.viz.json`, `.tsv`/`.tsv.gz`, `.kanata`).
  - `public/traces/`: `index.json` catalog and all 9 prebuilt `.viz.json` bundles (`tc_*`, `micro_*`, `balanced_512_orig`, `skewed_512_*`).
  - `scripts/verify_parsers.mjs`: Automated parser verification suite.
- **`docs/`**
  - [`TEST_CASES.md`](docs/TEST_CASES.md): Full guide to all 9 verified traces (`TC1`–`TC4` microbenchmarks + 5 `computeHPWL` EDA runs), comparison tables, spotlight presets, and reproduction commands.
- **`results/`**
  - [`CASE_STUDY_REPORT.md`](results/CASE_STUDY_REPORT.md): Full Stage 2 `computeHPWL` case-study analysis (micro-benchmark ground truth, 512-net balanced vs. skewed vs. degree-grouped comparison, per-warp breakdown, zero-cycle perturbation overhead benchmark, and `go tool pprof` excerpts).
  - [`comparison_table.csv`](results/comparison_table.csv): Tabulated metrics across all 5 core `computeHPWL` configurations.
  - [`verification_report.json`](results/verification_report.json): Automated 4-gate verification record (`hpwl_harness` CPU verification, exact 0-cycle/0-instruction perturbation, micro-benchmark lane-mask checks, `konata-cli`, and `go tool pprof -top`).
  - [`microbench_verification.json`](results/microbench_verification.json): Automated verification record for `TC1`–`TC4` (0 CPU mismatches, exact 0-cycle perturbation, and 0 `konata-cli` warnings).
- **`flashgpu_sim_patch/`** *(Stage 1)*
  - [`BASE_COMMIT.txt`](flashgpu_sim_patch/BASE_COMMIT.txt): Upstream `FlashGPU-Sim` commit hash.
  - [`flashgpu_sim_hooks.patch`](flashgpu_sim_patch/flashgpu_sim_hooks.patch): Non-intrusive scoreboard, scheduler, execution-unit, and global-memory pipeline hooks (`gpu-sim.cc`, `scoreboard.{h,cc}`, `shader.{h,cc}`).
  - [`src/gpgpu-sim/pipeline_viz_trace.{h,cc}`](flashgpu_sim_patch/src/gpgpu-sim/): Per-SM summary accumulators and TSV event tracer (`FGSIM_PIPE_TRACE_*`).
- **`workloads/`**
  - [`pipeline_microbench.cu`](workloads/pipeline_microbench.cu): Targeted microbenchmarks (`dep_chain_ilp`, `mem_coalesced`, `mem_strided_gather`, `smem_bank_barrier`) with CPU ground-truth checks.
  - [`hpwl_harness.cu`](workloads/hpwl_harness.cu) & [`Makefile`](workloads/Makefile): Standalone CUDA `computeHPWL<float>` harness (`sm_70`, `--cudart shared`) supporting `--order original|degree_grouped` (with isolated `preprocess_us` timing), CPU per-net reference check, and CTA/warp manifest export.
  - [`gen_netlists.py`](workloads/gen_netlists.py) & `netlists/`: Synthetic controlled netlists (`micro_uniform`, `micro_skewed`, `balanced_512`, `skewed_512`).
- **`sim_config/gpgpusim.config`**: `SM7_QV100` simulator config adapted for FlashGPU-Sim's 7-tuple tensor latency parser.
- **`tools/`**
  - [`trace_to_web_bundle.py`](tools/trace_to_web_bundle.py): Converts TSV traces + summaries + manifests into compact self-describing `.viz.json` bundles and `web/public/traces/index.json` (`--build-all-web` or single-trace mode).
  - [`trace_to_viz.py`](tools/trace_to_viz.py): Converts TSV traces + summaries + manifests into 4-lane `Kanata 0004` (`pipeline.kanata`), Google `pprof` `.pb.gz` profiles, 32-lane `warp_timeline.json`, and `metrics.json`.
  - [`pprof_writer.py`](tools/pprof_writer.py): Pure-Python `perftools.profiles.Profile` encoder.
- **`scripts/`**
  - [`run_microbench_suite.py`](scripts/run_microbench_suite.py): End-to-end build, simulation (`OFF`/`ON`), 0-perturbation check, `trace_to_viz.py`, and `konata-cli` validation runner for `TC1`–`TC4`.
  - [`run_experiments.py`](scripts/run_experiments.py): End-to-end simulation, conversion, overhead benchmark, and 4-gate validation runner for the `computeHPWL` case study (Stage 2).
  - [`generate_report.py`](scripts/generate_report.py): Generates `results/CASE_STUDY_REPORT.md` from `verification_report.json`.
- **`traces/<run>/`**: Verified simulation outputs (`manifest.json`, `summary.json`, gzipped raw `trace.tsv.gz`, and `viz/{pipeline.kanata,pprof_warp_slots.pb.gz,pprof_stall_attribution.pb.gz,warp_timeline.json,metrics.json}`) for:
  - `tc_dep_chain_ilp_ON`, `tc_mem_coalesced_ON`, `tc_mem_strided_gather_ON`, `tc_smem_bank_barrier_ON`
  - `micro_uniform_ON`, `micro_skewed_ON`, `balanced_512_orig_ON`, `skewed_512_orig_ON`, `skewed_512_grouped_ON`
  - `skewed_512_overhead_BOUNDED_TRACE`

## Quick Inspection of Captured CLI Visualizations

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
   - **Lane 1**: Scheduler stalls (`STL_GMEM`, `STL_ALU`, `STL_SFU`, `STL_SMEM`, `STL_BAR`, `STL_PIPE`, `STL_RF`, `STL_NSEL`) & LDST stalls (`MEM_COAL`, `MEM_BK`).
   - **Lane 2**: Global memory events (`L1_LATQ`, `L1_HIT`, `DRAM_MISS`).
   - **Lane 3**: Active-lane utilization (`LANES_32`, `LANES_1_TAIL`, etc.).

---

## References & Citations

1. **FlashGPU-Sim**: S. Yu, Y. Hong, G. Qiu, J. Liu, F. Gu, C. Geng, Z. Wang, C. Zhang, and B. Yu, *"FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads,"* in *59th IEEE/ACM International Symposium on Microarchitecture (MICRO)*, 2026, pp. 989–1005, doi: `10.1109/MICRO67795.2026.00079` ([arXiv:2609.15311](https://arxiv.org/abs/2609.15311), [GitHub](https://github.com/FlashGPU-Sim/FlashGPU-Sim)).
2. **GPGPU-Sim & Accel-Sim**: A. Bakhoda, G. L. Yuan, W. W. L. Fung, H. Wong, and T. M. Aamodt, *"Analyzing CUDA Workloads Using a Detailed GPU Simulator,"* in *IEEE ISPASS*, 2009, pp. 163–174; M. Khairy, Z. Shen, T. M. Aamodt, and T. G. Rogers, *"Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling,"* in *ACM/IEEE ISCA*, 2020, pp. 473–486 ([GitHub](https://github.com/accel-sim/accel-sim-framework)).
3. **DREAMPlace (`computeHPWL`)**: Y. Lin, S. Dhar, W. Li, H. Ren, B. Khailany, and D. Z. Pan, *"DREAMPlace: Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement,"* in *Proceedings of the 56th Annual Design Automation Conference (DAC)*, 2019, doi: `10.1145/3316781.3317803` ([GitHub](https://github.com/limbo018/DREAMPlace)).
4. **Konata (`Kanata 0004`)**: R. Shioya, *Konata: A Pipeline Visualizer for gem5 and Processor Simulators*, 2016–2026 ([GitHub](https://github.com/shioyadan/Konata), [gem5-konata](https://github.com/shioyadan/Konata/wiki/gem5-konata.pdf)).
5. **Google `pprof`**: Google, *pprof: A Tool for Visualization and Analysis of Profiling Data* ([GitHub](https://github.com/google/pprof)).

## License

- Original project code, benchmarks, trace converters, documentation, and web visualizer are released under the [**BSD 3-Clause License**](LICENSE).
- Upstream simulator patches, trace formats, and third-party dependencies retain their respective licenses as documented in [**THIRD_PARTY_NOTICES.md**](THIRD_PARTY_NOTICES.md).

## AI Declaration

> I acknowledge the use of Antigravity (Google DeepMind) to help gather information during research, plan the project, and assist in code development.
