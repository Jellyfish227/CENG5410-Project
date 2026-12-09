# CENG5410 Project — FlashGPU-Sim Pipeline Instrumentation, EDA Case Study & Interactive Visualizer

This repository implements a unified, three-stage workflow for **FlashGPU-Sim (`SM7_QV100` & `SM90_H100`)**:

1. **Stage 1 — Simulator Instrumentation & Trace Capture (`flashgpu_sim_patch/`, `patches/arc_hw/`)**: Non-intrusive, zero-cycle-perturbation hooks inside FlashGPU-Sim capturing instruction lifecycle stages, scheduler/LDST stalls, RAW dependencies, L1/DRAM memory events, and 32-lane SIMT masks across both Volta (`SM7_QV100`) and Hopper (`SM90_H100`) configurations.
2. **Stage 2 — Trace Conversion, Real Hardware Profiling & EDA Case Studies (`tools/`, `workloads/`, `experiments/hpwl_split/`, `results/`)**: End-to-end `Kanata`/`pprof` conversion paired with both controlled DREAMPlace [`computeHPWL`](workloads/hpwl_harness.cu) experiments (`SM7_QV100`) and Qinkai DUAN's **XPlace / ISPD2015** study (`SM90_H100` simulation, full A100 `torch.profiler`/CUPTI global-placement profiling, and 3-stage fused wirelength kernel decomposition). Together they demonstrate that **degree-grouped net reordering cuts divergence and issued instructions (`-63.0%` on single-CTA `SM7_QV100`), yet can lengthen multi-CTA `SM90_H100` execution (`+2.07%` to `+32.52%`) when hub nets concentrate memory-dependency stalls on critical warps**.
3. **Stage 3 — Interactive Pipeline Visualizer & GitHub Pages Web App (`web/`)**: A React 19 + TypeScript + Vite + HTML5 Canvas web application making all **16 verified traces** (4 targeted pipeline microbenchmarks + 5 DREAMPlace `computeHPWL` `SM7_QV100` runs + 7 XPlace/ISPD2015 `SM90_H100` & 3-stage split runs) and user-dropped trace files directly explorable in the browser.

---

## Interactive Web UI Quick Start (Stage 3)

- **Live Site (GitHub Pages)**: [https://www.chyu.dev/CENG5410-Project/](https://www.chyu.dev/CENG5410-Project/) (`https://jellyfish227.github.io/CENG5410-Project/` redirects automatically with query parameters preserved). Pushes touching `web/**` or [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) rebuild and deploy `web/dist/` automatically via GitHub Actions.

```bash
cd web
npm install
npm run dev
```

Verify the TypeScript/Vite production build, `oxlint`, and all 7 automated parser checks:

```bash
cd web
npm run build
npm run lint
node scripts/verify_parsers.mjs
```

### Web UI Capabilities (`web/`)

- **5 Interactive Views**:
  - **Pipeline Timeline** (`tab=timeline`, HTML5 Canvas): 4-lane Konata-style cycle timeline (`Lane 0`: Core stages `F -> D -> SCH -> IS -> OC -> X_* -> WB` with toggleable `W` RAW dependency arrows; `Lane 1`: Scheduler & LDST stalls `STL_*`, `MEM_COAL`, `MEM_BK`; `Lane 2`: `L1_LATQ` -> `L1_HIT` / `DRAM_MISS`; `Lane 3`: Active-lane SIMT masks), keyboard/wheel zoom & pan (`+`/`-`, `f`, `d`, `Esc`), search/warp filter, instruction inspector, and **31 curated Spotlight presets** across 16 traces.
  - **Warp & SIMT** (`tab=warp`): Warp occupancy, lifetime skew, active/inactive lane slots, and 32-lane net-degree visualization with jump-to-timeline actions.
  - **Memory Events** (`tab=memory`): Global memory transaction & cache hit/miss distribution, sector coalescing, and per-PC memory/LDST latency breakdown.
  - **pprof Profiler** (`tab=pprof`): Interactive `pprof`-style hotspot attribution tables (stalls and SIMT slot consumption by PC and warp) linking back to timeline instructions/warps.
  - **Compare** (`tab=compare`): Side-by-side metric, stall, SIMT, and memory deltas across any two bundled or uploaded traces (including built-in presets for `SM7_QV100`, `SM90_H100` memory contention, and `hpwl_split` stages).
- **Local File Drop / Load**: Drag-and-drop or browse local `.viz.json` bundles, raw `trace.tsv` / `trace.tsv.gz` files (optionally paired with `summary.json` and `manifest.json`), or Konata `.kanata` / `.log` files (both 4-lane `pipeline.kanata` and `arc_hw` `SM90_H100` `timeline.kanata` formats) directly in the browser.
- **Light / Dark Themes & URL Deep-Linking**: Supports `?trace=`, `?tab=`, `?a=`, and `?b=` parameters (works both on the live GitHub Pages deployment and locally):
  - [Warp Divergence (`micro_skewed` · Warp & SIMT)](https://www.chyu.dev/CENG5410-Project/?trace=micro_skewed&tab=warp) (`?trace=micro_skewed&tab=warp`)
  - [Barrier & SMEM Bank Conflicts (`tc_smem_bank_barrier` · Pipeline Timeline)](https://www.chyu.dev/CENG5410-Project/?trace=tc_smem_bank_barrier&tab=timeline) (`?trace=tc_smem_bank_barrier&tab=timeline`)
  - [DREAMPlace Optimization on SM7 (`skewed_512_orig` vs. `skewed_512_grouped`)](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=skewed_512_orig&b=skewed_512_grouped) (`?tab=compare&a=skewed_512_orig&b=skewed_512_grouped`)
  - [Coalesced vs. Strided Gather (`tc_mem_coalesced` vs. `tc_mem_strided_gather`)](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather) (`?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather`)
  - [SM90 Skewed Contention Trade-off (`sm90_skewed` vs. `sm90_skewed_grouped`)](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=sm90_skewed&b=sm90_skewed_grouped) (`?tab=compare&a=sm90_skewed&b=sm90_skewed_grouped`)
  - [SM90 ISPD2015 FFT Grouping (`sm90_fft_sample256` vs. `sm90_fft_sample256_grouped`)](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=sm90_fft_sample256&b=sm90_fft_sample256_grouped) (`?tab=compare&a=sm90_fft_sample256&b=sm90_fft_sample256_grouped`)
  - [XPlace 3-Stage Split Gradient Stage (`split_gradient` · Pipeline Timeline)](https://www.chyu.dev/CENG5410-Project/?trace=split_gradient&tab=timeline) (`?trace=split_gradient&tab=timeline`)

See [`docs/TEST_CASES.md`](docs/TEST_CASES.md) for the complete catalog, exact verified metrics across all 16 test cases, spotlight windows, and regeneration instructions.

---

## Repository Layout

- **`web/`**: React 19 + TypeScript + Vite + HTML5 Canvas interactive pipeline visualizer:
  - `src/`: Timeline Canvas, Warp & SIMT, Memory Events, `pprof` Profiler, Compare views, light/dark Graphite themes, and browser parsers (`.viz.json`, `.tsv`/`.tsv.gz`, `pipeline.kanata`, and `arc_hw` `timeline.kanata`).
  - `public/traces/`: `index.json` catalog and all 16 prebuilt `.viz.json` bundles (`tc_*`, `micro_*`, `balanced_512_orig`, `skewed_512_*`, `sm90_*`, `split_*`).
  - `scripts/verify_parsers.mjs`: Automated 7-check parser verification suite.
- **`docs/`**
  - [`TEST_CASES.md`](docs/TEST_CASES.md): Full guide to all 16 verified traces (`TC1`–`TC4` microbenchmarks + 5 `SM7_QV100` DREAMPlace runs + 7 `SM90_H100` ISPD2015 & XPlace split runs), comparison tables, 31 spotlight presets, and reproduction commands.
- **`results/`**
  - [`CASE_STUDY_REPORT.md`](results/CASE_STUDY_REPORT.md): Unified `SM7_QV100` & `SM90_H100` case-study report (micro-benchmark ground truth, `SM7_QV100` 512-net degree-grouping gains, `SM90_H100` ISPD2015 memory-contention trade-off, real A100 XPlace profiling, 3-stage kernel split, and `go tool pprof` excerpts).
  - [`comparison_table.csv`](results/comparison_table.csv): Tabulated metrics across all 5 core `SM7_QV100` `computeHPWL` configurations.
  - [`verification_report.json`](results/verification_report.json) & [`microbench_verification.json`](results/microbench_verification.json): Automated verification records (0 CPU mismatches, exact 0-cycle perturbation, and 0 `konata-cli` warnings).
  - [`sm90_h100_study/`](results/sm90_h100_study/RESULTS.md): Qinkai DUAN's `SM90_H100` ISPD2015 HPWL comparison (`RESULTS.md`, `comparison.csv`, dependency/data/Konata validation logs, and figures).
  - [`xplace_profiling/`](results/xplace_profiling/REPORT.md): Real A100 XPlace CUPTI/`torch.profiler` global-placement hotspot breakdown (`REPORT.md`, `COVERAGE.md`, kernel CSVs, and figures).
  - [`hpwl_split/`](results/hpwl_split/metrics.json): 3-stage wirelength split (`split_bounds`, `split_wa`, `split_gradient`) A100 timings, `SM90_H100` metrics, and numerical audit.
- **`flashgpu_sim_patch/` & `patches/arc_hw/`** *(Stage 1)*
  - [`BASE_COMMIT.txt`](flashgpu_sim_patch/BASE_COMMIT.txt): Upstream `FlashGPU-Sim` commit hash (`b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`).
  - [`flashgpu_sim_hooks.patch`](flashgpu_sim_patch/flashgpu_sim_hooks.patch) & [`src/gpgpu-sim/pipeline_viz_trace.{h,cc}`](flashgpu_sim_patch/src/gpgpu-sim/): Non-intrusive `SM7_QV100` pipeline hooks, per-SM accumulators, and TSV tracer (`FGSIM_PIPE_TRACE_*`).
  - [`patches/arc_hw/`](patches/arc_hw/flashgpu.patch): `SM90_H100` event observer (`arc_trace.h`, `flashgpu.patch`), Konata converters (`convert_trace.py`, `convert_split_trace.py`), and PTX address-dependency replay (`address_dependencies.py`).
- **`workloads/` & `experiments/hpwl_split/`**
  - [`pipeline_microbench.cu`](workloads/pipeline_microbench.cu): Targeted microbenchmarks (`dep_chain_ilp`, `mem_coalesced`, `mem_strided_gather`, `smem_bank_barrier`) with CPU ground-truth checks.
  - [`hpwl_harness.cu`](workloads/hpwl_harness.cu) & [`Makefile`](workloads/Makefile): Standalone CUDA `computeHPWL<float>` harness (`sm_70`, `--cudart shared`) supporting `--order original|degree_grouped` (with isolated `preprocess_us` timing), CPU per-net reference check, and CTA/warp manifest export.
  - [`gen_netlists.py`](workloads/gen_netlists.py) & `netlists/`: Synthetic controlled netlists (`micro_uniform`, `micro_skewed`, `balanced_512`, `skewed_512`).
  - [`experiments/hpwl_split/`](experiments/hpwl_split/README.md): XPlace `wa_wirelength_masked_scale_hpwl_kernel` extracted source (`original_fused.cuh`, `source_manifest.json`), 3-stage split CUDA simulation/benchmark harnesses (`split_sim.cu`, `split_bench.cu`), and FP64 verification scripts.
- **`sim_config/gpgpusim.config`**: `SM7_QV100` simulator config adapted for FlashGPU-Sim's 7-tuple tensor latency parser.
- **`tools/`**
  - [`trace_to_web_bundle.py`](tools/trace_to_web_bundle.py): Converts `SM7_QV100` TSV traces + summaries + manifests into `.viz.json` bundles (`--build-all-web` or single-trace mode).
  - [`arc_trace_to_web_bundle.py`](tools/arc_trace_to_web_bundle.py): Converts `SM90_H100` (`arc_hw`) traces (`events.tsv` + `trace_summary.json` + `stall_intervals.json` + `dependencies.json`) into `.viz.json` bundles and merges them into `web/public/traces/index.json` (`--build-sm90-web`).
  - [`trace_to_viz.py`](tools/trace_to_viz.py) & [`pprof_writer.py`](tools/pprof_writer.py): Converts `SM7_QV100` TSV traces into 4-lane `Kanata 0004` (`pipeline.kanata`), Google `pprof` `.pb.gz` profiles, `warp_timeline.json`, and `metrics.json`.
- **`scripts/`**
  - [`run_microbench_suite.py`](scripts/run_microbench_suite.py): End-to-end build, simulation (`OFF`/`ON`), 0-perturbation check, `trace_to_viz.py`, and `konata-cli` validation runner for `TC1`–`TC4`.
  - [`run_experiments.py`](scripts/run_experiments.py) & [`generate_report.py`](scripts/generate_report.py): End-to-end simulation, conversion, overhead benchmark, and 4-gate validation runner for `computeHPWL`.
  - [`scripts/profiling/`](scripts/profiling/profile_xplace.py): Real A100 XPlace CUPTI profiling & coverage audit scripts (`profile_xplace.py`, `summarize_profile.py`, `audit_coverage.py`, `make_report.py`).
- **`traces/`**: Verified `SM7_QV100` runs (`tc_*_ON`, `micro_*_ON`, `balanced_512_orig_ON`, `skewed_512_*`, `skewed_512_overhead_BOUNDED_TRACE`) and representative `arc_hw` `SM90_H100` `timeline.kanata` samples under [`traces/arc_hw_samples/`](traces/arc_hw_samples/).
- **`licenses/`**: Third-party upstream license texts including [`XPlace-LICENSE`](licenses/XPlace-LICENSE).

## Quick Inspection of Captured CLI Visualizations

1. **Google `pprof` Profiles** (requires Go / `go tool pprof`):
   ```bash
   go tool pprof -top traces/skewed_512_orig_ON/viz/pprof_warp_slots.pb.gz
   go tool pprof -sample_index=inactive_divergence_slots -top traces/skewed_512_orig_ON/viz/pprof_warp_slots.pb.gz
   go tool pprof -top traces/skewed_512_orig_ON/viz/pprof_stall_attribution.pb.gz
   # Interactive flame-graph / web UI:
   go tool pprof -http=:8080 traces/skewed_512_orig_ON/viz/pprof_stall_attribution.pb.gz
   ```
2. **Konata (`Kanata 0004` pipeline logs)**:
   Open any `traces/<run>/viz/pipeline.kanata` or `traces/arc_hw_samples/*.kanata` file in [Konata](https://github.com/shioyadan/Konata) (`File -> Open`).
   - **Lane 0**: Core pipeline (`F`, `D`, `SCH`, `IS`, `OC`, `X_ALU`/`X_FP`/`X_SFU`/`X_MEM`, `WB`) with `W` dependency arrows.
   - **Lane 1**: Scheduler stalls (`STL_GMEM`, `STL_ALU`, `STL_SFU`, `STL_SMEM`, `STL_BAR`, `STL_PIPE`, `STL_RF`, `STL_NSEL`) & LDST stalls (`MEM_COAL`, `MEM_BK`).
   - **Lane 2**: Global memory events (`L1_LATQ`, `L1_HIT`, `DRAM_MISS`).
   - **Lane 3**: Active-lane utilization (`LANES_32`, `LANES_1_TAIL`, etc.).

---

## References & Citations

1. **FlashGPU-Sim**: S. Yu, Y. Hong, G. Qiu, J. Liu, F. Gu, C. Geng, Z. Wang, C. Zhang, and B. Yu, *"FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads,"* in *59th IEEE/ACM International Symposium on Microarchitecture (MICRO)*, 2026, pp. 989–1005, doi: `10.1109/MICRO67795.2026.00079` ([arXiv:2609.15311](https://arxiv.org/abs/2609.15311), [GitHub](https://github.com/FlashGPU-Sim/FlashGPU-Sim)).
2. **GPGPU-Sim & Accel-Sim**: A. Bakhoda, G. L. Yuan, W. W. L. Fung, H. Wong, and T. M. Aamodt, *"Analyzing CUDA Workloads Using a Detailed GPU Simulator,"* in *IEEE ISPASS*, 2009, pp. 163–174; M. Khairy, Z. Shen, T. M. Aamodt, and T. G. Rogers, *"Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling,"* in *ACM/IEEE ISCA*, 2020, pp. 473–486 ([GitHub](https://github.com/accel-sim/accel-sim-framework)).
3. **DREAMPlace (`computeHPWL`)**: Y. Lin, S. Dhar, W. Li, H. Ren, B. Khailany, and D. Z. Pan, *"DREAMPlace: Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement,"* in *Proceedings of the 56th Annual Design Automation Conference (DAC)*, 2019, doi: `10.1145/3316781.3317803` ([GitHub](https://github.com/limbo018/DREAMPlace)).
4. **XPlace**: L. Liu, B. Fu, M. D. F. Wong, and E. F. Y. Young, *"Xplace: An Extremely Fast and Extensible Global Placement Framework,"* in *Proceedings of the 59th ACM/IEEE Design Automation Conference (DAC)*, 2022, pp. 1309–1314; L. Liu, B. Fu, S. Lin, J. Liu, E. F. Y. Young, and M. D. F. Wong, *"Xplace: An Extremely Fast and Extensible Placement Framework,"* in *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, 2023, doi: `10.1109/TCAD.2023.3346291` ([GitHub](https://github.com/cuhk-eda/Xplace)).
5. **ISPD 2015 Contest Benchmarks**: I. S. Bustany, D. Chinnery, J. R. Shinnerl, and V. Yutsis, *"ISPD 2015 Benchmarks with Fence Regions and Routing Blockages for Detailed-Routing-Driven Placement,"* in *Proceedings of the International Symposium on Physical Design (ISPD)*, 2015 ([ISPD 2015 Contest](http://www.ispd.cc/contests/15/ispd2015_contest.html)).
6. **Konata (`Kanata 0004`)**: R. Shioya, *Konata: A Pipeline Visualizer for gem5 and Processor Simulators*, 2016–2026 ([GitHub](https://github.com/shioyadan/Konata), [gem5-konata](https://github.com/shioyadan/Konata/wiki/gem5-konata.pdf)).
7. **Google `pprof`**: Google, *pprof: A Tool for Visualization and Analysis of Profiling Data* ([GitHub](https://github.com/google/pprof)).

## License

- Original project code, benchmarks, trace converters, documentation, and web visualizer are released under the [**BSD 3-Clause License**](LICENSE).
- Upstream simulator patches, benchmark suites, and third-party dependencies retain their respective licenses as documented in [**THIRD_PARTY_NOTICES.md**](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/XPlace-LICENSE).

## AI Declaration

> I acknowledge the use of Antigravity (Google DeepMind) to help gather information during research, plan the project, and assist in code development.
