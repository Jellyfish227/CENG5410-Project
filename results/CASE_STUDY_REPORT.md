# FlashGPU-Sim Pipeline Visualization & DREAMPlace `computeHPWL` Case Study Report

## 1. Executive Summary
- **Workload & Platform**: Standalone CUDA harness executing DREAMPlace's net-by-net `computeHPWL<float>` kernel compiled for `sm_70` (`compute_70`) with `-lineinfo --cudart shared`, simulated cycle-accurately on **FlashGPU-Sim (`SM7_QV100`)**.
- **Controlled Balanced vs. Skewed Comparison (512 nets, 2,048 pins, 1,024 nodes)**: `balanced_512_orig` (degree 3–5, mean 4.00) completes Kernel 1 (`computeHPWL` on `x`) in **2,978** cycles (total sim: **15,960** cycles) at **70.34%** SIMT active-lane efficiency. Holding total nets (512), pins (2,048), nodes (1,024), and node coordinates constant while introducing heavy-tailed VLSI degree skew (`skewed_512_orig`, degree 2–68, mean 4.00) expands Kernel 1 makespan **3.56x** to **10,598** cycles (**total sim: 31,200** cycles), drops SIMT efficiency to **29.11%** (**122,128** inactive divergent lane-slots), raises issued warp instructions **2.51x** to **5,384**, and raises warp lifetime skew ratio to **5.07x**.
- **Degree-Based Grouping Impact**: Reordering nets by descending degree (`skewed_512_grouped`, identical connectivity, coordinates, and per-net HPWL within `max_abs_err <= 0.00e+00`) recovers SIMT efficiency from **29.11%** to **78.73%** (cutting inactive lane-slots by **88.9%**: 122,128 -> 13,552), cuts Kernel-1 issued warp instructions by **63.0%** (5,384 -> 1,991), cuts total scheduler stall cycles by **51.7%** (72,656 -> 35,104; GMEM scoreboard stalls **52,943 -> 27,052**), and cuts median warp lifetime by **43.9%** (3177 -> 1782.5 cycles), with 13 of 16 warps achieving **100.0%** SIMT efficiency, for an isolated host preprocessing cost of **30.34 us**. Because all 512 nets execute inside a single 16-warp CTA with net-per-thread mapping, Kernel-1 critical-path makespan shifts only slightly (10,598 -> 10,556 cycles, -0.4%) since Warp 0 still executes the degree-68 serial loop (10,371 cycles).
- **Non-Intrusive Verification**: Every simulated run maintained **exact 0-cycle and 0-instruction perturbation** across `OFF`, `SUMMARY_ONLY`, `BOUNDED_TRACE`, and `FULL_TRACE` modes; all generated `.kanata` timelines passed upstream `Konata` CLI validation (`warningCount == 0`) and `.pb.gz` profiles passed `go tool pprof -top`.

## 2. Experimental Setup & Instrumentation Architecture
- **Simulator**: `FlashGPU-Sim` (`SM7_QV100`, 80 clusters, `gpgpu_sub_core_model=1`, `gpgpu_num_sched_per_core=4`, `gpgpu_l1_latency=20`, `gpgpu_gmem_skip_L1D=0`). Note: `-ptx_opcode_latency_tensor` and `-ptx_opcode_initiation_tensor` were expanded from `64` to `64,64,64,64,64,64,64` to satisfy FlashGPU-Sim's 7-tuple parser (`computeHPWL` uses zero tensor instructions).
- **In-Core Hooks (`pipeline_viz_trace`)**: Records kernel boundaries, logical CTA/warp IDs, `IFETCH`/`IFETCH_DONE`, `DECODE`, `IBUF_FLUSH`, per-cycle scheduler `STALL` (including Scoreboard RAW collisions `r<reg>:uid<id>:seq<seq>:<producer_type>` and active/live lane masks), `ISSUE`, `OC_READY`, `EXEC_START` (`X_ALU`, `X_FP`, `X_DP`, `X_SFU`, `X_MEM`), `LDST_STALL`, `GMEM_REQ`, `GMEM_L1_PROBE`, `GMEM_RESP`, and `COMPLETE`.
- **Visualization Pipeline (`trace_to_viz.py` + `pprof_writer.py`)**: Emits 4-lane `Kanata 0004` logs (Lane 0: core pipeline + `/X/` stages for `W` dependency arrows; Lane 1: scheduler & LDST stalls; Lane 2: L1 latency queue / miss / DRAM window; Lane 3: active/inactive SIMT lane utilization), two Google `pprof` `.pb.gz` profiles (`pprof_warp_slots.pb.gz`, `pprof_stall_attribution.pb.gz`), and `warp_timeline.json`.

## 3. Controlled Micro-Benchmark Ground-Truth Validation
To verify that `pipeline_viz_trace` accurately distinguishes inactive SIMT lanes caused by unequal net degree from instruction dependency/resource stalls, we evaluated two 1-warp (32-net, `--block-size 32`, `--axes x`) micro-benchmarks:

| Metric | `micro_uniform` (32 x deg 2) | `micro_skewed` (31 x deg 2 + lane 31 deg 18) |
|---|---:|---:|
| Total Pins | 64 | 80 |
| Kernel Cycles | 1,330 | 3,388 |
| Issued Warp Instructions | 80 | 229 |
| Active Lane-Slots / Inactive Divergent Slots | 2,560 / 0 | 2,709 / 4,619 |
| SIMT Active-Lane Efficiency | 100.00% | 36.97% |
| GMEM Global Load Issues (32/32 `0xffffffff` vs. 1/32 `0x80000000` tail) | 7 vs. 0 | 7 vs. 32 |
| Scheduler Stalls (Total / DEP_GMEM / DEP_ALU / RES+NSEL) | 1,060 (837 / 219 / 0) | 2,969 (2,249 / 714 / 0) |
| Konata Dependency Edges (`W`) | 90 | 356 |

In `micro_uniform`, every global load in the pin loop executes with all 32 lanes active (`0xffffffff`), leaving **0** inactive lane-slots (any pipeline bubbles come purely from GMEM/ALU scoreboard dependencies and issue stalls). In `micro_skewed`, lanes 0–30 finish at degree 2, and iterations 3–18 (unrolled 4x by `nvcc`) execute **1/32 lanes active (`0x80000000`, lane 31 only)** across **32** single-lane global load issues, cleanly separating control-flow/degree tail loss from scoreboard dependency stalls.

## 4. Main Case Study: Balanced vs. Skewed & Original vs. Degree-Grouped (512 Nets, 2,048 Pins)

| Metric | `balanced_512_orig` | `skewed_512_orig` | `skewed_512_grouped` | Delta (`grouped` vs `orig`) |
|---|---:|---:|---:|---:|
| Net Degree Range / Mean | 3–5 (4.00) | 2–68 (4.00) | 2–68 (4.00) | Preserved |
| Host Preprocess Cost (`preprocess_us`) | 0.00 us | 0.00 us | 30.34 us | +30.34 us |
| Full-Launch Total Cycles (`x` + `y`) | 15,960 | 31,200 | 31,116 | -84 |
| Kernel 1 (`x`) Cycles | 2,978 | 10,598 | 10,556 | -42 |
| Total Simulated Instructions (`x` + `y`) | 90,880 | 95,136 | 95,136 | +0 |
| Kernel 1 Issued Warp Insts | 2,144 | 5,384 | 1,991 | -3,393 (-63.0%) |
| Active Lane-Slots | 48,256 | 50,160 | 50,160 | +0 |
| Inactive Divergent Lane-Slots | 20,352 | 122,128 | 13,552 | -108,576 (-88.9%) |
| SIMT Active-Lane Efficiency | 70.34% | 29.11% | 78.73% | +49.62 pp |
| Warp Lifetime Min / Median / Max (cycles) | 2,297 / 2714.0 / 2,793 | 2,052 / 3177.0 / 10,413 | 1,705 / 1782.5 / 10,371 | Median -43.9% |
| Warp Lifetime Skew (Max / Min) | 1.22x | 5.07x | 6.08x | Hub tail isolated to W00 |
| Scheduler Stall Cycles Total | 40,265 | 72,656 | 35,104 | -37,552 (-51.7%) |
| `DEP_SCOREBOARD` GMEM Stalls | 31,570 | 52,943 | 27,052 | -25,891 |
| `DEP_SCOREBOARD` ALU Stalls | 6,749 | 17,484 | 6,121 | -11,363 |
| Resource (`RES_PIPE`+`RES_RF`) + `NOT_SELECTED` + `IBUF_EMPTY` Stalls | 1,946 | 2,229 | 1,931 | -298 |
| LDST Unit Stalls (`COAL` / `BK_CONF` / `MSHR` / `ICNT`) | 1,069 (314/755/0/0) | 899 (144/755/0/0) | 1,076 (211/865/0/0) | +177 |
| GMEM Load Insts / Memory Sectors | 368 / 3,549 | 1,088 / 3,696 | 364 / 3,358 | -66.5% loads / -9.1% sectors |
| Sectors per GMEM Load / L1 Hit Rate | 9.64 / 79.99% | 3.40 / 77.92% | 9.23 / 75.11% | Coalesced 32-lane batches |

### Per-Warp Degree Distribution & Execution Breakdown (`skewed_512_orig` vs `skewed_512_grouped`)

| Warp | Orig Deg Range | Orig Life / Insts / Eff / GMEM Stalls | Grouped Deg Range | Grouped Life / Insts / Eff / GMEM Stalls |
|---|---:|---:|---:|---:|
| `W00` | 2–8 | 2,662 / 170 / 51.91% / 1,790 | 8–68 | 10,371 / 664 / 39.68% / 7,382 |
| `W01` | 2–68 | 10,413 / 710 / 17.94% / 7,254 | 4–6 | 2,104 / 121 / 86.36% / 1,504 |
| `W02` | 2–6 | 2,052 / 134 / 65.69% / 1,391 | 4–4 | 1,783 / 88 / 100.00% / 1,300 |
| `W03` | 2–48 | 7,814 / 530 / 23.88% / 5,397 | 3–3 | 1,705 / 93 / 100.00% / 1,148 |
| `W04` | 2–48 | 7,712 / 530 / 21.07% / 5,333 | 3–3 | 1,791 / 93 / 100.00% / 1,308 |
| `W05` | 2–24 | 4,533 / 314 / 29.19% / 3,050 | 3–3 | 1,854 / 93 / 100.00% / 1,362 |
| `W06` | 2–68 | 9,049 / 710 / 14.82% / 5,842 | 3–3 | 1,819 / 93 / 100.00% / 1,349 |
| `W07` | 2–24 | 4,540 / 314 / 30.12% / 3,048 | 3–3 | 1,845 / 93 / 100.00% / 1,358 |
| `W08` | 2–8 | 2,692 / 170 / 54.83% / 1,846 | 2–3 | 1,863 / 93 / 93.01% / 1,378 |
| `W09` | 2–8 | 2,769 / 170 / 52.56% / 1,925 | 2–2 | 1,724 / 80 / 100.00% / 1,258 |
| `W10` | 2–16 | 3,510 / 242 / 37.37% / 2,347 | 2–2 | 1,708 / 80 / 100.00% / 1,224 |
| `W11` | 2–8 | 2,722 / 170 / 52.08% / 1,855 | 2–2 | 1,760 / 80 / 100.00% / 1,297 |
| `W12` | 2–8 | 2,844 / 170 / 51.76% / 1,994 | 2–2 | 1,759 / 80 / 100.00% / 1,269 |
| `W13` | 2–8 | 2,725 / 170 / 51.16% / 1,860 | 2–2 | 1,782 / 80 / 100.00% / 1,312 |
| `W14` | 2–68 | 9,521 / 710 / 15.47% / 6,300 | 2–2 | 1,781 / 80 / 100.00% / 1,290 |
| `W15` | 2–8 | 2,566 / 170 / 51.69% / 1,711 | 2–2 | 1,761 / 80 / 100.00% / 1,313 |

### Key Findings & Answers to Proposal Questions
1. **How Degree Skew Degrades Pipeline Efficiency (`skewed_512_orig` vs `balanced_512_orig`)**: Even with identical net (512) and pin (2,048) counts, scattering 16 high-fanout nets (degrees 16–68) across 8 different warps forces half the warps in CTA 0 to execute 242–710 warp instructions while 28–31 sibling lanes sit masked off (`14.8%–37.4%` efficiency). Compared to `balanced_512_orig`, issued warp instructions jump **2.51x** (**2,144** -> **5,384**), SIMT efficiency drops from **70.34%** to **29.11%**, `DEP_SCOREBOARD` GMEM dependency stalls climb from **31,570** to **52,943** cycles, and Kernel-1 duration increases **3.56x** (**2,978 -> 10,598 cycles**). Meanwhile, `gmem_load_insts` rises **2.96x** (368 -> 1,088) for virtually the same total sector traffic (3,549 -> 3,696 sectors), showing many narrow 1–4 lane tail loads instead of dense 32-lane vector loads.
2. **What Degree-Based Grouping Solves—and What Bottleneck Remains (`skewed_512_grouped` vs `skewed_512_orig`)**: Sorting nets by descending degree isolates all hub nets (degrees 8–68) into **W00** while giving **W02–W07** and **W09–W15** (13 of 16 warps) uniform degrees (2, 3, or 4) at **100.0% SIMT efficiency** (retiring in 1,705–1,863 cycles instead of up to 10,413 cycles). Kernel-wide SIMT efficiency rises from **29.11% to 78.73%**, warp instruction count falls **63.0%** (5,384 -> 1,991), and aggregate scheduler stalls fall **51.7%** (72,656 -> 35,104 cycles). However, Kernel-1 critical-path makespan (`10,598 -> 10,556` cycles) barely changes in a single-CTA launch because W00 still executes the degree-68 chain serially under net-per-thread mapping. Thus, degree grouping eliminates wasted warp work and frees SM warp slots for concurrent CTAs, while cutting single-net tail latency additionally requires cooperative multi-thread/warp reduction on high-degree hub nets (e.g., `W00`).
3. **Host Preprocessing Cost vs. GPU Gain**: Stably sorting 512 nets and rebuilding CSR offsets/indices took **30.34 us** on the host CPU—negligible compared to repeated placement iterations where netlist topology is static and only node coordinates (`x`/`y`) update.

## 5. Non-Intrusive Zero-Perturbation & Overhead Benchmark (`skewed_512_orig`)

Note: `OFF` ran first in the suite (cold filesystem/cuobjdump cache, `13.630s`), while the subsequent warm runs show exact incremental tracing cost: `BOUNDED_TRACE` (Kernel 1, active SM 0, warps `0,1`, cycles `<= 5000`) adds only **+0.9%** wall time over `SUMMARY_ONLY` (9.891s vs 9.802s) while cutting raw TSV size by **95.2%** (`19.29 MiB -> 951.57 KiB`) and Konata log size by **95.7%** (`9.04 MiB -> 398.83 KiB`). `FULL_TRACE` across all kernels, SMs, and cycles adds **+12.1%** over `SUMMARY_ONLY`.

| Mode | Wall Time (s) | Ratio vs `OFF` | Ratio vs `SUMMARY_ONLY` | `gpu_tot_sim_cycle` | `gpu_tot_sim_insn` | Raw Trace TSV | Summary JSON | Konata `.kanata` | `pprof` (`.pb.gz`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OFF` | 13.630 | 1.00x | 1.39x | 31,200 | 95,136 | 0 B | 0 B | 0 B | 0 B |
| `SUMMARY_ONLY` | 9.802 | 0.72x | 1.00x | 31,200 | 95,136 | 0 B | 80.38 KiB (82,306 B) | 0 B | 0 B |
| `BOUNDED_TRACE` | 9.891 | 0.73x | 1.01x | 31,200 | 95,136 | 951.57 KiB (974,411 B) | 80.38 KiB (82,306 B) | 398.83 KiB (408,405 B) | 6.99 KiB (7,161 B) |
| `FULL_TRACE` | 10.990 | 0.81x | 1.12x | 31,200 | 95,136 | 19.29 MiB (20,230,460 B) | 160.69 KiB (164,542 B) | 9.04 MiB (9,477,575 B) | 7.50 KiB (7,675 B) |

## 6. Automated Validation Summary (All 4 Gates)
- **Gate 1 (Functional & Order Equivalence)**: All runs passed CPU verification (`max_abs_err <= 0.00e+00`, `0` mismatches); `skewed_512_orig` vs `skewed_512_grouped` HPWL delta = `0.000000e+00`.
- **Gate 2 (0-Cycle Perturbation)**: Tracing `OFF == ON` (`gpu_tot_sim_cycle` & `gpu_tot_sim_insn`) confirmed identically on all 5 workloads and across all 4 overhead modes.
- **Gate 3 (Micro-benchmark Ground Truth)**: Verified 100% 32-lane masks in `micro_uniform` and exact `0xffffffff` -> `0x80000000` (lane 31) tail masks in `micro_skewed`.
- **Gate 4 (Upstream Konata CLI & `go tool pprof`)**:
  - `micro_uniform`: `konata-cli` `ok=True`, `instructions=83`, `warnings=0`, `cycles=[5001..6147]`; both `pprof_warp_slots.pb.gz` and `pprof_stall_attribution.pb.gz` verified by `go tool pprof -top`.
  - `micro_skewed`: `konata-cli` `ok=True`, `instructions=237`, `warnings=0`, `cycles=[5001..8205]`; both `pprof_warp_slots.pb.gz` and `pprof_stall_attribution.pb.gz` verified by `go tool pprof -top`.
  - `balanced_512_orig`: `konata-cli` `ok=True`, `instructions=2,192`, `warnings=0`, `cycles=[5001..7795]`; both `pprof_warp_slots.pb.gz` and `pprof_stall_attribution.pb.gz` verified by `go tool pprof -top`.
  - `skewed_512_orig`: `konata-cli` `ok=True`, `instructions=5,612`, `warnings=0`, `cycles=[5001..15415]`; both `pprof_warp_slots.pb.gz` and `pprof_stall_attribution.pb.gz` verified by `go tool pprof -top`.
  - `skewed_512_grouped`: `konata-cli` `ok=True`, `instructions=2,074`, `warnings=0`, `cycles=[5001..15373]`; both `pprof_warp_slots.pb.gz` and `pprof_stall_attribution.pb.gz` verified by `go tool pprof -top`.

## 7. Generated `go tool pprof -top` Sample Excerpt (`skewed_512_orig`)
```text
File: computeHPWL.ptx
Build ID: flashgpusim-sm7_qv100
FlashGPU-Sim SM7_QV100 pipeline profile: workload=skewed_512 order=original
Distinguishes active vs inactive SIMT lane slots across warp net-degree distributions
Type: active_lane_slots
Time: 2026-12-09 07:56:36 UTC
Duration: 10.60us, Total samples = 50160slots 
Showing nodes accounting for 50160slots, 100% of 50160slots total
      flat  flat%   sum%        cum   cum%
 4075slots  8.12%  8.12%  4075slots  8.12%  GlobalWarp_W01 (SM0.W1 deg=2..68, mean=7.3)
 4050slots  8.07% 16.20%  4050slots  8.07%  GlobalWarp_W03 (SM0.W3 deg=2..48, mean=7.2)
 3574slots  7.13% 23.32%  3574slots  7.13%  GlobalWarp_W04 (SM0.W4 deg=2..48, mean=5.6)
 3514slots  7.01% 30.33%  3514slots  7.01%  GlobalWarp_W14 (SM0.W14 deg=2..68, mean=5.3)
 3367slots  6.71% 37.04%  3367slots  6.71%  GlobalWarp_W06 (SM0.W6 deg=2..68, mean=4.8)
 3026slots  6.03% 43.07%  3026slots  6.03%  GlobalWarp_W07 (SM0.W7 deg=2..24, mean=3.6)
 2983slots  5.95% 49.02%  2983slots  5.95%  GlobalWarp_W08 (SM0.W8 deg=2..8, mean=3.4)
 2933slots  5.85% 54.87%  2933slots  5.85%  GlobalWarp_W05 (SM0.W5 deg=2..24, mean=3.3)
 2894slots  5.77% 60.64%  2894slots  5.77%  GlobalWarp_W10 (SM0.W10 deg=2..16, mean=3.0)
 2859slots  5.70% 66.34%  2859slots  5.70%  GlobalWarp_W09 (SM0.W9 deg=2..8, mean=3.0)
 2833slots  5.65% 71.99%  2833slots  5.65%  GlobalWarp_W11 (SM0.W11 deg=2..8, mean=3.1)
 2824slots  5.63% 77.62%  2824slots  5.63%  GlobalWarp_W00 (SM0.W0 deg=2..8, mean=2.8)
 2817slots  5.62% 83.23%  2817slots  5.62%  GlobalWarp_W02 (SM0.W2 deg=2..6, mean=2.8)
 2816slots  5.61% 88.85%  2816slots  5.61%  GlobalWarp_W12 (SM0.W12 deg=2..8, mean=3.0)
 2812slots  5.61% 94.45%  2812slots  5.61%  GlobalWarp_W15 (SM0.W15 deg=2..8, mean=2.8)
 2783slots  5.55%   100%  2783slots  5.55%  GlobalWarp_W13 (SM0.W13 deg=2..8, mean=2.8)
         0     0%   100% 50160slots   100%  computeHPWL 
         0     0%   100% 24539slots 48.92%  high_skew_spread>=16
         0     0%   100% 25621slots 51.08%  mild_skew_spread<16
---
File: computeHPWL.ptx
Build ID: flashgpusim-sm7_qv100
FlashGPU-Sim SM7_QV100 stall attribution: workload=skewed_512 order=original
Separates GMEM dependency, ALU dependency, and resource/scheduler stalls per PTX PC
Type: stall_cycles
Time: 2026-12-09 07:56:36 UTC
Duration: 10.60us, Total samples = 73555cycles 
Showing nodes accounting for 67635cycles, 91.95% of 73555cycles total
Dropped 107 nodes (cum <= 367cycles)
      flat  flat%   sum%        cum   cum%
8636cycles 11.74% 11.74% 8636cycles 11.74%  WAIT_ON MEM_GLOBAL 0x188 (LD)
6128cycles  8.33% 20.07% 6128cycles  8.33%  WAIT_ON MEM_GLOBAL 0x170 (LD)
6081cycles  8.27% 28.34% 6081cycles  8.27%  WAIT_ON MEM_GLOBAL 0x2a0 (LD)
5068cycles  6.89% 35.23% 5068cycles  6.89%  WAIT_ON MEM_GLOBAL 0x220 (LD)
5056cycles  6.87% 42.10% 5056cycles  6.87%  WAIT_ON MEM_GLOBAL 0x2e0 (LD)
4577cycles  6.22% 48.33% 4577cycles  6.22%  WAIT_ON MEM_GLOBAL 0x260 (LD)
4128cycles  5.61% 53.94% 4128cycles  5.61%  WAIT_ON MEM_GLOBAL 0xc0 (LD)
3082cycles  4.19% 58.13% 3082cycles  4.19%  WAIT_ON MEM_GLOBAL 0x78 (LD)
2587cycles  3.52% 61.65% 2587cycles  3.52%  WAIT_ON MEM_GLOBAL 0x238 (LD)
2541cycles  3.45% 65.10% 2541cycles  3.45%  WAIT_ON MEM_GLOBAL 0x278 (LD)
2522cycles  3.43% 68.53% 2522cycles  3.43%  WAIT_ON MEM_GLOBAL 0x2f8 (LD)
2521cycles  3.43% 71.96% 2521cycles  3.43%  WAIT_ON MEM_GLOBAL 0x2b8 (LD)
 975cycles  1.33% 73.28%  975cycles  1.33%  WAIT_ON SP_INT 0x328 (INT)
 863cycles  1.17% 74.45%  863cycles  1.17%  WAIT_ON SP_INT 0x270 (INT)
 858cycles  1.17% 75.62%  858cycles  1.17%  WAIT_ON SP_INT 0x2f0 (INT)
 856cycles  1.16% 76.78%  856cycles  1.16%  WAIT_ON SP_INT 0x228 (INT)
 856cycles  1.16% 77.95%  856cycles  1.16%  WAIT_ON SP_INT 0x2a8 (INT)
 855cycles  1.16% 79.11%  855cycles  1.16%  WAIT_ON SP_INT 0x230 (INT)
 851cycles  1.16% 80.27%  851cycles  1.16%  WAIT_ON SP_INT 0x268 (INT)
 850cycles  1.16% 81.42%  850cycles  1.16%  WAIT_ON SP_INT 0x2e8 (INT)
 848cycles  1.15% 82.58%  848cycles  1.15%  WAIT_ON SP_INT 0x2b0 (INT)
 558cycles  0.76% 83.33%  558cycles  0.76%  WAIT_ON SP_INT 0x250 (ALU)
 555cycles  0.75% 84.09%  555cycles  0.75%  WAIT_ON SP_INT 0x2d0 (ALU)
 551cycles  0.75% 84.84%  551cycles  0.75%  WAIT_ON SP_INT 0x290 (ALU)
 546cycles  0.74% 85.58%  546cycles  0.74%  WAIT_ON SP_INT 0x310 (ALU)
 537cycles  0.73% 86.31%  537cycles  0.73%  WAIT_ON SP_INT 0x240 (ALU)
 537cycles  0.73% 87.04%  537cycles  0.73%  WAIT_ON SP_INT 0x330 (ALU)
 535cycles  0.73% 87.77%  535cycles  0.73%  WAIT_ON SP_INT 0x280 (ALU)
 534cycles  0.73% 88.49%  534cycles  0.73%  WAIT_ON SP_INT 0x2c0 (ALU)
 531cycles  0.72% 89.22%  531cycles  0.72%  WAIT_ON SP_INT 0x300 (ALU)
 529cycles  0.72% 89.94%  529cycles  0.72%  WAIT_ON SP_INT 0x1c0 (INT)
 404cycles  0.55% 90.48%  404cycles  0.55%  WAIT_ON SP_INT 0x180 (INT)
 399cycles  0.54% 91.03%  399cycles  0.54%  WAIT_ON SP_INT 0x178 (INT)
 383cycles  0.52% 91.55%  787cycles  1.07%  0x188 [LD/GLOBAL] ld.global.f32 %f22, [%rd26];
  62cycles 0.084% 91.63%  917cycles  1.25%  0x238 [LD/GLOBAL] ld.global.f32 %f23, [%rd31];
  61cycles 0.083% 91.72%  924cycles  1.26%  0x278 [LD/GLOBAL] ld.global.f32 %f26, [%rd33];
  57cycles 0.077% 91.79%  905cycles  1.23%  0x2b8 [LD/GLOBAL] ld.global.f32 %f29, [%rd35];
  52cycles 0.071% 91.86%  910cycles  1.24%  0x2f8 [LD/GLOBAL] ld.global.f32 %f32, [%rd37];
   6cycles 0.0082% 91.87%  557cycles  0.76%  0x298 [ALU/NONE] selp.f32 %f28, %f26, %f25, %p12;
   5cycles 0.0068% 91.88% 6133cycles  8.34%  0x178 [INT/NONE] mul.wide.s32 %rd25, %r23, 4;
   5cycles 0.0068% 91.88%  404cycles  0.55%  0x180 [INT/NONE] add.s64 %rd26, %rd4, %rd25;
   5cycles 0.0068% 91.89%  551cycles  0.75%  0x318 [ALU/NONE] selp.f32 %f42, %f32, %f31, %p16;
   4cycles 0.0054% 91.90% 8640cycles 11.75%  0x190 [ALU/NONE] setp.lt.f32 %p5, %f22, %f43;
   4cycles 0.0054% 91.90%  541cycles  0.74%  0x248 [ALU/NONE] selp.f32 %f24, %f23, %f43, %p9;
   4cycles 0.0054% 91.91% 2545cycles  3.46%  0x280 [ALU/NONE] setp.lt.f32 %p11, %f26, %f24;
   4cycles 0.0054% 91.91% 6085cycles  8.27%  0x2a8 [INT/NONE] mul.wide.s32 %rd34, %r28, 4;
   4cycles 0.0054% 91.92%  535cycles  0.73%  0x308 [ALU/NONE] selp.f32 %f43, %f32, %f30, %p15;
   3cycles 0.0041% 91.92%  561cycles  0.76%  0x258 [ALU/NONE] selp.f32 %f25, %f23, %f42, %p10;
   3cycles 0.0041% 91.93%  558cycles  0.76%  0x2d8 [ALU/NONE] selp.f32 %f31, %f29, %f28, %p14;
   2cycles 0.0027% 91.93% 5070cycles  6.89%  0x228 [INT/NONE] mul.wide.s32 %rd30, %r26, 4;
   2cycles 0.0027% 91.93%  858cycles  1.17%  0x230 [INT/NONE] add.s64 %rd31, %rd8, %rd30;
   2cycles 0.0027% 91.94%  537cycles  0.73%  0x288 [ALU/NONE] selp.f32 %f27, %f26, %f24, %p11;
   2cycles 0.0027% 91.94% 2523cycles  3.43%  0x2c0 [ALU/NONE] setp.lt.f32 %p13, %f29, %f27;
   2cycles 0.0027% 91.94%  536cycles  0.73%  0x2c8 [ALU/NONE] selp.f32 %f30, %f29, %f27, %p13;
   2cycles 0.0027% 91.94% 2524cycles  3.43%  0x300 [ALU/NONE] setp.lt.f32 %p15, %f32, %f30;
   1cycles 0.0014% 91.94% 4578cycles  6.22%  0x268 [INT/NONE] mul.wide.s32 %rd32, %r27, 4;
   1cycles 0.0014% 91.95%  852cycles  1.16%  0x270 [INT/NONE] add.s64 %rd33, %rd8, %rd32;
   1cycles 0.0014% 91.95%  851cycles  1.16%  0x2f0 [INT/NONE] add.s64 %rd37, %rd8, %rd36;
   1cycles 0.0014% 91.95%  976cycles  1.33%  0x330 [ALU/NONE] setp.lt.s32 %p17, %r37, %r2;
   1cycles 0.0014% 91.95%  538cycles  0.73%  0x338 [BRANCH/NONE] @%p17 bra $L__BB0_8;
   1cycles 0.0014% 91.95% 3083cycles  4.19%  0x80 [ALU/NONE] setp.eq.s16 %p2, %rs1, 0;
         0     0% 91.95%  529cycles  0.72%  0x1c8 [ALU/NONE] setp.ne.s32 %p7, %r36, 0;
         0     0% 91.95% 2587cycles  3.52%  0x240 [ALU/NONE] setp.lt.f32 %p9, %f23, %f43;
         0     0% 91.95%  856cycles  1.16%  0x2b0 [INT/NONE] add.s64 %rd35, %rd8, %rd34;
         0     0% 91.95% 5056cycles  6.87%  0x2e8 [INT/NONE] mul.wide.s32 %rd36, %r29, 4;
         0     0% 91.95% 4144cycles  5.63%  0xd0 [ALU/NONE] setp.ge.s32 %p3, %r3, %r2;
         0     0% 91.95% 17484cycles 23.77%  DEP_ALU
         0     0% 91.95% 52943cycles 71.98%  DEP_GMEM
         0     0% 91.95%  2784cycles  3.78%  RES_PIPE_RF_LDST
         0     0% 91.95% 73555cycles   100%  computeHPWL::stalls
```

## 8. Complementary `SM90_H100` ISPD2015, XPlace A100 Profiling & 3-Stage Kernel Split Findings (Qinkai DUAN)

To evaluate whether single-CTA `computeHPWL` degree-grouping gains generalize across simulator architectures, multi-CTA kernels (`2 threads/net`, `block=64`), real industrial netlists, and end-to-end global placement, we integrate Qinkai DUAN's companion experiments ([`results/sm90_h100_study/`](sm90_h100_study/RESULTS.md), [`results/xplace_profiling/`](xplace_profiling/REPORT.md), and [`results/hpwl_split/`](hpwl_split/metrics.json)):

1. **Multi-CTA `SM90_H100` Memory Contention Trade-off (`hpwl_sm90.cu`, `5500`-cycle launch latency included)**:
   - On synthetic `skewed` (`256` nets, `4,096` pins) and OpenROAD-exported **ISPD2015** circuits (`mgc_fft_1`, `mgc_des_perf_1`, `mgc_matrix_mult_1`), stable degree-grouping dramatically lifts per-warp active-lane utilization (`SM7/warp1` on `skewed`: `33.00% -> 98.51%`, pin-loop `25.23% -> 99.58%`; `mgc_fft_1_sample256`: `58.02% -> 70.02%`, pin-loop `31.67% -> 58.11%`).
   - However, total simulated cycles **increase** across skewed and ISPD2015 inputs (`skewed`: `19,337 -> 19,738` / `+2.07%`; `mgc_fft_1_sample256`: `9,362 -> 12,008` / `+28.26%`; `mgc_des_perf_1_sample256`: `10,767 -> 12,955` / `+20.32%`; `mgc_fft_1_4096`: `490,747 -> 650,349` / `+32.52%`; `mgc_des_perf_1_4096`: `2,148,599 -> 2,811,320` / `+30.84%`).
   - Trace inspection explains why: packing high-degree nets together eliminates intra-warp idle lanes, so `SM7/warp1` on `skewed` issues **`3.94x` more accepted global memory requests (`425 -> 1,673`)** and suffers higher GMEM dependency stall cycles (`11,490 -> 12,108`; `2,539 -> 5,612` on `mgc_fft_1_sample256`). Reducing warp divergence alone does not guarantee wall-clock or cycle speedup without memory-aware work balancing.
2. **Real A100 End-to-End XPlace Global Placement Profiling (`torch.profiler` / CUPTI)**:
   - Across mid-placement optimizer windows (`[200,220)` steps) on full ISPD2015 designs (`mgc_fft_1` `33,307` nets, `mgc_des_perf_1` `112,878` nets, `mgc_matrix_mult_1` `158,527` nets), `DCT/FFT` field transforms consume **`20.18%–31.16%`** of GPU kernel time, **fused wirelength/gradient/HPWL** (`wa_wirelength_masked_scale_hpwl_kernel` + `calc_node_grad`) consumes **`12.55%–16.90%`**, density ops consume `6.56%–13.55%`, and optimizer/evaluation tensor ops consume **`46.59%–48.98%`**.
3. **3-Stage Wirelength Kernel Decomposition (`mgc_fft_1` iter-200 snapshot, `521 x 128`, `SM90_H100`)**:
   - Splitting XPlace's fused kernel into sequential `split_bounds` (`28,096` cyc, **`23.42%`**, `74.10%` GMEM wait sample share, `67.69%` SM0/W0 SIMT), `split_wa` (`39,954` cyc, **`33.30%`**, `58.72%` GMEM + ~3.2% SFU, `61.93%` SM0/W0 SIMT), and `split_gradient` (`51,932` cyc, **`43.28%`**, `68.30%` GMEM + ~4.9% SFU, `55.13%` SM0/W0 SIMT) totals `119,982` simulated cycles (`79.988 us` at `1500 MHz`), confirming that pin-gradient indirect global memory waits, dependency chains, and net-degree divergence — rather than SFU `ex2` throughput — form the primary wirelength bottleneck.

## 9. References

1. S. Yu, Y. Hong, G. Qiu, J. Liu, F. Gu, C. Geng, Z. Wang, C. Zhang, and B. Yu, *"FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads,"* in *59th IEEE/ACM International Symposium on Microarchitecture (MICRO)*, 2026, pp. 989–1005, doi: `10.1109/MICRO67795.2026.00079` ([arXiv:2609.15311](https://arxiv.org/abs/2609.15311), [GitHub](https://github.com/FlashGPU-Sim/FlashGPU-Sim)).
2. A. Bakhoda, G. L. Yuan, W. W. L. Fung, H. Wong, and T. M. Aamodt, *"Analyzing CUDA Workloads Using a Detailed GPU Simulator,"* in *IEEE ISPASS*, 2009, pp. 163–174; and M. Khairy, Z. Shen, T. M. Aamodt, and T. G. Rogers, *"Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling,"* in *ACM/IEEE ISCA*, 2020, pp. 473–486 ([GitHub](https://github.com/accel-sim/accel-sim-framework)).
3. Y. Lin, S. Dhar, W. Li, H. Ren, B. Khailany, and D. Z. Pan, *"DREAMPlace: Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement,"* in *ACM/IEEE Design Automation Conference (DAC)*, 2019, doi: `10.1145/3316781.3317803` ([GitHub](https://github.com/limbo018/DREAMPlace)).
4. L. Liu, B. Fu, M. D. F. Wong, and E. F. Y. Young, *"Xplace: An Extremely Fast and Extensible Global Placement Framework,"* in *ACM/IEEE DAC*, 2022, pp. 1309–1314; and L. Liu et al., *IEEE TCAD*, 2023, doi: `10.1109/TCAD.2023.3346291` ([GitHub](https://github.com/cuhk-eda/Xplace)).
5. I. S. Bustany, D. Chinnery, J. R. Shinnerl, and V. Yutsis, *"ISPD 2015 Benchmarks with Fence Regions and Routing Blockages for Detailed-Routing-Driven Placement,"* in *ACM ISPD*, 2015 ([ISPD 2015 Contest](http://www.ispd.cc/contests/15/ispd2015_contest.html)).
6. R. Shioya, *Konata: A Pipeline Visualizer for gem5 and Processor Simulators*, 2016–2026 ([GitHub](https://github.com/shioyadan/Konata)).
7. Google, *pprof: A Tool for Visualization and Analysis of Profiling Data* ([GitHub](https://github.com/google/pprof)).
