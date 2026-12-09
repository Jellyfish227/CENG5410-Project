# FlashGPU-Sim Pipeline Visualization Test Cases (`SM7_QV100`)

This suite documents all **9 verified test cases** produced by the unified project workflow (Stage 1 FlashGPU-Sim instrumentation → Stage 2 workload simulation & `Kanata`/`pprof` analysis → Stage 3 **FlashGPU-Sim Pipeline Inspector** in `web/public/traces/index.json` and `flashgpu_pipeline_visualizer.html`):

- **4 targeted pipeline microbenchmarks (`TC1`–`TC4`)** designed to isolate fundamental GPU pipeline behaviors (RAW dependency chains vs. 4-way ILP, coalesced cold misses vs. warm L1 hits, 32-sector uncoalesced gathers, asymmetric `__syncthreads()` barriers, and 32-way shared-memory bank conflicts).
- **5 DREAMPlace `computeHPWL<float>` EDA workloads** (`micro_uniform`, `micro_skewed`, `balanced_512_orig`, `skewed_512_orig`, `skewed_512_grouped`) evaluating SIMT warp divergence, tail latency, and degree-grouped reordering.

Every case is verified end-to-end against CPU ground-truth (`mismatches = 0`), strict **0-cycle / 0-instruction trace perturbation** (`FGSIM_PIPE_TRACE` ON vs. OFF), and **0 warnings** in `konata-cli`.

---

## 1. Master Comparison Table (All 9 Test Cases)

| Trace ID | Warps (Block) | Target Kernel Cycles | `gpu_tot_sim_cycle` | Issued Warp Insts | SIMT Eff. (%) | Total / Dep Stalls (cyc) | LDST Stalls (cyc) | GMEM Loads (`insts` / `sectors` / `sec/ld`) | GMEM L1 (`hits` / `misses`) | Konata (`insts` / `dep_edges` / `warn`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| `tc_dep_chain_ilp` | 1 (`32`) | 3,170 | 8,172 | 219 | 100.00% | GMEM 364 · ALU 842 · SFU 1,544 | Coal 0 · Bk 0 | 9 / 24 / 2.667 | 0 / 20 | 234 / 286 / 0 |
| `tc_mem_coalesced` | 2 (`64`) | 1,881 | 6,883 | 240 | 100.00% | GMEM 2,596 · ALU 516 | Coal 0 · Bk 0 | 32 / 104 / 3.250 | 48 / 48 | 264 / 308 / 0 |
| `tc_mem_strided_gather` | 2 (`64`) | 1,878 | 6,880 | 132 | 100.00% | GMEM 2,959 · ALU 260 | Coal 84 · Bk 0 | 22 / 394 / 17.909 | 0 / 384 | 144 / 156 / 0 |
| `tc_smem_bank_barrier` | 4 (`128`) | 5,642 | 10,644 | 1,328 | 100.00% | Total 20,283 (BAR 5,179 · GMEM 6,257 · ALU 4,421 · SMEM 3,041 · SFU 1,248 · Pipe 34 · IBuf 103) | Coal 0 · Bk 1,089 | 60 / 168 / 2.800 | 16 / 128 | 1,448 / 1,645 / 0 |
| `micro_uniform` | 1 (`32`) | 1,330 | 6,332 | 80 | 100.00% | Total 1,060 (GMEM 837 · ALU 219 · IBuf 4) | Total 5 (Coal 5 · Bk 0) | 13 / 48 / 3.692 | 16 / 26 | 83 / 90 / 0 |
| `micro_skewed` | 1 (`32`) | 3,388 | 8,390 | 229 | 36.97% | Total 2,969 (GMEM 2,249 · ALU 714 · IBuf 6) | Total 5 (Coal 5 · Bk 0) | 45 / 80 / 1.778 | 44 / 30 | 237 / 356 / 0 |
| `balanced_512_orig` | 16 (`512`) | 2,978 | 15,960 | 2,144 | 70.34% | Total 40,265 (GMEM 31,570 · ALU 6,749 · Res 1,772 · NSel 68 · IBuf 106) | Total 1,069 (Coal 314 · Bk 755) | 368 / 3,549 / 9.644 | 2,762 / 691 | 2,192 / 2,896 / 0 |
| `skewed_512_orig` | 16 (`512`) | 10,598 | 31,200 | 5,384 | 29.11% | Total 72,656 (GMEM 52,943 · ALU 17,484 · Res 1,885 · NSel 130 · IBuf 214) | Total 899 (Coal 144 · Bk 755) | 1,088 / 3,696 / 3.397 | 2,805 / 795 | 5,612 / 8,746 / 0 |
| `skewed_512_grouped` | 16 (`512`) | 10,556 | 31,116 | 1,991 | 78.73% | Total 35,104 (GMEM 27,052 · ALU 6,121 · Res 1,756 · NSel 56 · IBuf 119) | Total 1,076 (Coal 211 · Bk 865) | 364 / 3,358 / 9.225 | 2,450 / 812 | 2,074 / 2,721 / 0 |

*Sources: `results/microbench_verification.json` (`TC1`–`TC4`) and `results/comparison_table.csv` (`micro_*`, `*_512_*`). Note that in the microbenchmark verification summary, `gmem_load_insts`/`gmem_load_sectors` cover all global load instructions in the traced kernel (including initial kernel-parameter loads).*

---

## 2. Targeted Pipeline Microbenchmarks (`TC1`–`TC4`)

All four microbenchmarks live in [`workloads/pipeline_microbench.cu`](../workloads/pipeline_microbench.cu) and are built, simulated (`OFF` and `ON`), checked against CPU reference arrays, and validated through `konata-cli` by [`scripts/run_microbench_suite.py`](../scripts/run_microbench_suite.py).

### TC1 · `tc_dep_chain_ilp` — RAW Dependency Chain vs. 4-Way ILP
- **Kernel & Launch**: `k_dep_chain_ilp<<<1, 32>>>` (1 warp, `serial_iters = 6`, `ilp_iters = 4`, `n_in = 160`).
- **Verification**: `gpu_tot_sim_cycle = 8,172`, `gpu_tot_sim_insn = 6,880`, `target_kernel_cycles = 3,170`, `max_abs_err = 0.0`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Stall Profile**:
  - `issued_warp_insts = 219`, `simt_efficiency = 100.0%` (`1.0`), `exec_units_observed = ["X_ALU", "X_FP", "X_MEM", "X_SFU"]`.
  - Scoreboard waits: `stall_dep_sfu_cycles = 1,544`, `stall_dep_alu_cycles = 842`, `stall_dep_gmem_cycles = 364`, `stall_dep_shared_cycles = 0`, `stall_dep_barrier_cycles = 0`.
  - Konata: `234` instructions, `286` dependency edges, cycle range `[5001, 7985]`, `0` warnings (`trace.tsv.gz = 23,897 B`, `pipeline.kanata = 160,606 B`).
- **What to Inspect in the UI**:
  1. **Phase 1 (Serialized Chain)**: `rsqrtf` / `__sinf` enter `X_SFU`, forcing downstream `fmaf` (`X_FP`) and integer bit-ops (`X_ALU`) to wait in `STL_SFU` / `STL_ALU` with multi-cycle RAW arrows (`W` edges).
  2. **Phase 2 (4-Way ILP Burst)**: Four independent accumulators (`a0`–`a3`) issue back-to-back into `X_SFU` and overlap execution before writeback.

### TC2 · `tc_mem_coalesced` — Coalesced Global Memory (Cold DRAM Miss vs. Warm L1 Hit)
- **Kernel & Launch**: `k_mem_coalesced<<<1, 64>>>` (2 warps, `pass2_base = 0`, `num_chunks = 6`, `n_in = 1024`). Uses a runtime-dependent zero (`dyn_zero`) so the compiler cannot optimize away Pass 2 global loads.
- **Verification**: `gpu_tot_sim_cycle = 6,883`, `gpu_tot_sim_insn = 7,424`, `target_kernel_cycles = 1,881`, `max_abs_err = 1.90735e-06`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Memory Profile**:
  - `issued_warp_insts = 240`, `simt_efficiency = 100.0%`, `exec_units_observed = ["X_ALU", "X_FP", "X_MEM"]`.
  - Stalls: `stall_dep_gmem_cycles = 2,596`, `stall_dep_alu_cycles = 516`, `ldst_coal_stall_cycles = 0`, `ldst_bk_conf_cycles = 0`.
  - GMEM: `gmem_load_insts = 32`, `gmem_load_sectors = 104` (`3.25` sectors/load), `gmem_l1_hits = 48`, `gmem_l1_misses = 48` (clean 50% miss in Pass 1 / 50% hit in Pass 2).
  - Konata: `264` instructions, `308` dependency edges, cycle range `[5001, 6696]`, `0` warnings (`trace.tsv.gz = 29,844 B`, `pipeline.kanata = 175,307 B`).
- **What to Inspect in the UI**:
  - In **Lane 2 (`Memory`)** and the **Memory Events** tab, contrast Pass 1 (`L1_LATQ -> DRAM_MISS`, long `STL_GMEM`) against Pass 2 (`L1_LATQ -> L1_HIT`, ~22-cycle resolution).

### TC3 · `tc_mem_strided_gather` — Uncoalesced 32B-Strided Gather (`COAL_STALL`)
- **Kernel & Launch**: `k_mem_strided_gather<<<1, 64>>>` (2 warps, `stride = 8` floats = 32 bytes/lane, `step = 512`, `iters = 6`, `n_in = 4096`).
- **Verification**: `gpu_tot_sim_cycle = 6,880`, `gpu_tot_sim_insn = 4,096`, `target_kernel_cycles = 1,878`, `max_abs_err = 1.43051e-06`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Memory Profile**:
  - `issued_warp_insts = 132`, `simt_efficiency = 100.0%`, `exec_units_observed = ["X_ALU", "X_FP", "X_MEM"]`.
  - Stalls: `stall_dep_gmem_cycles = 2,959`, `stall_dep_alu_cycles = 260`, `ldst_coal_stall_cycles = 84` (`MEM_COAL`), `ldst_bk_conf_cycles = 0`.
  - GMEM: `gmem_load_insts = 22`, `gmem_load_sectors = 394` (**`17.909` sectors/load**, 32 sectors per array gather load), `gmem_l1_hits = 0`, `gmem_l1_misses = 384`.
  - Konata: `144` instructions, `156` dependency edges, cycle range `[5001, 6693]`, `0` warnings (`trace.tsv.gz = 34,438 B`, `pipeline.kanata = 95,717 B`).
- **What to Inspect in the UI**:
  - Use **Compare** (`?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather`) to contrast sector amplification (`3.25` vs `17.909` sectors/load), `L1` hit rate (`48` hits vs `0` hits), and `ldst_coal_stall_cycles` (`0` vs `84`).

### TC4 · `tc_smem_bank_barrier` — Asymmetric `__syncthreads()` Barrier & 32-Way Shared Bank Conflicts
- **Kernel & Launch**: `k_smem_bank_barrier<<<1, 128>>>` (4 warps, `bank_stride = 32`, `unit_stride = 1`, `barrier_work_iters = 12`, `smem_iters = 8`, `n_in = 1024`).
- **Verification**: `gpu_tot_sim_cycle = 10,644`, `gpu_tot_sim_insn = 41,760`, `target_kernel_cycles = 5,642`, `max_abs_err = 3.8147e-06`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Stall Profile**:
  - `issued_warp_insts = 1,328`, `simt_efficiency = 100.0%`, `exec_units_observed = ["X_ALU", "X_FP", "X_MEM", "X_SFU"]`.
  - Scoreboard/structural waits (`stallCyclesTotal = 20,283`): `stall_dep_barrier_cycles = 5,179` (`STL_BAR`), `stall_dep_shared_cycles = 3,041` (`STL_SMEM`), `stall_dep_gmem_cycles = 6,257`, `stall_dep_alu_cycles = 4,421`, `stall_dep_sfu_cycles = 1,248`, `stallResPipe = 34`, `stallIbufEmpty = 103`, plus `ldst_bk_conf_cycles = 1,089` (`MEM_BK`).
  - GMEM: `gmem_load_insts = 60`, `gmem_load_sectors = 168` (`2.8` sectors/load), `gmem_l1_hits = 16`, `gmem_l1_misses = 128`.
  - Konata: `1,448` instructions, `1,645` dependency edges, cycle range `[5001, 10457]`, `0` warnings (`trace.tsv.gz = 160,240 B`, `pipeline.kanata = 995,997 B`).
- **What to Inspect in the UI**:
  1. **Asymmetric Barrier**: Warps 0–2 arrive at `__syncthreads()` and accumulate `STL_BAR` waiting ~1,720 cycles for Warp 3 to finish its `if (warp_id == 3)` SFU loop.
  2. **32-Way SMEM Bank Conflicts**: `smem[((lane * 32) + k) & 1023]` forces all 32 lanes onto the same bank, generating `MEM_BK` stalls on Lane 1 and `STL_SMEM` waits on consumers before Phase 3's conflict-free pass.

---

## 3. DREAMPlace `computeHPWL` EDA Benchmarks (Cases 5–9)

These 5 traces capture Kernel 1 (`computeHPWL<float>`, `xy` axes unless noted) of [`workloads/hpwl_harness.cu`](../workloads/hpwl_harness.cu) under synthetic controlled netlists generated by [`workloads/gen_netlists.py`](../workloads/gen_netlists.py) (`results/comparison_table.csv`).

### Case 5 · `micro_uniform` — Controlled 1-Warp Uniform Baseline (`32` Nets × Deg `2`)
- **Config**: `1` warp, `32` nets, `64` pins, `x`-axis, `original` order.
- **Metrics**: `target_kernel_cycles = 1,330` (`gpu_tot_sim_cycle = 6,332`, `gpu_tot_sim_insn = 2,400`), `issued_warp_insts = 80`, `2,560` active lane slots / `0` inactive slots -> **`100.0%` SIMT efficiency**.
- **Stalls & Memory**: `1,060` stall cycles (`837` GMEM, `219` ALU, `4` IBuf), `5` LDST coalescing stalls, `13` GMEM load insts / `48` sectors (`3.692` sec/ld), `38.1%` L1 hit rate (`16` hits / `26` misses), `83` Konata insts / `90` dep edges / `0` warnings.
- **Role**: Clean 32/32 (`0xffffffff`) baseline isolating pure GMEM/ALU dependency stalls from warp divergence.

### Case 6 · `micro_skewed` — Single Hub Net Tail Divergence (`31 × Deg 2 + Lane 31 × Deg 18`)
- **Config**: `1` warp, `32` nets, `80` pins, `x`-axis, `original` order (thread 31 holds degree 18).
- **Metrics**: `target_kernel_cycles = 3,388` (`2.55x` slower than `micro_uniform`; `gpu_tot_sim_cycle = 8,390`, `gpu_tot_sim_insn = 2,547`), `issued_warp_insts = 229`, `2,709` active slots vs. `4,619` inactive slots (`63.03%` inactive) -> **`36.97%` SIMT efficiency**.
- **Stalls & Memory**: `2,969` stall cycles (`2,249` GMEM, `714` ALU, `6` IBuf), `5` LDST coal stalls, `45` GMEM load insts / `80` sectors (`1.778` sec/ld), `59.46%` L1 hit rate (`44` hits / `30` misses), `237` Konata insts / `356` dep edges / `0` warnings.
- **Role**: Lane 3 (`LANES_1_TAIL`) makes tail serialization unmistakable: after degree 2, mask `0xffffffff` collapses to `0x80000000` for 32 tail global loads.

### Case 7 · `balanced_512_orig` — Balanced 512-Net Placement (`Deg 3–5`, 16 Warps)
- **Config**: `16` warps, `512` nets, `2,048` pins, `xy` axes, `original` order.
- **Metrics**: `target_kernel_cycles = 2,978` (`gpu_tot_sim_cycle = 15,960`, `gpu_tot_sim_insn = 90,880`), `issued_warp_insts = 2,144`, `48,256` active vs. `20,352` inactive slots (`29.66%` inactive) -> **`70.34%` SIMT efficiency**.
- **Warp Lifetimes**: min `2,297`, median `2,714.0`, max `2,793` cycles (**skew ratio `1.22x`**).
- **Stalls & Memory**: `40,265` stall cycles (`31,570` GMEM, `6,749` ALU, `1,772` Res, `68` NSel, `106` IBuf), `1,069` LDST stalls (`314` Coal, `755` Bk), `368` GMEM loads / `3,549` sectors (`9.644` sec/ld), `79.99%` L1 hit rate (`2,762` hits / `691` misses), `2,192` Konata insts / `2,896` dep edges / `0` warnings.

### Case 8 · `skewed_512_orig` — Skewed 512-Net Placement (`Deg 2–68`, Original Order)
- **Config**: Exact same `512` nets and `2,048` pins across `16` warps and `xy` axes, but hub nets (`deg 16–68`) are scattered in natural order across 8 warps.
- **Metrics**: `target_kernel_cycles = 10,598` (`3.56x` slower than `balanced_512_orig`; `gpu_tot_sim_cycle = 31,200`, `gpu_tot_sim_insn = 95,136`), `issued_warp_insts = 5,384` (`2.51x`), `50,160` active vs. **`122,128` inactive slots (`70.89%` inactive)** -> **`29.11%` SIMT efficiency**.
- **Warp Lifetimes**: min `2,052`, median `3,177.0`, max `10,413` cycles (**skew ratio `5.07x`**).
- **Stalls & Memory**: `72,656` stall cycles (`52,943` GMEM, `17,484` ALU, `1,885` Res, `130` NSel, `214` IBuf), `899` LDST stalls (`144` Coal, `755` Bk), `1,088` GMEM loads / `3,696` sectors (`3.397` sec/ld), `77.92%` L1 hit rate (`2,805` hits / `795` misses), `5,612` Konata insts / `8,746` dep edges / `0` warnings.

### Case 9 · `skewed_512_grouped` — Skewed 512-Net Placement (`degree_grouped` Reordering)
- **Config**: Reorders the `skewed_512` netlist by descending degree (`preprocess_us = 30.343 us` CPU sort) so hub nets pack into `W00` and warps `W03`–`W15` reach ~100% SIMT uniformity.
- **Metrics**: `target_kernel_cycles = 10,556` (`gpu_tot_sim_cycle = 31,116`, `gpu_tot_sim_insn = 95,136`), **`issued_warp_insts = 1,991` (-63.0%)**, `50,160` active vs. **`13,552` inactive slots (-88.9%, down to `21.27%`)** -> **`78.73%` SIMT efficiency (+49.62 pp)**.
- **Warp Lifetimes**: min `1,705`, median `1,782.5`, max `10,371` cycles (skew ratio `6.08x`, isolating the residual degree-68 net tail cleanly inside `W00`).
- **Stalls & Memory**: `35,104` stall cycles (**-51.7%** vs. original: `27,052` GMEM, `6,121` ALU, `1,756` Res, `56` NSel, `119` IBuf), `1,076` LDST stalls (`211` Coal, `865` Bk), `364` GMEM loads / `3,358` sectors (`9.225` sec/ld), `75.11%` L1 hit rate (`2,450` hits / `812` misses), `2,074` Konata insts / `2,721` dep edges / `0` warnings.

---

## 4. Spotlight Navigation Guide (All 17 Presets)

The **Spotlight Bar** at the top of the **Pipeline Timeline** view jumps straight to curated cycle ranges, optionally locks a warp filter (`warpFilter`), and selects the key instruction (`highlightSeq`):

| Trace | Spotlight ID | Label | Window (`[start, end]`) | Filters | Phenomenon Highlighted |
| --- | --- | --- | --- | --- | --- |
| `tc_dep_chain_ilp` | `serial_chain` | Serialized SFU -> FP -> ALU Chain | `[5207, 5623]` | `seq=17` | Dependent `rsqrtf`/`sinf` (100-cyc `X_SFU`) stalling `fmaf` via `STL_SFU` |
| `tc_dep_chain_ilp` | `ilp_burst` | 4-Way Independent ILP Burst | `[7718, 7984]` | `seq=206` | Four independent `rsqrtf` accumulators issue back-to-back into `X_SFU` |
| `tc_mem_coalesced` | `cold_miss` | Pass 1: Cold DRAM Miss | `[5016, 5330]` | `seq=40` | Unit-stride cold wave traversing `L1_LATQ` -> DRAM fetch |
| `tc_mem_coalesced` | `warm_hit` | Pass 2: Warm L1D Hit | `[6365, 6506]` | `seq=155` | Identical addresses resolved via `L1_LATQ` -> `L1_HIT` in ~22 cycles |
| `tc_mem_strided_gather` | `coal_burst` | 32-Sector COAL_STALL Burst | `[5014, 5390]` | `seq=38` | 32B-strided load splits into 32 sectors, stalling LDST in `MEM_COAL` |
| `tc_mem_strided_gather` | `gmem_chain` | Late Gather + GMEM Wait | `[6358, 6692]` | `seq=125` | Consumer FMA waits in `STL_GMEM` until all 32 cold sectors return |
| `tc_smem_bank_barrier` | `barrier_wait` | Asymmetric `__syncthreads()` Wait | `[6791, 8639]` | `seq=364` | Warps 0–2 wait ~1,720 cyc in `STL_BAR` while Warp 3 finishes SFU loop |
| `tc_smem_bank_barrier` | `bank_conf` | 32-Way Shared Bank Conflicts | `[8373, 8712]` | `seq=485` | Stride-32 shared loads trigger `MEM_BK` stalls & `STL_SMEM` scoreboard waits |
| `micro_uniform` | `full_warp` | Full 32/32 Coalesced Pin Loop | `[5503, 5869]` | `seq=47` | All 32 lanes active (`0xffffffff`); zero divergence stalls |
| `micro_skewed` | `div_split` | Prologue -> Lane-31 Divergence Split | `[5987, 6331]` | `seq=64` | Lanes 0–30 exit after degree 2 while Lane 31 enters the degree-18 tail |
| `micro_skewed` | `tail_1_32` | 1/32 Lane-31 Tail Execution | `[7130, 7505]` | `seq=159` | Red Lane 3 (`LANES_1_TAIL`) shows mask `0x80000000` across global loads |
| `balanced_512_orig` | `early_wave` | All-16-Warp Issue Window | `[5001, 6201]` | — | Opening round-robin warp scheduling & coordinate fetch latency |
| `balanced_512_orig` | `tail_phase` | Tail Straggler Phase (W03) | `[6294, 7794]` | `warp=3` | Final 1,500 cycles of longest warp `W03` (2,793 cyc, 70.6% eff) |
| `skewed_512_orig` | `early_wave` | All-16-Warp Issue Window | `[5001, 6201]` | — | Opening cycles before hub warps diverge across the CTA |
| `skewed_512_orig` | `tail_phase` | Tail Straggler Phase (W01) | `[13914, 15414]` | `warp=1` | Final 1,500 cycles of longest straggler `W01` (10,413 cyc, 17.9% eff) |
| `skewed_512_grouped` | `early_wave` | All-16-Warp Issue Window | `[5001, 6201]` | — | Balanced bulk warps completing in ~1,782 cyc median |
| `skewed_512_grouped` | `tail_phase` | Tail Straggler Phase (W00) | `[13872, 15372]` | `warp=0` | Hub-packed `W00` tail (10,371 cyc, 39.7% eff) isolated from `W01`–`W15` |

---

## 5. URL Deep-Linking Examples (Web UI)

The Web UI in `web/` reads `?trace=`, `?tab=` (`timeline` | `warp` | `memory` | `pprof` | `compare`), `?a=`, and `?b=` on load. The same query parameters work on the live GitHub Pages site ([https://www.chyu.dev/CENG5410-Project/](https://www.chyu.dev/CENG5410-Project/), to which `https://jellyfish227.github.io/CENG5410-Project/` redirects) and on local `npm run dev` (`http://localhost:5173/`):

- **Warp Divergence & 32-Lane Net-Degree Matrix (`micro_skewed`)**:
  [https://www.chyu.dev/CENG5410-Project/?trace=micro_skewed&tab=warp](https://www.chyu.dev/CENG5410-Project/?trace=micro_skewed&tab=warp)
- **Asymmetric Barrier & Shared-Memory Bank-Conflict Timeline (`tc_smem_bank_barrier`)**:
  [https://www.chyu.dev/CENG5410-Project/?trace=tc_smem_bank_barrier&tab=timeline](https://www.chyu.dev/CENG5410-Project/?trace=tc_smem_bank_barrier&tab=timeline)
- **DREAMPlace Degree-Grouping Optimization Comparison (`skewed_512_orig` vs. `skewed_512_grouped`)**:
  [https://www.chyu.dev/CENG5410-Project/?tab=compare&a=skewed_512_orig&b=skewed_512_grouped](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=skewed_512_orig&b=skewed_512_grouped)
- **Coalesced vs. Strided Global Gather Memory Comparison (`tc_mem_coalesced` vs. `tc_mem_strided_gather`)**:
  [https://www.chyu.dev/CENG5410-Project/?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather)

---

## 6. Exact Reproduction Commands

All paths below assume the repository root (`/home/antigravity/Jellyfish227/CENG5410-Project`). Running simulations requires `FLASHGPU_ROOT` (default `/home/antigravity/FlashGPU-Sim`) and `CUDA_ROOT` (default `/home/antigravity/cuda_root`); re-bundling existing traces into the Web UI requires only Python 3.

```bash
# 1. Build both CUDA benchmark binaries (hpwl_harness and pipeline_microbench)
make -C workloads all

# 2. Simulate TC1-TC4 (OFF and ON), verify 0 mismatches & 0-cycle perturbation,
#    run trace_to_viz.py + konata-cli, and regenerate results/microbench_verification.json
python3 scripts/run_microbench_suite.py

# 3. Rebuild all 9 Web UI VizBundle files under web/public/traces/
python3 tools/trace_to_web_bundle.py --build-all-web

# 4. (Optional) Convert any individual FlashGPU-Sim trace into a .viz.json bundle
python3 tools/trace_to_web_bundle.py \
  --id custom_run \
  --trace traces/<run>/trace.tsv.gz \
  --summary traces/<run>/summary.json \
  --manifest traces/<run>/manifest.json \
  --out /tmp/custom_run.viz.json

# 5. Launch, verify, or lint the interactive Web UI
cd web
npm install
npm run dev
npm run build && npm run lint && node scripts/verify_parsers.mjs
```

---

## 7. References

- S. Yu et al., *"FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads,"* *IEEE/ACM MICRO*, 2026 ([arXiv:2609.15311](https://arxiv.org/abs/2609.15311), [GitHub](https://github.com/FlashGPU-Sim/FlashGPU-Sim)).
- Y. Lin et al., *"DREAMPlace: Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement,"* *ACM/IEEE DAC*, 2019 ([GitHub](https://github.com/limbo018/DREAMPlace)).
- R. Shioya, *Konata: Pipeline Visualizer for Processor Simulators* ([GitHub](https://github.com/shioyadan/Konata)).
- Google, *pprof: Profile Visualization and Analysis Tool* ([GitHub](https://github.com/google/pprof)).
- License and third-party notices: [`LICENSE`](../LICENSE), [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
