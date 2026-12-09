# FlashGPU-Sim Pipeline Visualization Test Cases (`SM7_QV100` & `SM90_H100`)

This suite documents all **16 verified test cases** produced by the unified project workflow (Stage 1 FlashGPU-Sim instrumentation → Stage 2 workload simulation & `Kanata`/`pprof` analysis → Stage 3 **FlashGPU-Sim Pipeline Inspector** in `web/public/traces/index.json` and `https://www.chyu.dev/CENG5410-Project/`):

- **4 targeted pipeline microbenchmarks (`TC1`–`TC4`, `SM7_QV100`)** designed to isolate fundamental GPU pipeline behaviors (RAW dependency chains vs. 4-way ILP, coalesced cold misses vs. warm L1 hits, 32-sector uncoalesced gathers, asymmetric `__syncthreads()` barriers, and 32-way shared-memory bank conflicts).
- **5 DREAMPlace `computeHPWL<float>` EDA workloads (`micro_uniform`, `micro_skewed`, `balanced_512_orig`, `skewed_512_orig`, `skewed_512_grouped`, `SM7_QV100`)** evaluating SIMT warp divergence, tail latency, and degree-grouped reordering.
- **7 XPlace / ISPD2015 & 3-Stage Kernel Split runs (`sm90_*`, `split_*`, `SM90_H100`, contributed by Qinkai DUAN)** examining multi-CTA degree-grouping memory contention (`SM7/warp1` on synthetic skewed & OpenROAD-exported ISPD2015 `mgc_fft_1`) and XPlace's 3-stage decomposed wirelength pipeline (`split_bounds`, `split_wa`, `split_gradient`).

Every case is verified against CPU ground-truth (`mismatches = 0`), strict **0-cycle / 0-instruction trace perturbation** (`OFF` vs. `ON`), and **0 warnings** in upstream `konata-cli` / `OnikiriParser`.

---

## 1. Master Comparison Table (All 16 Test Cases)

| Trace ID | Arch · Scope | Kernel / Stage Cycles | `gpu_tot_sim_insn` | Traced Warp Insts | SIMT Eff. (%) | Stalls / Wait Breakdown (cyc) | GMEM Req/Load · L1 (`hit` / `miss`) | Dep Edges (`W`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `tc_dep_chain_ilp` | `SM7_QV100` · 1W (`32`) | 3,170 | 6,880 | 219 | 100.00% | GMEM 364 · ALU 842 · SFU 1,544 | 9 ld / 24 sec · `0 / 20` | 286 |
| `tc_mem_coalesced` | `SM7_QV100` · 2W (`64`) | 1,881 | 7,424 | 240 | 100.00% | GMEM 2,596 · ALU 516 | 32 ld / 104 sec · `48 / 48` | 308 |
| `tc_mem_strided_gather` | `SM7_QV100` · 2W (`64`) | 1,878 | 4,096 | 132 | 100.00% | GMEM 2,959 · ALU 260 · Coal 84 | 22 ld / 394 sec · `0 / 384` | 156 |
| `tc_smem_bank_barrier` | `SM7_QV100` · 4W (`128`) | 5,642 | 41,760 | 1,328 | 100.00% | Tot 20,283 (BAR 5,179 · GMEM 6,257 · ALU 4,421 · SMEM 3,041 · SFU 1,248) · Bk 1,089 | 60 ld / 168 sec · `16 / 128` | 1,645 |
| `micro_uniform` | `SM7_QV100` · 1W (`32`) | 1,330 | 2,400 | 80 | 100.00% | Tot 1,060 (GMEM 837 · ALU 219 · IBuf 4) · Coal 5 | 13 ld / 48 sec · `16 / 26` | 90 |
| `micro_skewed` | `SM7_QV100` · 1W (`32`) | 3,388 | 2,547 | 229 | 36.97% | Tot 2,969 (GMEM 2,249 · ALU 714 · IBuf 6) · Coal 5 | 45 ld / 80 sec · `44 / 30` | 356 |
| `balanced_512_orig` | `SM7_QV100` · 16W (`512`) | 2,978 | 90,880 | 2,144 | 70.34% | Tot 40,265 (GMEM 31,570 · ALU 6,749 · Res 1,772) · LDST 1,069 | 368 ld / 3,549 sec · `2,762 / 691` | 2,896 |
| `skewed_512_orig` | `SM7_QV100` · 16W (`512`) | 10,598 | 95,136 | 5,384 | 29.11% | Tot 72,656 (GMEM 52,943 · ALU 17,484 · Res 1,885) · LDST 899 | 1,088 ld / 3,696 sec · `2,805 / 795` | 8,746 |
| `skewed_512_grouped` | `SM7_QV100` · 16W (`512`) | 10,556 | 95,136 | 1,991 | 78.73% | Tot 35,104 (GMEM 27,052 · ALU 6,121 · Res 1,756) · LDST 1,076 | 364 ld / 3,358 sec · `2,450 / 812` | 2,721 |
| `sm90_skewed` | `SM90_H100` · SM7/W1 (`8×64`) | 19,337 | 104,576 | 537 | 33.00% | Tot 13,038 (GMEM 11,490 · ALU 1,224 · IBuf 324) | 425 reqs · `312 / 113` | 741 |
| `sm90_skewed_grouped` | `SM90_H100` · SM7/W1 (`8×64`) | 19,738 | 104,576 | 537 | 98.51% | Tot 13,657 (GMEM 12,108 · ALU 1,224 · IBuf 325) | 1,673 reqs · `1,248 / 425` | 739 |
| `sm90_fft_sample256` | `SM90_H100` · SM7/W1 (`8×64`) | 9,362 | 42,174 | 141 | 58.02% | Tot 3,174 (GMEM 2,539 · ALU 322 · IBuf 313) | 87 reqs · `52 / 35` | 177 |
| `sm90_fft_sample256_grouped` | `SM90_H100` · SM7/W1 (`8×64`) | 12,008 | 42,174 | 177 | 70.02% | Tot 6,330 (GMEM 5,612 · ALU 404 · IBuf 314) | 251 reqs · `172 / 79` | 233 |
| `split_bounds` | `SM90_H100` · SM0/W0 (`521×128`) | 28,096 | 6,727,734 | 148 | 67.69% | Tot 3,898 (GMEM 3,099 · ALU 345 · Pipe 137 · IBuf 313 · NSel 4) | 94 reqs · `59 / 35` | 186 |
| `split_wa` | `SM90_H100` · SM0/W0 (`521×128`) | 39,954 | 14,169,894 | 374 | 61.93% | Tot 5,707 (GMEM 3,698 · ALU 1,145 · SFU 183 · Pipe 208 · IBuf 454 · NSel 19) | 138 reqs · `88 / 50` | 569 |
| `split_gradient` | `SM90_H100` · SM0/W0 (`521×128`) | 51,932 | 15,004,202 | 412 | 55.13% | Tot 7,657 (GMEM 5,455 · ALU 1,189 · SFU 414 · Pipe 246 · IBuf 302 · NSel 51) | 150 reqs · `92 / 58` | 618 |

*Sources: `results/microbench_verification.json` (`TC1`–`TC4`), `results/comparison_table.csv` (`micro_*`, `*_512_*`), `results/sm90_h100_study/` (`sm90_*`), and `results/hpwl_split/metrics.json` (`split_*`). For `SM90_H100`, `Kernel / Stage Cycles` includes the simulator's fixed 5,500-cycle launch latency on `sm90_*` runs (`simulation.log`), and represents per-stage `gpu_sim_cycle` difference on `split_*` runs (`metrics.json`).*

---

## 2. Targeted Pipeline Microbenchmarks (`TC1`–`TC4`, `SM7_QV100`)

All four microbenchmarks live in [`workloads/pipeline_microbench.cu`](../workloads/pipeline_microbench.cu) and are built, simulated (`OFF` and `ON`), checked against CPU reference arrays, and validated through `konata-cli` by [`scripts/run_microbench_suite.py`](../scripts/run_microbench_suite.py).

### TC1 · `tc_dep_chain_ilp` — RAW Dependency Chain vs. 4-Way ILP
- **Kernel & Launch**: `k_dep_chain_ilp<<<1, 32>>>` (1 warp, `serial_iters = 6`, `ilp_iters = 4`, `n_in = 160`).
- **Verification**: `gpu_tot_sim_cycle = 8,172`, `gpu_tot_sim_insn = 6,880`, `target_kernel_cycles = 3,170`, `max_abs_err = 0.0`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Stall Profile**:
  - `issued_warp_insts = 219`, `simt_efficiency = 100.0%` (`1.0`), `exec_units_observed = ["X_ALU", "X_FP", "X_MEM", "X_SFU"]`.
  - Scoreboard waits: `stall_dep_sfu_cycles = 1,544`, `stall_dep_alu_cycles = 842`, `stall_dep_gmem_cycles = 364`, `stall_dep_shared_cycles = 0`, `stall_dep_barrier_cycles = 0`.
  - Konata: `234` instructions, `286` dependency edges, cycle range `[5001, 7985]`, `0` warnings.
- **What to Inspect in the UI**:
  1. **Phase 1 (Serialized Chain)**: `rsqrtf` / `__sinf` enter `X_SFU`, forcing downstream `fmaf` (`X_FP`) and integer bit-ops (`X_ALU`) to wait in `STL_SFU` / `STL_ALU` with multi-cycle RAW arrows (`W` edges).
  2. **Phase 2 (4-Way ILP Burst)**: Four independent accumulators (`a0`–`a3`) issue back-to-back into `X_SFU` and overlap execution before writeback.

### TC2 · `tc_mem_coalesced` — Coalesced Global Memory (Cold DRAM Miss vs. Warm L1 Hit)
- **Kernel & Launch**: `k_mem_coalesced<<<1, 64>>>` (2 warps, `pass2_base = 0`, `num_chunks = 6`, `n_in = 1024`). Uses `dyn_zero` so Pass 2 global loads are not optimized away.
- **Verification**: `gpu_tot_sim_cycle = 6,883`, `gpu_tot_sim_insn = 7,424`, `target_kernel_cycles = 1,881`, `max_abs_err = 1.90735e-06`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Memory Profile**:
  - `issued_warp_insts = 240`, `simt_efficiency = 100.0%`, `exec_units_observed = ["X_ALU", "X_FP", "X_MEM"]`.
  - Stalls: `stall_dep_gmem_cycles = 2,596`, `stall_dep_alu_cycles = 516`, `ldst_coal_stall_cycles = 0`, `ldst_bk_conf_cycles = 0`.
  - GMEM: `gmem_load_insts = 32`, `gmem_load_sectors = 104` (`3.25` sectors/load), `gmem_l1_hits = 48`, `gmem_l1_misses = 48` (clean 50% miss in Pass 1 / 50% hit in Pass 2).
- **What to Inspect in the UI**: Contrast Pass 1 (`L1_LATQ -> DRAM_MISS`, long `STL_GMEM`) against Pass 2 (`L1_LATQ -> L1_HIT`, ~22-cycle resolution).

### TC3 · `tc_mem_strided_gather` — Uncoalesced 32B-Strided Gather (`COAL_STALL`)
- **Kernel & Launch**: `k_mem_strided_gather<<<1, 64>>>` (2 warps, `stride = 8` floats = 32 bytes/lane, `step = 512`, `iters = 6`, `n_in = 4096`).
- **Verification**: `gpu_tot_sim_cycle = 6,880`, `gpu_tot_sim_insn = 4,096`, `target_kernel_cycles = 1,878`, `max_abs_err = 1.43051e-06`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Memory Profile**:
  - `issued_warp_insts = 132`, `simt_efficiency = 100.0%`, `stall_dep_gmem_cycles = 2,959`, `stall_dep_alu_cycles = 260`, `ldst_coal_stall_cycles = 84` (`MEM_COAL`).
  - GMEM: `gmem_load_insts = 22`, `gmem_load_sectors = 394` (**`17.909` sectors/load**, 32 sectors per gather load), `gmem_l1_hits = 0`, `gmem_l1_misses = 384`.

### TC4 · `tc_smem_bank_barrier` — Asymmetric `__syncthreads()` Barrier & 32-Way Shared Bank Conflicts
- **Kernel & Launch**: `k_smem_bank_barrier<<<1, 128>>>` (4 warps, `bank_stride = 32`, `unit_stride = 1`, `barrier_work_iters = 12`, `smem_iters = 8`, `n_in = 1024`).
- **Verification**: `gpu_tot_sim_cycle = 10,644`, `gpu_tot_sim_insn = 41,760`, `target_kernel_cycles = 5,642`, `max_abs_err = 3.8147e-06`, `mismatches = 0`, `zero_perturbation_verified = true`.
- **Pipeline & Stall Profile**:
  - `issued_warp_insts = 1,328`, `simt_efficiency = 100.0%`.
  - Scoreboard/structural waits (`stallCyclesTotal = 20,283`): `stall_dep_barrier_cycles = 5,179` (`STL_BAR`), `stall_dep_shared_cycles = 3,041` (`STL_SMEM`), `stall_dep_gmem_cycles = 6,257`, `stall_dep_alu_cycles = 4,421`, `stall_dep_sfu_cycles = 1,248`, `stallResPipe = 34`, `stallIbufEmpty = 103`, plus `ldst_bk_conf_cycles = 1,089` (`MEM_BK`).

---

## 3. DREAMPlace `computeHPWL` EDA Benchmarks (`SM7_QV100`, Cases 5–9)

These 5 traces capture Kernel 1 (`computeHPWL<float>`, `xy` axes unless noted) of [`workloads/hpwl_harness.cu`](../workloads/hpwl_harness.cu) under synthetic netlists generated by [`workloads/gen_netlists.py`](../workloads/gen_netlists.py) (`results/comparison_table.csv`).

### Case 5 · `micro_uniform` — Controlled 1-Warp Uniform Baseline (`32` Nets × Deg `2`)
- **Metrics**: `target_kernel_cycles = 1,330` (`gpu_tot_sim_cycle = 6,332`, `gpu_tot_sim_insn = 2,400`), `issued_warp_insts = 80`, `2,560` active / `0` inactive slots -> **`100.0%` SIMT efficiency**.
- **Stalls & Memory**: `1,060` stall cycles (`837` GMEM, `219` ALU, `4` IBuf), `5` LDST coal stalls, `13` GMEM loads / `48` sectors (`3.692` sec/ld), `38.1%` L1 hit rate (`16` hits / `26` misses).

### Case 6 · `micro_skewed` — Single Hub Net Tail Divergence (`31 × Deg 2 + Lane 31 × Deg 18`)
- **Metrics**: `target_kernel_cycles = 3,388` (`2.55x` slower than `micro_uniform`; `gpu_tot_sim_cycle = 8,390`, `gpu_tot_sim_insn = 2,547`), `issued_warp_insts = 229`, `2,709` active vs. `4,619` inactive slots -> **`36.97%` SIMT efficiency**.
- **Stalls & Memory**: `2,969` stall cycles (`2,249` GMEM, `714` ALU, `6` IBuf), `5` LDST coal stalls, `45` GMEM loads / `80` sectors (`1.778` sec/ld), `59.46%` L1 hit rate (`44` hits / `30` misses).

### Case 7 · `balanced_512_orig` — Balanced 512-Net Placement (`Deg 3–5`, 16 Warps)
- **Metrics**: `target_kernel_cycles = 2,978` (`gpu_tot_sim_cycle = 15,960`, `gpu_tot_sim_insn = 90,880`), `issued_warp_insts = 2,144`, `48,256` active vs. `20,352` inactive slots -> **`70.34%` SIMT efficiency** (warp lifetimes `2,297–2,793` cyc, skew `1.22x`).
- **Stalls & Memory**: `40,265` stall cycles (`31,570` GMEM, `6,749` ALU, `1,772` Res, `68` NSel, `106` IBuf), `1,069` LDST stalls (`314` Coal, `755` Bk), `368` GMEM loads / `3,549` sectors (`9.644` sec/ld), `79.99%` L1 hit rate (`2,762` hits / `691` misses).

### Case 8 · `skewed_512_orig` — Skewed 512-Net Placement (`Deg 2–68`, Original Order)
- **Metrics**: `target_kernel_cycles = 10,598` (`3.56x` slower than `balanced_512_orig`; `gpu_tot_sim_cycle = 31,200`, `gpu_tot_sim_insn = 95,136`), `issued_warp_insts = 5,384` (`2.51x`), `50,160` active vs. **`122,128` inactive slots (`70.89%`)** -> **`29.11%` SIMT efficiency** (warp lifetimes `2,052–10,413` cyc, skew `5.07x`).
- **Stalls & Memory**: `72,656` stall cycles (`52,943` GMEM, `17,484` ALU, `1,885` Res, `130` NSel, `214` IBuf), `899` LDST stalls (`144` Coal, `755` Bk), `1,088` GMEM loads / `3,696` sectors (`3.397` sec/ld), `77.92%` L1 hit rate (`2,805` hits / `795` misses).

### Case 9 · `skewed_512_grouped` — Skewed 512-Net Placement (`degree_grouped` Reordering)
- **Metrics**: `target_kernel_cycles = 10,556` (`gpu_tot_sim_cycle = 31,116`, `gpu_tot_sim_insn = 95,136`), **`issued_warp_insts = 1,991` (-63.0%)**, `50,160` active vs. **`13,552` inactive slots (-88.9%)** -> **`78.73%` SIMT efficiency (+49.62 pp)**; `preprocess_us = 30.343 us`; warp lifetimes `1,705 / 1,782.5 / 10,371` cyc.
- **Stalls & Memory**: `35,104` stall cycles (**-51.7%**: `27,052` GMEM, `6,121` ALU, `1,756` Res, `56` NSel, `119` IBuf), `1,076` LDST stalls (`211` Coal, `865` Bk), `364` GMEM loads / `3,358` sectors (`9.225` sec/ld), `75.11%` L1 hit rate (`2,450` hits / `812` misses).

---

## 4. `SM90_H100` ISPD2015 & XPlace 3-Stage Split Benchmarks (Qinkai DUAN, Cases 10–16)

These 7 traces integrate Qinkai DUAN's `FlashGPU-Sim SM90_H100` simulations ([`results/sm90_h100_study/RESULTS.md`](../results/sm90_h100_study/RESULTS.md) & [`results/hpwl_split/metrics.json`](../results/hpwl_split/metrics.json)), converted by [`tools/arc_trace_to_web_bundle.py`](../tools/arc_trace_to_web_bundle.py).

### Case 10 & 11 · `sm90_skewed` vs. `sm90_skewed_grouped` — Synthetic Skewed 256 Nets (`SM7/warp1`)
- **Config**: XPlace-style `hpwl.cu` (`2 threads/net`, `grid=[8,1,1]`, `block=[64,1,1]`, `256` nets, `4,096` pins, `max_abs_err = 0`) observed at critical warp `SM7/warp1`.
- **Original (`sm90_skewed`)**: `19,337` total cycles (`104,576` sim insns), `537` warp insts, **`33.00%` lane utilization (`25.23%` pin-loop)**, `425` accepted GMEM requests (`312` L1 hits / `113` DRAM misses), `11,490` GMEM + `1,224` ALU + `324` IBuf stall cycles, `741` RAW edges.
- **Degree-Grouped (`sm90_skewed_grouped`)**: **`19,738` total cycles (`+2.07%`)**, `537` warp insts, **`98.51%` lane utilization (`99.58%` pin-loop)**, **`1,673` accepted GMEM requests (`3.94x`; `1,248` hits / `425` misses)**, **`12,108` GMEM stall cycles (`+618`)**, `739` RAW edges.
- **Takeaway**: Grouping eliminates idle lanes on `SM7/warp1`, but packs nearly 4× more pin memory requests onto the critical warp, proving that reducing SIMD divergence alone does not guarantee cycle reduction.

### Case 12 & 13 · `sm90_fft_sample256` vs. `sm90_fft_sample256_grouped` — ISPD2015 `mgc_fft_1` (`SM7/warp1`)
- **Config**: Uniform `seed=42` sample of **ISPD2015 `mgc_fft_1`** exported via OpenROAD/OpenDB (`256` nets, `790` pins, `8×64`).
- **Original (`sm90_fft_sample256`)**: `9,362` total cycles (`42,174` sim insns), `141` warp insts, **`58.02%` lane utilization (`31.67%` pin-loop)**, `87` GMEM requests (`52` hits / `35` misses), `2,539` GMEM stall cycles.
- **Degree-Grouped (`sm90_fft_sample256_grouped`)**: **`12,008` total cycles (`+28.26%`)**, `177` warp insts, **`70.02%` lane utilization (`58.11%` pin-loop)**, **`251` GMEM requests (`2.89x`; `172` hits / `79` misses)**, **`5,612` GMEM stall cycles (`2.21x`)**.

### Cases 14–16 · `split_bounds`, `split_wa`, `split_gradient` — 3-Stage XPlace Kernel Split (`mgc_fft_1` Full Iter-200)
- **Config**: Decomposes XPlace's fused `wa_wirelength_masked_scale_hpwl_kernel` across all `33,307` nets and `104,385` pins (`521` blocks × `128` threads) from real placement iteration `200`, simulated sequentially on `SM90_H100` (`119,982` total kernel cycles = `79.988 us` at `1500 MHz`; traced warp `SM0/warp0`):
  - **Stage 1 (`split_bounds`)**: `28,096` cycles (`23.42%` of split), `6,727,734` insns, `148` traced insts, `67.69%` SM0/W0 SIMT (`37.80%` pin-loop), `3,099` GMEM / `345` ALU / `137` Pipe stalls, `94` GMEM reqs (`59` hits / `35` misses). Computes shared `min`/`max` bounds + HPWL.
  - **Stage 2 (`split_wa`)**: `39,954` cycles (`33.30%` of split), `14,169,894` insns, `374` traced insts, `61.93%` SM0/W0 SIMT (`52.25%` pin-loop), `3,698` GMEM / `1,145` ALU / `183` SFU / `208` Pipe stalls, `138` GMEM reqs (`88` hits / `50` misses). Evaluates `ex2.approx` weighted sums.
  - **Stage 3 (`split_gradient`)**: `51,932` cycles (**`43.28%`** of split), `15,004,202` insns, `412` traced insts, `55.13%` SM0/W0 SIMT (`46.03%` pin-loop), `5,455` GMEM / `1,189` ALU / `414` SFU / `246` Pipe stalls, `150` GMEM reqs (`92` hits / `58` misses). Dominated by indirect GMEM waits and dependency chains while storing pin gradients.

---

## 5. Spotlight Navigation Guide (All 31 Presets Across 16 Traces)

| Trace | Spotlight ID | Label | Window (`[start, end]`) | Filters | Phenomenon Highlighted |
| --- | --- | --- | --- | --- | --- |
| `tc_dep_chain_ilp` | `serial_chain` | Serialized SFU -> FP -> ALU Chain | `[5207, 5623]` | `seq=17` | Dependent `rsqrtf`/`sinf` stalling `fmaf` via `STL_SFU` |
| `tc_dep_chain_ilp` | `ilp_burst` | 4-Way Independent ILP Burst | `[7718, 7984]` | `seq=206` | Four independent `rsqrtf` accumulators issue back-to-back |
| `tc_mem_coalesced` | `cold_miss` | Pass 1: Cold DRAM Miss | `[5016, 5330]` | `seq=40` | Unit-stride cold wave traversing `L1_LATQ` -> DRAM fetch |
| `tc_mem_coalesced` | `warm_hit` | Pass 2: Warm L1D Hit | `[6365, 6506]` | `seq=155` | Identical addresses resolved via `L1_LATQ` -> `L1_HIT` |
| `tc_mem_strided_gather` | `coal_burst` | 32-Sector COAL_STALL Burst | `[5014, 5390]` | `seq=38` | 32B-strided load splits into 32 sectors, stalling in `MEM_COAL` |
| `tc_mem_strided_gather` | `gmem_chain` | Late Gather + GMEM Wait | `[6358, 6692]` | `seq=125` | Consumer FMA waits in `STL_GMEM` until 32 sectors return |
| `tc_smem_bank_barrier` | `barrier_wait` | Asymmetric `__syncthreads()` Wait | `[6791, 8639]` | `seq=364` | Warps 0–2 block ~1,720 cyc in `STL_BAR` waiting on Warp 3 |
| `tc_smem_bank_barrier` | `bank_conf` | 32-Way Shared Bank Conflicts | `[8373, 8712]` | `seq=485` | Stride-32 shared loads trigger `MEM_BK` & `STL_SMEM` stalls |
| `micro_uniform` | `full_warp` | Full 32/32 Coalesced Pin Loop | `[5503, 5869]` | `seq=47` | All 32 lanes active (`0xffffffff`); zero divergence stalls |
| `micro_skewed` | `div_split` | Prologue -> Lane-31 Divergence Split | `[5987, 6331]` | `seq=64` | Lanes 0–30 finish at deg 2 while Lane 31 enters deg-18 tail |
| `micro_skewed` | `tail_1_32` | 1/32 Lane-31 Tail Execution | `[7130, 7505]` | `seq=159` | Red Lane 3 (`LANES_1_TAIL`) shows `0x80000000` tail loads |
| `balanced_512_orig` | `early_wave` | All-16-Warp Issue Window | `[5001, 6201]` | — | Opening round-robin warp scheduling & coordinate fetch |
| `balanced_512_orig` | `tail_phase` | Tail Straggler Phase (W03) | `[6294, 7794]` | `warp=3` | Final 1,500 cycles of longest warp `W03` (2,793 cyc, 70.6%) |
| `skewed_512_orig` | `early_wave` | All-16-Warp Issue Window | `[5001, 6201]` | — | Opening cycles before hub warps diverge across the CTA |
| `skewed_512_orig` | `tail_phase` | Tail Straggler Phase (W01) | `[13914, 15414]` | `warp=1` | Final 1,500 cycles of straggler `W01` (10,413 cyc, 17.9%) |
| `skewed_512_grouped` | `early_wave` | All-16-Warp Issue Window | `[5001, 6201]` | — | Balanced bulk warps completing in ~1,782 cyc median |
| `skewed_512_grouped` | `tail_phase` | Tail Straggler Phase (W00) | `[13872, 15372]` | `warp=0` | Hub-packed `W00` tail (10,371 cyc, 39.7%) isolated from bulk |
| `sm90_skewed` | `open_wave` | Opening Wave (SM7/W1) | `[5501, 6201]` | `seq=22` | Initial coordinate fetches on `SM7/warp1` |
| `sm90_skewed` | `pin_loop_div` | Pin-Loop Divergence (6/32 Active) | `[14585, 15603]` | `seq=391` | Skewed pin-loop divergence (`6/32` lanes active) + `STL_GMEM` |
| `sm90_skewed_grouped` | `open_wave` | Opening Wave (SM7/W1) | `[5501, 6201]` | `seq=22` | Initial launches on degree-grouped `SM7/warp1` |
| `sm90_skewed_grouped` | `peak_gmem_stall` | Peak GMEM Contention (32/32 Active) | `[6764, 7794]` | `seq=103` | 32/32 full-lane GMEM burst triggering 12,108 GMEM stall cyc |
| `sm90_fft_sample256` | `open_wave` | Opening Wave (SM7/W1) | `[5501, 6201]` | `seq=22` | Launch of ISPD2015 `mgc_fft_1` 256-net sample on `SM7/W1` |
| `sm90_fft_sample256` | `pin_loop_div` | Pin-Loop Divergence (8/32 Active) | `[7108, 8124]` | `seq=83` | `8/32` active pin traversal in original ISPD2015 order |
| `sm90_fft_sample256_grouped` | `open_wave` | Opening Wave (SM7/W1) | `[5501, 6201]` | `seq=22` | Launch of degree-grouped `mgc_fft_1` on `SM7/W1` |
| `sm90_fft_sample256_grouped` | `pin_loop_div` | Pin-Loop Divergence (20/32 Active) | `[7028, 8046]` | `seq=70` | Higher lane activity (`20/32`) with 2.21× GMEM stall increase |
| `split_bounds` | `open_wave` | Opening Wave (SM0/W0) | `[5501, 6282]` | `seq=22` | Stage 1 bounds kernel entry across 33,307-net snapshot |
| `split_bounds` | `pin_loop_div` | Pin-Loop Divergence (8/32 Active) | `[7733, 8900]` | `seq=93` | Shared `min`/`max` pin scan bottlenecked by `STL_GMEM` |
| `split_wa` | `open_wave` | Opening Wave (SM0/W0) | `[33597, 34429]` | `seq=26` | Stage 2 WA wirelength kernel entry after Stage 1 bounds |
| `split_wa` | `sfu_gmem_loop` | WA Exp (SFU) + GMEM Wait Loop | `[38074, 38914]` | `seq=261` | `ex2.approx` SFU evaluation interleaved with GMEM waits |
| `split_gradient` | `open_wave` | Opening Wave (SM0/W0) | `[73551, 74396]` | `seq=25` | Stage 3 pin-gradient kernel entry (`43.28%` split cost) |
| `split_gradient` | `sfu_gmem_loop` | WA Exp (SFU) + GMEM Wait Loop | `[79751, 80591]` | `seq=277` | Heavy indirect GMEM + SFU gradient computation loop |

---

## 6. URL Deep-Linking Examples (Web UI)

The Web UI in `web/` reads `?trace=`, `?tab=` (`timeline` | `warp` | `memory` | `pprof` | `compare`), `?a=`, and `?b=` on load (works on live [https://www.chyu.dev/CENG5410-Project/](https://www.chyu.dev/CENG5410-Project/), the redirect at `https://jellyfish227.github.io/CENG5410-Project/`, and local `npm run dev`):

- **Warp Divergence & 32-Lane Net-Degree Matrix (`micro_skewed`)**:
  [https://www.chyu.dev/CENG5410-Project/?trace=micro_skewed&tab=warp](https://www.chyu.dev/CENG5410-Project/?trace=micro_skewed&tab=warp)
- **Asymmetric Barrier & Shared-Memory Bank-Conflict Timeline (`tc_smem_bank_barrier`)**:
  [https://www.chyu.dev/CENG5410-Project/?trace=tc_smem_bank_barrier&tab=timeline](https://www.chyu.dev/CENG5410-Project/?trace=tc_smem_bank_barrier&tab=timeline)
- **DREAMPlace Degree-Grouping Optimization on SM7 (`skewed_512_orig` vs. `skewed_512_grouped`)**:
  [https://www.chyu.dev/CENG5410-Project/?tab=compare&a=skewed_512_orig&b=skewed_512_grouped](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=skewed_512_orig&b=skewed_512_grouped)
- **Coalesced vs. Strided Global Gather Memory Comparison (`tc_mem_coalesced` vs. `tc_mem_strided_gather`)**:
  [https://www.chyu.dev/CENG5410-Project/?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=tc_mem_coalesced&b=tc_mem_strided_gather)
- **SM90 Skewed Memory-Contention Trade-off (`sm90_skewed` vs. `sm90_skewed_grouped`)**:
  [https://www.chyu.dev/CENG5410-Project/?tab=compare&a=sm90_skewed&b=sm90_skewed_grouped](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=sm90_skewed&b=sm90_skewed_grouped)
- **SM90 ISPD2015 `mgc_fft_1` Comparison (`sm90_fft_sample256` vs. `sm90_fft_sample256_grouped`)**:
  [https://www.chyu.dev/CENG5410-Project/?tab=compare&a=sm90_fft_sample256&b=sm90_fft_sample256_grouped](https://www.chyu.dev/CENG5410-Project/?tab=compare&a=sm90_fft_sample256&b=sm90_fft_sample256_grouped)
- **XPlace 3-Stage Split Pin-Gradient Timeline (`split_gradient`)**:
  [https://www.chyu.dev/CENG5410-Project/?trace=split_gradient&tab=timeline](https://www.chyu.dev/CENG5410-Project/?trace=split_gradient&tab=timeline)

---

## 7. Exact Reproduction Commands

All paths assume the repository root (`/home/antigravity/Jellyfish227/CENG5410-Project`). Running simulations requires `FLASHGPU_ROOT` and `CUDA_ROOT`; rebuilding bundles requires Python 3.

```bash
# 1. Build both CUDA benchmark binaries (hpwl_harness and pipeline_microbench)
make -C workloads all

# 2. Simulate TC1-TC4 (OFF and ON), verify 0 mismatches & 0-cycle perturbation,
#    run trace_to_viz.py + konata-cli, and regenerate results/microbench_verification.json
python3 scripts/run_microbench_suite.py

# 3. Rebuild the 9 SM7_QV100 Web UI VizBundle files under web/public/traces/
python3 tools/trace_to_web_bundle.py --build-all-web

# 4. Merge the 7 SM90_H100 ISPD2015 & XPlace split bundles from extracted arc_hw
python3 tools/arc_trace_to_web_bundle.py --arc-root /tmp/arc_hw/arc_hw --build-sm90-web

# 5. Launch, verify, or lint the interactive Web UI (7 parser checks)
cd web
npm install
npm run dev
npm run build && npm run lint && node scripts/verify_parsers.mjs
```

---

## 8. References

- S. Yu et al., *"FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads,"* *IEEE/ACM MICRO*, 2026 ([arXiv:2609.15311](https://arxiv.org/abs/2609.15311), [GitHub](https://github.com/FlashGPU-Sim/FlashGPU-Sim)).
- Y. Lin et al., *"DREAMPlace: Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement,"* *ACM/IEEE DAC*, 2019 ([GitHub](https://github.com/limbo018/DREAMPlace)).
- L. Liu, B. Fu, M. D. F. Wong, and E. F. Y. Young, *"Xplace: An Extremely Fast and Extensible Global Placement Framework,"* *ACM/IEEE DAC*, 2022 ([GitHub](https://github.com/cuhk-eda/Xplace)).
- I. S. Bustany, D. Chinnery, J. R. Shinnerl, and V. Yutsis, *"ISPD 2015 Benchmarks with Fence Regions and Routing Blockages for Detailed-Routing-Driven Placement,"* *ACM ISPD*, 2015 ([ISPD 2015 Contest](http://www.ispd.cc/contests/15/ispd2015_contest.html)).
- R. Shioya, *Konata: Pipeline Visualizer for Processor Simulators* ([GitHub](https://github.com/shioyadan/Konata)).
- Google, *pprof: Profile Visualization and Analysis Tool* ([GitHub](https://github.com/google/pprof)).
- License and third-party notices: [`LICENSE`](../LICENSE), [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md), [`licenses/XPlace-LICENSE`](../licenses/XPlace-LICENSE).
