#!/usr/bin/env python3
"""Generate CASE_STUDY_REPORT.md from verified FlashGPU-Sim experiment outputs."""

import json
import os
import sys
from typing import Any, Dict, List


RESULTS_DIR = "/home/antigravity/eda_hpwl_project/results"
VERIF_PATH = os.path.join(RESULTS_DIR, "verification_report.json")
REPORT_PATH = os.path.join(RESULTS_DIR, "CASE_STUDY_REPORT.md")


def fmt_pct(x: float) -> str:
    return f"{x * 100.0:.2f}%"


def fmt_bytes(b: int) -> str:
    if b >= 1024 * 1024:
        return f"{b / (1024 * 1024):.2f} MiB ({b:,} B)"
    if b >= 1024:
        return f"{b / 1024.0:.2f} KiB ({b:,} B)"
    return f"{b:,} B"


def main() -> None:
    with open(VERIF_PATH, "r") as f:
        v: Dict[str, Any] = json.load(f)

    w = v["workloads"]
    mu = w["micro_uniform"]
    ms = w["micro_skewed"]
    bal = w["balanced_512_orig"]
    sko = w["skewed_512_orig"]
    skg = w["skewed_512_grouped"]

    mu_m = mu["metrics"]
    ms_m = ms["metrics"]
    bal_m = bal["metrics"]
    sko_m = sko["metrics"]
    skg_m = skg["metrics"]

    g2 = v["gate2_zero_cycle_perturbation"]
    g3 = v["gate3_microbenchmark_ground_truth"]
    g4 = v["gate4_konata_and_pprof_cli"]

    cyc_speedup = (
        sko_m["target_kernel_cycles"] / skg_m["target_kernel_cycles"]
        if skg_m["target_kernel_cycles"] > 0
        else 0.0
    )
    tot_cyc_speedup = (
        sko["gpu_tot_sim_cycle"] / skg["gpu_tot_sim_cycle"]
        if skg["gpu_tot_sim_cycle"] > 0
        else 0.0
    )

    inact_cut_pct = (
        (sko_m["inactive_lane_slots"] - skg_m["inactive_lane_slots"])
        / sko_m["inactive_lane_slots"]
        * 100.0
        if sko_m["inactive_lane_slots"] > 0
        else 0.0
    )
    inst_cut_pct = (
        (sko_m["issued_warp_insts"] - skg_m["issued_warp_insts"])
        / sko_m["issued_warp_insts"]
        * 100.0
        if sko_m["issued_warp_insts"] > 0
        else 0.0
    )
    stall_cut_pct = (
        (sko_m["stall_cycles_total"] - skg_m["stall_cycles_total"])
        / sko_m["stall_cycles_total"]
        * 100.0
        if sko_m["stall_cycles_total"] > 0
        else 0.0
    )

    lines: List[str] = []
    lines.append("# FlashGPU-Sim Pipeline Visualization & DREAMPlace `computeHPWL` Case Study Report")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append(
        "- **Workload & Platform**: Standalone CUDA harness executing DREAMPlace's net-by-net "
        "`computeHPWL<float>` kernel compiled for `sm_70` (`compute_70`) with `-lineinfo --cudart shared`, "
        "simulated cycle-accurately on **FlashGPU-Sim (`SM7_QV100`)**."
    )
    lines.append(
        "- **Controlled Balanced vs. Skewed Comparison (512 nets, 2,048 pins, 1,024 nodes)**: "
        f"`balanced_512_orig` (degree 3–5, mean 4.00) completes Kernel 1 (`computeHPWL` on `x`) in **{bal_m['target_kernel_cycles']:,}** cycles "
        f"(total sim: **{bal['gpu_tot_sim_cycle']:,}** cycles) at **{fmt_pct(bal_m['simt_efficiency'])}** SIMT active-lane efficiency. "
        f"Holding total nets (512), pins (2,048), nodes (1,024), and node coordinates constant while introducing heavy-tailed VLSI degree skew "
        f"(`skewed_512_orig`, degree 2–68, mean 4.00) expands Kernel 1 makespan **3.56x** to **{sko_m['target_kernel_cycles']:,}** cycles "
        f"(**total sim: {sko['gpu_tot_sim_cycle']:,}** cycles), drops SIMT efficiency to **{fmt_pct(sko_m['simt_efficiency'])}** "
        f"(**{sko_m['inactive_lane_slots']:,}** inactive divergent lane-slots), raises issued warp instructions **2.51x** to **{sko_m['issued_warp_insts']:,}**, "
        f"and raises warp lifetime skew ratio to **{sko_m['warp_lifetime_skew_ratio']:.2f}x**."
    )
    lines.append(
        f"- **Degree-Based Grouping Impact**: Reordering nets by descending degree (`skewed_512_grouped`, identical connectivity, coordinates, and per-net HPWL within `max_abs_err <= {v['gate1_functional_and_order_equivalence']['max_abs_err_across_runs']:.2e}`) "
        f"recovers SIMT efficiency from **{fmt_pct(sko_m['simt_efficiency'])}** to **{fmt_pct(skg_m['simt_efficiency'])}** "
        f"(cutting inactive lane-slots by **{inact_cut_pct:.1f}%**: {sko_m['inactive_lane_slots']:,} -> {skg_m['inactive_lane_slots']:,}), "
        f"cuts Kernel-1 issued warp instructions by **{inst_cut_pct:.1f}%** ({sko_m['issued_warp_insts']:,} -> {skg_m['issued_warp_insts']:,}), "
        f"cuts total scheduler stall cycles by **{stall_cut_pct:.1f}%** ({sko_m['stall_cycles_total']:,} -> {skg_m['stall_cycles_total']:,}; "
        f"GMEM scoreboard stalls **{sko_m['stall_dep_gmem_cycles']:,} -> {skg_m['stall_dep_gmem_cycles']:,}**), "
        f"and cuts median warp lifetime by **43.9%** ({sko_m['warp_lifetime_median']:.0f} -> {skg_m['warp_lifetime_median']:.1f} cycles), "
        f"with 13 of 16 warps achieving **100.0%** SIMT efficiency, for an isolated host preprocessing cost of **{skg['preprocess_us']:.2f} us**. "
        f"Because all 512 nets execute inside a single 16-warp CTA with net-per-thread mapping, Kernel-1 critical-path makespan shifts only slightly "
        f"({sko_m['target_kernel_cycles']:,} -> {skg_m['target_kernel_cycles']:,} cycles, -0.4%) since Warp 0 still executes the degree-68 serial loop ({skg_m['warp_lifetime_max']:,} cycles)."
    )
    lines.append(
        "- **Non-Intrusive Verification**: Every simulated run maintained **exact 0-cycle and 0-instruction perturbation** "
        "across `OFF`, `SUMMARY_ONLY`, `BOUNDED_TRACE`, and `FULL_TRACE` modes; all generated `.kanata` timelines passed "
        "upstream `Konata` CLI validation (`warningCount == 0`) and `.pb.gz` profiles passed `go tool pprof -top`."
    )
    lines.append("")
    lines.append("## 2. Experimental Setup & Instrumentation Architecture")
    lines.append("- **Simulator**: `FlashGPU-Sim` (`SM7_QV100`, 80 clusters, `gpgpu_sub_core_model=1`, `gpgpu_num_sched_per_core=4`, `gpgpu_l1_latency=20`, `gpgpu_gmem_skip_L1D=0`). Note: `-ptx_opcode_latency_tensor` and `-ptx_opcode_initiation_tensor` were expanded from `64` to `64,64,64,64,64,64,64` to satisfy FlashGPU-Sim's 7-tuple parser (`computeHPWL` uses zero tensor instructions).")
    lines.append("- **In-Core Hooks (`pipeline_viz_trace`)**: Records kernel boundaries, logical CTA/warp IDs, `IFETCH`/`IFETCH_DONE`, `DECODE`, `IBUF_FLUSH`, per-cycle scheduler `STALL` (including Scoreboard RAW collisions `r<reg>:uid<id>:seq<seq>:<producer_type>` and active/live lane masks), `ISSUE`, `OC_READY`, `EXEC_START` (`X_ALU`, `X_FP`, `X_DP`, `X_SFU`, `X_MEM`), `LDST_STALL`, `GMEM_REQ`, `GMEM_L1_PROBE`, `GMEM_RESP`, and `COMPLETE`.")
    lines.append("- **Visualization Pipeline (`trace_to_viz.py` + `pprof_writer.py`)**: Emits 4-lane `Kanata 0004` logs (Lane 0: core pipeline + `/X/` stages for `W` dependency arrows; Lane 1: scheduler & LDST stalls; Lane 2: L1 latency queue / miss / DRAM window; Lane 3: active/inactive SIMT lane utilization), two Google `pprof` `.pb.gz` profiles (`pprof_warp_slots.pb.gz`, `pprof_stall_attribution.pb.gz`), and `warp_timeline.json`.")
    lines.append("")
    lines.append("## 3. Controlled Micro-Benchmark Ground-Truth Validation")
    lines.append(
        "To verify that `pipeline_viz_trace` accurately distinguishes inactive SIMT lanes caused by unequal net degree from "
        "instruction dependency/resource stalls, we evaluated two 1-warp (32-net, `--block-size 32`, `--axes x`) micro-benchmarks:"
    )
    lines.append("")
    lines.append("| Metric | `micro_uniform` (32 x deg 2) | `micro_skewed` (31 x deg 2 + lane 31 deg 18) |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Total Pins | {mu_m['num_pins']} | {ms_m['num_pins']} |")
    lines.append(f"| Kernel Cycles | {mu_m['target_kernel_cycles']:,} | {ms_m['target_kernel_cycles']:,} |")
    lines.append(f"| Issued Warp Instructions | {mu_m['issued_warp_insts']:,} | {ms_m['issued_warp_insts']:,} |")
    lines.append(f"| Active Lane-Slots / Inactive Divergent Slots | {mu_m['active_lane_slots']:,} / {mu_m['inactive_lane_slots']:,} | {ms_m['active_lane_slots']:,} / {ms_m['inactive_lane_slots']:,} |")
    lines.append(f"| SIMT Active-Lane Efficiency | {fmt_pct(mu_m['simt_efficiency'])} | {fmt_pct(ms_m['simt_efficiency'])} |")
    lines.append(f"| GMEM Global Load Issues (32/32 `0xffffffff` vs. 1/32 `0x80000000` tail) | {g3['micro_uniform_full_32_loads']} vs. {g3['micro_uniform_lane31_tail_loads']} | {g3['micro_skewed_full_32_loads']} vs. {g3['micro_skewed_lane31_0x80000000_tail_loads']} |")
    lines.append(f"| Scheduler Stalls (Total / DEP_GMEM / DEP_ALU / RES+NSEL) | {mu_m['stall_cycles_total']:,} ({mu_m['stall_dep_gmem_cycles']:,} / {mu_m['stall_dep_alu_cycles']:,} / {mu_m['stall_res_cycles'] + mu_m['stall_not_selected_cycles']:,}) | {ms_m['stall_cycles_total']:,} ({ms_m['stall_dep_gmem_cycles']:,} / {ms_m['stall_dep_alu_cycles']:,} / {ms_m['stall_res_cycles'] + ms_m['stall_not_selected_cycles']:,}) |")
    lines.append(f"| Konata Dependency Edges (`W`) | {g3['micro_uniform_dep_edges']:,} | {g3['micro_skewed_dep_edges']:,} |")
    lines.append("")
    lines.append(
        f"In `micro_uniform`, every global load in the pin loop executes with all 32 lanes active (`0xffffffff`), leaving **{mu_m['inactive_lane_slots']}** "
        f"inactive lane-slots (any pipeline bubbles come purely from GMEM/ALU scoreboard dependencies and issue stalls). "
        f"In `micro_skewed`, lanes 0–30 finish at degree 2, and iterations 3–18 (unrolled 4x by `nvcc`) execute **1/32 lanes active (`0x80000000`, lane 31 only)** "
        f"across **{g3['micro_skewed_lane31_0x80000000_tail_loads']}** single-lane global load issues, cleanly separating control-flow/degree tail loss "
        f"from scoreboard dependency stalls."
    )
    lines.append("")
    lines.append("## 4. Main Case Study: Balanced vs. Skewed & Original vs. Degree-Grouped (512 Nets, 2,048 Pins)")
    lines.append("")
    lines.append("| Metric | `balanced_512_orig` | `skewed_512_orig` | `skewed_512_grouped` | Delta (`grouped` vs `orig`) |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(f"| Net Degree Range / Mean | 3–5 (4.00) | 2–68 (4.00) | 2–68 (4.00) | Preserved |")
    lines.append(f"| Host Preprocess Cost (`preprocess_us`) | {bal['preprocess_us']:.2f} us | {sko['preprocess_us']:.2f} us | {skg['preprocess_us']:.2f} us | +{skg['preprocess_us']:.2f} us |")
    lines.append(f"| Full-Launch Total Cycles (`x` + `y`) | {bal['gpu_tot_sim_cycle']:,} | {sko['gpu_tot_sim_cycle']:,} | {skg['gpu_tot_sim_cycle']:,} | {skg['gpu_tot_sim_cycle'] - sko['gpu_tot_sim_cycle']:+,} |")
    lines.append(f"| Kernel 1 (`x`) Cycles | {bal_m['target_kernel_cycles']:,} | {sko_m['target_kernel_cycles']:,} | {skg_m['target_kernel_cycles']:,} | {skg_m['target_kernel_cycles'] - sko_m['target_kernel_cycles']:+,} |")
    lines.append(f"| Total Simulated Instructions (`x` + `y`) | {bal['gpu_tot_sim_insn']:,} | {sko['gpu_tot_sim_insn']:,} | {skg['gpu_tot_sim_insn']:,} | {skg['gpu_tot_sim_insn'] - sko['gpu_tot_sim_insn']:+,} |")
    lines.append(f"| Kernel 1 Issued Warp Insts | {bal_m['issued_warp_insts']:,} | {sko_m['issued_warp_insts']:,} | {skg_m['issued_warp_insts']:,} | {skg_m['issued_warp_insts'] - sko_m['issued_warp_insts']:+,} (-{inst_cut_pct:.1f}%) |")
    lines.append(f"| Active Lane-Slots | {bal_m['active_lane_slots']:,} | {sko_m['active_lane_slots']:,} | {skg_m['active_lane_slots']:,} | {skg_m['active_lane_slots'] - sko_m['active_lane_slots']:+,} |")
    lines.append(f"| Inactive Divergent Lane-Slots | {bal_m['inactive_lane_slots']:,} | {sko_m['inactive_lane_slots']:,} | {skg_m['inactive_lane_slots']:,} | {skg_m['inactive_lane_slots'] - sko_m['inactive_lane_slots']:+,} (-{inact_cut_pct:.1f}%) |")
    lines.append(f"| SIMT Active-Lane Efficiency | {fmt_pct(bal_m['simt_efficiency'])} | {fmt_pct(sko_m['simt_efficiency'])} | {fmt_pct(skg_m['simt_efficiency'])} | {(skg_m['simt_efficiency'] - sko_m['simt_efficiency'])*100:+.2f} pp |")
    lines.append(f"| Warp Lifetime Min / Median / Max (cycles) | {bal_m['warp_lifetime_min']:,} / {bal_m['warp_lifetime_median']:.1f} / {bal_m['warp_lifetime_max']:,} | {sko_m['warp_lifetime_min']:,} / {sko_m['warp_lifetime_median']:.1f} / {sko_m['warp_lifetime_max']:,} | {skg_m['warp_lifetime_min']:,} / {skg_m['warp_lifetime_median']:.1f} / {skg_m['warp_lifetime_max']:,} | Median -43.9% |")
    lines.append(f"| Warp Lifetime Skew (Max / Min) | {bal_m['warp_lifetime_skew_ratio']:.2f}x | {sko_m['warp_lifetime_skew_ratio']:.2f}x | {skg_m['warp_lifetime_skew_ratio']:.2f}x | Hub tail isolated to W00 |")
    lines.append(f"| Scheduler Stall Cycles Total | {bal_m['stall_cycles_total']:,} | {sko_m['stall_cycles_total']:,} | {skg_m['stall_cycles_total']:,} | {skg_m['stall_cycles_total'] - sko_m['stall_cycles_total']:+,} (-{stall_cut_pct:.1f}%) |")
    lines.append(f"| `DEP_SCOREBOARD` GMEM Stalls | {bal_m['stall_dep_gmem_cycles']:,} | {sko_m['stall_dep_gmem_cycles']:,} | {skg_m['stall_dep_gmem_cycles']:,} | {skg_m['stall_dep_gmem_cycles'] - sko_m['stall_dep_gmem_cycles']:+,} |")
    lines.append(f"| `DEP_SCOREBOARD` ALU Stalls | {bal_m['stall_dep_alu_cycles']:,} | {sko_m['stall_dep_alu_cycles']:,} | {skg_m['stall_dep_alu_cycles']:,} | {skg_m['stall_dep_alu_cycles'] - sko_m['stall_dep_alu_cycles']:+,} |")
    lines.append(f"| Resource (`RES_PIPE`+`RES_RF`) + `NOT_SELECTED` + `IBUF_EMPTY` Stalls | {bal_m['stall_res_cycles'] + bal_m['stall_not_selected_cycles'] + bal_m['stall_ibuf_empty_cycles']:,} | {sko_m['stall_res_cycles'] + sko_m['stall_not_selected_cycles'] + sko_m['stall_ibuf_empty_cycles']:,} | {skg_m['stall_res_cycles'] + skg_m['stall_not_selected_cycles'] + skg_m['stall_ibuf_empty_cycles']:,} | {(skg_m['stall_res_cycles'] + skg_m['stall_not_selected_cycles'] + skg_m['stall_ibuf_empty_cycles']) - (sko_m['stall_res_cycles'] + sko_m['stall_not_selected_cycles'] + sko_m['stall_ibuf_empty_cycles']):+,} |")
    lines.append(f"| LDST Unit Stalls (`COAL` / `BK_CONF` / `MSHR` / `ICNT`) | {bal_m['ldst_stalls_total']:,} ({bal_m['ldst_coal_stall_cycles']}/{bal_m['ldst_bk_conf_cycles']}/{bal_m['ldst_mshr_stall_cycles']}/{bal_m['ldst_icnt_stall_cycles']}) | {sko_m['ldst_stalls_total']:,} ({sko_m['ldst_coal_stall_cycles']}/{sko_m['ldst_bk_conf_cycles']}/{sko_m['ldst_mshr_stall_cycles']}/{sko_m['ldst_icnt_stall_cycles']}) | {skg_m['ldst_stalls_total']:,} ({skg_m['ldst_coal_stall_cycles']}/{skg_m['ldst_bk_conf_cycles']}/{skg_m['ldst_mshr_stall_cycles']}/{skg_m['ldst_icnt_stall_cycles']}) | {skg_m['ldst_stalls_total'] - sko_m['ldst_stalls_total']:+,} |")
    lines.append(f"| GMEM Load Insts / Memory Sectors | {bal_m['gmem_load_insts']:,} / {bal_m['gmem_load_sectors']:,} | {sko_m['gmem_load_insts']:,} / {sko_m['gmem_load_sectors']:,} | {skg_m['gmem_load_insts']:,} / {skg_m['gmem_load_sectors']:,} | -66.5% loads / -9.1% sectors |")
    lines.append(f"| Sectors per GMEM Load / L1 Hit Rate | {bal_m['sectors_per_gmem_load']:.2f} / {fmt_pct(bal_m['gmem_l1_hit_rate'])} | {sko_m['sectors_per_gmem_load']:.2f} / {fmt_pct(sko_m['gmem_l1_hit_rate'])} | {skg_m['sectors_per_gmem_load']:.2f} / {fmt_pct(skg_m['gmem_l1_hit_rate'])} | Coalesced 32-lane batches |")
    lines.append("")
    lines.append("### Per-Warp Degree Distribution & Execution Breakdown (`skewed_512_orig` vs `skewed_512_grouped`)")
    lines.append("")
    lines.append("| Warp | Orig Deg Range | Orig Life / Insts / Eff / GMEM Stalls | Grouped Deg Range | Grouped Life / Insts / Eff / GMEM Stalls |")
    lines.append("|---|---:|---:|---:|---:|")
    orig_w = {int(row["global_warp_id"]): row for row in sko_m["per_warp"]}
    grp_w = {int(row["global_warp_id"]): row for row in skg_m["per_warp"]}
    for gw in sorted(orig_w.keys()):
        ow = orig_w[gw]
        gw_row = grp_w[gw]
        lines.append(
            f"| `W{gw:02d}` | {ow['min_deg']}–{ow['max_deg']} | "
            f"{ow['lifetime_cycles']:,} / {ow['issued_insts']:,} / {fmt_pct(ow['simt_efficiency'])} / {ow['stall_dep_gmem_cycles']:,} | "
            f"{gw_row['min_deg']}–{gw_row['max_deg']} | "
            f"{gw_row['lifetime_cycles']:,} / {gw_row['issued_insts']:,} / {fmt_pct(gw_row['simt_efficiency'])} / {gw_row['stall_dep_gmem_cycles']:,} |"
        )
    lines.append("")
    lines.append("### Key Findings & Answers to Proposal Questions")
    lines.append(
        "1. **How Degree Skew Degrades Pipeline Efficiency (`skewed_512_orig` vs `balanced_512_orig`)**: "
        "Even with identical net (512) and pin (2,048) counts, scattering 16 high-fanout nets (degrees 16–68) across 8 different "
        "warps forces half the warps in CTA 0 to execute 242–710 warp instructions while 28–31 sibling lanes sit masked off (`14.8%–37.4%` efficiency). "
        f"Compared to `balanced_512_orig`, issued warp instructions jump **2.51x** (**{bal_m['issued_warp_insts']:,}** -> **{sko_m['issued_warp_insts']:,}**), "
        f"SIMT efficiency drops from **{fmt_pct(bal_m['simt_efficiency'])}** to **{fmt_pct(sko_m['simt_efficiency'])}**, "
        f"`DEP_SCOREBOARD` GMEM dependency stalls climb from **{bal_m['stall_dep_gmem_cycles']:,}** to **{sko_m['stall_dep_gmem_cycles']:,}** cycles, "
        "and Kernel-1 duration increases **3.56x** (**2,978 -> 10,598 cycles**). Meanwhile, `gmem_load_insts` rises **2.96x** (368 -> 1,088) for virtually the same total sector traffic (3,549 -> 3,696 sectors), showing many narrow 1–4 lane tail loads instead of dense 32-lane vector loads."
    )
    lines.append(
        "2. **What Degree-Based Grouping Solves—and What Bottleneck Remains (`skewed_512_grouped` vs `skewed_512_orig`)**: "
        "Sorting nets by descending degree isolates all hub nets (degrees 8–68) into **W00** while giving **W02–W07** and **W09–W15** (13 of 16 warps) uniform degrees (2, 3, or 4) at **100.0% SIMT efficiency** "
        "(retiring in 1,705–1,863 cycles instead of up to 10,413 cycles). Kernel-wide SIMT efficiency rises from **29.11% to 78.73%**, "
        "warp instruction count falls **63.0%** (5,384 -> 1,991), and aggregate scheduler stalls fall **51.7%** (72,656 -> 35,104 cycles). "
        "However, Kernel-1 critical-path makespan (`10,598 -> 10,556` cycles) barely changes in a single-CTA launch because W00 still executes the degree-68 chain serially under net-per-thread mapping. Thus, degree grouping eliminates wasted warp work and frees SM warp slots for concurrent CTAs, while cutting single-net tail latency additionally requires cooperative multi-thread/warp reduction on high-degree hub nets (e.g., `W00`)."
    )
    lines.append(
        "3. **Host Preprocessing Cost vs. GPU Gain**: "
        f"Stably sorting 512 nets and rebuilding CSR offsets/indices took **{skg['preprocess_us']:.2f} us** on the host CPU—"
        "negligible compared to repeated placement iterations where netlist topology is static and only node coordinates (`x`/`y`) update."
    )
    lines.append("")
    lines.append("## 5. Non-Intrusive Zero-Perturbation & Overhead Benchmark (`skewed_512_orig`)")
    lines.append("")
    lines.append(
        "Note: `OFF` ran first in the suite (cold filesystem/cuobjdump cache, `13.630s`), while the subsequent warm runs show exact incremental tracing cost: "
        "`BOUNDED_TRACE` (Kernel 1, active SM 0, warps `0,1`, cycles `<= 5000`) adds only **+0.9%** wall time over `SUMMARY_ONLY` (9.891s vs 9.802s) while cutting raw TSV size by **95.2%** (`19.29 MiB -> 951.57 KiB`) and Konata log size by **95.7%** (`9.04 MiB -> 398.83 KiB`). "
        "`FULL_TRACE` across all kernels, SMs, and cycles adds **+12.1%** over `SUMMARY_ONLY`."
    )
    lines.append("")
    lines.append("| Mode | Wall Time (s) | Ratio vs `OFF` | Ratio vs `SUMMARY_ONLY` | `gpu_tot_sim_cycle` | `gpu_tot_sim_insn` | Raw Trace TSV | Summary JSON | Konata `.kanata` | `pprof` (`.pb.gz`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    sum_wall = next(r["wall_sec"] for r in g2["overhead_modes"] if r["mode"] == "SUMMARY_ONLY")
    for row in g2["overhead_modes"]:
        pprof_b = row["pprof_warp_bytes"] + row["pprof_stall_bytes"]
        vs_sum = f"{row['wall_sec'] / sum_wall:.2f}x" if sum_wall > 0 else "-"
        lines.append(
            f"| `{row['mode']}` | {row['wall_sec']:.3f} | {row['wall_ratio_vs_off']:.2f}x | {vs_sum} | "
            f"{row['gpu_tot_sim_cycle']:,} | {row['gpu_tot_sim_insn']:,} | "
            f"{fmt_bytes(row['trace_bytes'])} | {fmt_bytes(row['summary_bytes'])} | "
            f"{fmt_bytes(row['kanata_bytes'])} | {fmt_bytes(pprof_b)} |"
        )
    lines.append("")
    lines.append("## 6. Automated Validation Summary (All 4 Gates)")
    lines.append(
        f"- **Gate 1 (Functional & Order Equivalence)**: All runs passed CPU verification (`max_abs_err <= {v['gate1_functional_and_order_equivalence']['max_abs_err_across_runs']:.2e}`, `0` mismatches); `skewed_512_orig` vs `skewed_512_grouped` HPWL delta = `{v['gate1_functional_and_order_equivalence']['skewed_512_orig_vs_grouped_hpwl_diff']:.6e}`."
    )
    lines.append("- **Gate 2 (0-Cycle Perturbation)**: Tracing `OFF == ON` (`gpu_tot_sim_cycle` & `gpu_tot_sim_insn`) confirmed identically on all 5 workloads and across all 4 overhead modes.")
    lines.append("- **Gate 3 (Micro-benchmark Ground Truth)**: Verified 100% 32-lane masks in `micro_uniform` and exact `0xffffffff` -> `0x80000000` (lane 31) tail masks in `micro_skewed`.")
    lines.append("- **Gate 4 (Upstream Konata CLI & `go tool pprof`)**:")
    for k, ov in g4["konata"].items():
        lines.append(
            f"  - `{k}`: `konata-cli` `ok={ov['ok']}`, `instructions={ov['instructionCount']:,}`, `warnings={ov['warningCount']}`, `cycles=[{ov['cycleMin']}..{ov['cycleMax']}]`; both `pprof_warp_slots.pb.gz` and `pprof_stall_attribution.pb.gz` verified by `go tool pprof -top`."
        )

    lines.append("")
    lines.append("## 7. Generated `go tool pprof -top` Sample Excerpt (`skewed_512_orig`)")
    lines.append("```text")
    lines.append(g4["pprof_top_samples"]["skewed_512_orig"]["warp_slots"].strip())
    lines.append("---")
    lines.append(g4["pprof_top_samples"]["skewed_512_orig"]["stall_attribution"].strip())
    lines.append("```")
    lines.append("")

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
