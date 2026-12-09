#!/usr/bin/env python3
"""Convert Qinkai DUAN's arc_hw FlashGPU-Sim (SM90_H100) trace directories
(events.tsv + trace_summary.json + stall_intervals.json + dependencies.json +
simulation.log + timeline.kanata) into compact VizBundle .viz.json files for
the interactive Web UI (`web/public/traces/`)."""

import argparse
from collections import defaultdict
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_ARC_ROOT = "/tmp/arc_hw/arc_hw"

ARC_STATE_TO_STAGE: Dict[str, Tuple[str, str]] = {
    "scoreboard_global_local": ("STL_GMEM", "stallDepGmem"),
    "scoreboard_shared": ("STL_SMEM", "stallDepSmem"),
    "scoreboard_sp_int": ("STL_ALU", "stallDepAlu"),
    "scoreboard_sfu": ("STL_SFU", "stallDepSfu"),
    "scoreboard_tensor": ("STL_TC", "stallDepOther"),
    "barrier": ("STL_BAR", "stallDepBarrier"),
    "membar": ("STL_BAR", "stallDepBarrier"),
    "scoreboard_other": ("STL_DEP", "stallDepOther"),
    "scoreboard_tma": ("STL_DEP", "stallDepOther"),
    "atomic": ("STL_DEP", "stallDepOther"),
    "wait_tma": ("STL_DEP", "stallDepOther"),
    "wait_wgmma": ("STL_DEP", "stallDepOther"),
    "wait_tcgen05": ("STL_DEP", "stallDepOther"),
    "math_pipe_throttle": ("STL_PIPE", "stallResPipe"),
    "mio_throttle": ("STL_PIPE", "stallResPipe"),
    "pipe_stall_other": ("STL_PIPE", "stallResPipe"),
    "not_selected": ("STL_NSEL", "stallNotSelected"),
    "no_instruction": ("STL_IBUF", "stallIbufEmpty"),
}

ARC_SPECS: List[Dict[str, Any]] = [
    {
        "id": "sm90_skewed",
        "rel_dir": "results/trace_skewed_sm7w1",
        "title": "SM90 · Skewed 256 Nets (Original Order, SM7/W1)",
        "subtitle": "SM90_H100 · 19,337 cyc · 33.0% SIMT (25.2% pin-loop) · 425 GMEM reqs",
        "description": (
            "Qinkai DUAN's FlashGPU-Sim SM90_H100 trace of XPlace-style hpwl.cu (2 threads/net, "
            "block=64) on the 256-net skewed dataset (4,096 pins). Observed warp SM7/warp1 runs at "
            "33.0% lane utilization (25.2% in pin-loop) with 425 accepted GMEM requests and 11,490 "
            "memory-dependency stall cycles."
        ),
        "tags": ["SM90_H100", "XPlace HPWL", "Skewed", "SM7/W1"],
        "workload": "sm90_skewed",
        "order": "original",
        "kernel_name": "hpwl_kernel (XPlace SM90_H100)",
        "grid_dim": [8, 1, 1],
        "block_dim": [64, 1, 1],
        "num_nets": 256,
        "num_pins": 4096,
    },
    {
        "id": "sm90_skewed_grouped",
        "rel_dir": "results/trace_skewed_grouped_sm7w1",
        "title": "SM90 · Skewed 256 Nets (Degree-Grouped, SM7/W1)",
        "subtitle": "SM90_H100 · 19,738 cyc (+2.1%) · 98.5% SIMT · 1,673 GMEM reqs (3.9x)",
        "description": (
            "Same 256-net skewed workload sorted stably by net degree on SM90_H100. Grouping lifts "
            "SM7/warp1 lane utilization from 33.0% to 98.5% (99.6% pin-loop), but concentrates 3.94x "
            "more GMEM requests (425 -> 1,673) onto the critical warp, raising memory stalls "
            "(11,490 -> 12,108) and total cycles (+2.07%) — proving divergence reduction alone does "
            "not guarantee speedup."
        ),
        "tags": ["SM90_H100", "Degree-Grouped", "98.5% SIMT", "Mem Contention"],
        "workload": "sm90_skewed",
        "order": "degree_grouped",
        "kernel_name": "hpwl_kernel (XPlace SM90_H100)",
        "grid_dim": [8, 1, 1],
        "block_dim": [64, 1, 1],
        "num_nets": 256,
        "num_pins": 4096,
    },
    {
        "id": "sm90_fft_sample256",
        "rel_dir": "results/trace_mgc_fft_1_sample256_sm7w1",
        "title": "SM90 · ISPD2015 mgc_fft_1 (256-Net Sample, Orig, SM7/W1)",
        "subtitle": "SM90_H100 · 9,362 cyc · 58.0% SIMT · 87 GMEM reqs · Real OpenDB Netlist",
        "description": (
            "Real ISPD2015 mgc_fft_1 circuit exported via OpenROAD/OpenDB (seed=42 uniform 256-net "
            "sample, 790 pins) simulated on FlashGPU-Sim SM90_H100. Observed warp SM7/warp1 executes "
            "141 instructions at 58.0% lane utilization (31.7% pin-loop) with 87 GMEM requests and "
            "2,539 memory-dependency stall cycles."
        ),
        "tags": ["SM90_H100", "ISPD2015", "mgc_fft_1", "Real Circuit"],
        "workload": "mgc_fft_1_sample256",
        "order": "original",
        "kernel_name": "hpwl_kernel (ISPD2015 mgc_fft_1)",
        "grid_dim": [8, 1, 1],
        "block_dim": [64, 1, 1],
        "num_nets": 256,
        "num_pins": 790,
    },
    {
        "id": "sm90_fft_sample256_grouped",
        "rel_dir": "results/trace_mgc_fft_1_sample256_grouped_sm7w1",
        "title": "SM90 · ISPD2015 mgc_fft_1 (256-Net Sample, Grouped, SM7/W1)",
        "subtitle": "SM90_H100 · 12,008 cyc (+28.3%) · 70.0% SIMT · 251 GMEM reqs (2.9x)",
        "description": (
            "Degree-grouped ordering of the exact ISPD2015 mgc_fft_1 256-net sample on SM90_H100. "
            "SM7/warp1 lane utilization improves from 58.0% to 70.0% (pin-loop 31.7% -> 58.1%), while "
            "concentrated high-degree nets increase warp GMEM requests 2.89x (87 -> 251), GMEM "
            "stalls 2.21x (2,539 -> 5,612), and total cycles by +28.26%."
        ),
        "tags": ["SM90_H100", "ISPD2015", "mgc_fft_1", "Degree-Grouped"],
        "workload": "mgc_fft_1_sample256",
        "order": "degree_grouped",
        "kernel_name": "hpwl_kernel (ISPD2015 mgc_fft_1)",
        "grid_dim": [8, 1, 1],
        "block_dim": [64, 1, 1],
        "num_nets": 256,
        "num_pins": 790,
    },
    {
        "id": "split_bounds",
        "rel_dir": "results/split_sim/trace_1",
        "title": "XPlace Split · Stage 1: Bounds + HPWL (mgc_fft_1 Full)",
        "subtitle": "SM90_H100 · 28,096 cyc (23.4% of split) · 67.7% SIMT (SM0/W0) · 74.1% GMEM wait",
        "description": (
            "Stage 1 (split_bounds) of the 3-stage decomposition of XPlace's fused "
            "wa_wirelength_masked_scale_hpwl_kernel on the full ISPD2015 mgc_fft_1 iter-200 snapshot "
            "(33,307 nets, 104,385 pins; 521 blocks x 128 threads). Scans pin coordinates for min/max "
            "bounds shared by WA/gradient and computes HPWL; dominated by global memory dependency waits."
        ),
        "tags": ["SM90_H100", "XPlace Split", "Stage 1: Bounds", "33K Nets"],
        "workload": "xplace_fft_iter200",
        "order": "split_stage_1",
        "kernel_name": "split_bounds (XPlace iter-200)",
        "grid_dim": [521, 1, 1],
        "block_dim": [128, 1, 1],
        "num_nets": 33307,
        "num_pins": 104385,
        "stage_cycles_override": 28096,
        "stage_insn_override": 6727734,
    },
    {
        "id": "split_wa",
        "rel_dir": "results/split_sim/trace_2",
        "title": "XPlace Split · Stage 2: WA Wirelength (mgc_fft_1 Full)",
        "subtitle": "SM90_H100 · 39,954 cyc (33.3% of split) · 61.9% SIMT · 183 SFU + 3,698 GMEM stalls",
        "description": (
            "Stage 2 (split_wa) of XPlace's decomposed wirelength kernel on full ISPD2015 mgc_fft_1 "
            "(33,307 nets, 104,385 pins). Evaluates positive/negative exponentials (ex2.approx.ftz.f32 "
            "on SFU) and weighted sums from Stage 1 min/max bounds. Global memory waits (3,698 cyc) "
            "and ALU/SFU chains (1,145 / 183 cyc) dominate SM0/warp0."
        ),
        "tags": ["SM90_H100", "XPlace Split", "Stage 2: WA", "SFU + GMEM"],
        "workload": "xplace_fft_iter200",
        "order": "split_stage_2",
        "kernel_name": "split_wa (XPlace iter-200)",
        "grid_dim": [521, 1, 1],
        "block_dim": [128, 1, 1],
        "num_nets": 33307,
        "num_pins": 104385,
        "stage_cycles_override": 39954,
        "stage_insn_override": 14169894,
    },
    {
        "id": "split_gradient",
        "rel_dir": "results/split_sim/trace_3",
        "title": "XPlace Split · Stage 3: Pin Gradient (mgc_fft_1 Full)",
        "subtitle": "SM90_H100 · 51,932 cyc (43.3% of split) · 55.1% SIMT · 5,455 GMEM + 414 SFU stalls",
        "description": (
            "Stage 3 (split_gradient), the heaviest stage (43.28% of sequential split cycles) of "
            "XPlace's decomposed wirelength kernel on full ISPD2015 mgc_fft_1 (33,307 nets, 104,385 "
            "pins). Re-traverses pins to compute and store WA pin gradients; combines indirect global "
            "memory waits (5,455 cyc), SFU exponentials (414 cyc), and 55.1% SIMT divergence."
        ),
        "tags": ["SM90_H100", "XPlace Split", "Stage 3: Gradient", "Bottleneck"],
        "workload": "xplace_fft_iter200",
        "order": "split_stage_3",
        "kernel_name": "split_gradient (XPlace iter-200)",
        "grid_dim": [521, 1, 1],
        "block_dim": [128, 1, 1],
        "num_nets": 33307,
        "num_pins": 104385,
        "stage_cycles_override": 51932,
        "stage_insn_override": 15004202,
    },
]


def classify_ptx_instruction(raw_instr: str) -> Tuple[str, str, str, str, str, str, int]:
    """Extract (clean_ptx, op, space, pipe, exec_unit, src_file, src_line) from arc_hw label."""
    src_file = ""
    src_line = 0
    ptx = raw_instr.strip()
    m = re.match(r"PC=0x[0-9a-fA-F]+\s+\(([^:)]+):(\d+)\)\s*(.*)", ptx)
    if m:
        src_file = os.path.basename(m.group(1))
        src_line = int(m.group(2))
        ptx = m.group(3).strip()
    ptx_no_semi = ptx.rstrip(";").strip()
    body = re.sub(r"^@!?\s*%p\d+\s+", "", ptx_no_semi)
    mnemonic = body.split()[0].lower() if body else "other"

    op = "ALU"
    space = "NONE"
    pipe = "INT"
    exec_unit = "X_ALU"

    if mnemonic.startswith("ld."):
        op = "LD"
        pipe = "MEM"
        exec_unit = "X_MEM"
        if ".global" in mnemonic:
            space = "GLOBAL"
        elif ".param" in mnemonic:
            space = "PARAM"
        elif ".shared" in mnemonic:
            space = "SHARED"
        elif ".local" in mnemonic:
            space = "LOCAL"
        elif ".const" in mnemonic:
            space = "CONST"
    elif mnemonic.startswith("st."):
        op = "ST"
        pipe = "MEM"
        exec_unit = "X_MEM"
        if ".global" in mnemonic:
            space = "GLOBAL"
        elif ".shared" in mnemonic:
            space = "SHARED"
        elif ".local" in mnemonic:
            space = "LOCAL"
    elif any(mnemonic.startswith(p) for p in ("ex2.", "rcp.", "rsqrt.", "sqrt.", "sin.", "cos.", "lg2.")):
        op = "SFU"
        pipe = "SFU"
        exec_unit = "X_SFU"
    elif mnemonic.startswith("bra") or mnemonic.startswith("ret") or mnemonic.startswith("exit"):
        op = "BRANCH"
        pipe = "ALU"
        exec_unit = "X_ALU"
    elif ".f64" in mnemonic:
        op = "FP"
        pipe = "DP"
        exec_unit = "X_DP"
    elif ".f32" in mnemonic or ".f16" in mnemonic:
        op = "FP"
        pipe = "FP"
        exec_unit = "X_FP"
    elif mnemonic.startswith(("mul.", "mad.", "add.", "sub.", "shl.", "shr.", "or.", "and.", "xor.", "mov.", "cvt.", "setp.", "selp.")):
        op = "INT" if any(t in mnemonic for t in (".s32", ".u32", ".s64", ".u64", ".b32", ".b64")) else "ALU"
        pipe = "INT"
        exec_unit = "X_ALU"

    return ptx_no_semi or raw_instr, op, space, pipe, exec_unit, src_file, src_line


def extract_regs_from_ptx(ptx: str) -> Tuple[str, str]:
    """Return (out_regs, in_regs) best-effort parsed from PTX text."""
    body = re.sub(r"^@!?\s*%p\d+\s+", "", ptx.rstrip(";").strip())
    parts = body.split(None, 1)
    if len(parts) < 2:
        return "-", "-"
    mnem = parts[0].lower()
    args = [a.strip() for a in parts[1].split(",")]
    reg_re = re.compile(r"%[a-z]+\d+")
    if mnem.startswith("st.") or mnem.startswith("bra"):
        ins = reg_re.findall(parts[1])
        return "-", ",".join(dict.fromkeys(ins)) or "-"
    out_r = reg_re.findall(args[0])
    in_r = reg_re.findall(",".join(args[1:]))
    return (",".join(dict.fromkeys(out_r)) or "-", ",".join(dict.fromkeys(in_r)) or "-")


def parse_kanata_warp_nets(kanata_path: str) -> Tuple[Optional[List[int]], Optional[List[int]]]:
    """Extract 32-lane (laneDegrees, laneOrigNetIds) from timeline.kanata's first instruction label."""
    if not os.path.exists(kanata_path):
        return None, None
    with open(kanata_path, "r", encoding="utf-8", errors="replace") as f:
        for _ in range(120):
            line = f.readline()
            if not line:
                break
            m_nets = re.search(r"nets=\[([^\]]*)\]", line)
            m_deg = re.search(r"degree=\[([^\]]*)\]", line)
            if m_nets and m_deg:
                nets = [int(x.strip()) for x in m_nets.group(1).split(",") if x.strip()]
                degs = [int(x.strip()) for x in m_deg.group(1).split(",") if x.strip()]
                lane_degs: List[int] = []
                lane_nets: List[int] = []
                for n, d in zip(nets, degs):
                    lane_degs.extend([d, d])
                    lane_nets.extend([n, n])
                while len(lane_degs) < 32:
                    lane_degs.append(0)
                    lane_nets.append(-1)
                return lane_degs[:32], lane_nets[:32]
    return None, None


def parse_sim_log_totals(sim_log_path: str) -> Tuple[Optional[int], Optional[int]]:
    if not os.path.exists(sim_log_path):
        return None, None
    txt = open(sim_log_path, "r", encoding="utf-8", errors="replace").read()
    mc = re.findall(r"gpu_tot_sim_cycle\s*=\s*(\d+)", txt)
    mi = re.findall(r"gpu_tot_sim_insn\s*=\s*(\d+)", txt)
    return (int(mc[-1]) if mc else None, int(mi[-1]) if mi else None)


def convert_arc_trace(spec: Dict[str, Any], arc_root: str) -> Dict[str, Any]:
    run_dir = os.path.join(arc_root, spec["rel_dir"])
    events_path = os.path.join(run_dir, "events.tsv")
    summary_path = os.path.join(run_dir, "trace_summary.json")
    stalls_path = os.path.join(run_dir, "stall_intervals.json")
    deps_path = os.path.join(run_dir, "dependencies.json")
    sim_log_path = os.path.join(run_dir, "simulation.log")
    kanata_path = os.path.join(run_dir, "timeline.kanata")

    summary = json.load(open(summary_path, "r", encoding="utf-8"))
    stall_intervals = json.load(open(stalls_path, "r", encoding="utf-8"))
    deps_raw = json.load(open(deps_path, "r", encoding="utf-8")) if os.path.exists(deps_path) else []
    sim_cyc, sim_insn = parse_sim_log_totals(sim_log_path)
    lane_degs, lane_nets = parse_kanata_warp_nets(kanata_path)

    pc_disasm: Dict[int, str] = {}
    for row in summary.get("per_pc", []):
        pc_int = int(row["pc"], 16)
        pc_disasm[pc_int] = row.get("instruction", row["pc"])

    issues: List[Dict[str, Any]] = []
    completes: Dict[int, int] = {}
    mem_reqs_by_uid: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    mem_resps_by_id: Dict[int, int] = {}

    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            cyc = int(parts[0])
            ev = parts[1]
            sm = int(parts[2])
            warp = int(parts[3])
            dyn = int(parts[4])
            uid = int(parts[5])
            pc = int(parts[6])
            mask = int(parts[7])
            a_val = int(parts[8])
            b_val = int(parts[9])
            if ev == "ISSUE":
                issues.append(
                    {
                        "cycle": cyc,
                        "sm": sm,
                        "warp": warp,
                        "dyn": dyn,
                        "uid": uid,
                        "pc": pc,
                        "mask": mask,
                        "a": a_val,
                        "b": b_val,
                    }
                )
            elif ev == "COMPLETE":
                completes[uid] = max(cyc, completes.get(uid, 0))
            elif ev == "MEM_REQUEST":
                mem_reqs_by_uid[uid].append(
                    {"req_id": a_val, "uid": uid, "cycle": cyc, "addr": b_val, "mask": mask}
                )
            elif ev == "MEM_RESPONSE":
                mem_resps_by_id[a_val] = cyc

    issues.sort(key=lambda r: (r["cycle"], r["uid"]))
    uid_to_kid = {r["uid"]: idx for idx, r in enumerate(issues)}

    deps_by_uid: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for d in deps_raw:
        c_uid = int(d["uid"])
        p_uid = int(d["a"])
        if c_uid in uid_to_kid and p_uid in uid_to_kid and c_uid != p_uid:
            reg = d.get("register") or f"r{d.get('b', '?')}"
            deps_by_uid[c_uid].append((uid_to_kid[p_uid], str(reg)))

    stalls_sorted = sorted(
        [s for s in stall_intervals if s.get("reason") != "selected"],
        key=lambda s: (int(s["start"]), int(s["end"])),
    )

    sm_id = issues[0]["sm"] if issues else 0
    hw_warp = issues[0]["warp"] if issues else 0
    gw_id = 0

    insts_out: List[Dict[str, Any]] = []
    mem_txns_out: List[Dict[str, Any]] = []
    pc_stats: Dict[str, Dict[str, Any]] = {}

    warp_stall_totals: Dict[str, int] = defaultdict(int)
    stall_idx = 0
    prev_issue_cyc = stalls_sorted[0]["start"] if stalls_sorted else (issues[0]["cycle"] if issues else 0)
    max_observed_cyc = max(
        [r["cycle"] for r in issues]
        + list(completes.values())
        + list(mem_resps_by_id.values())
        + [int(s["end"]) for s in stalls_sorted]
        or [0]
    )

    for kid, r in enumerate(issues):
        uid = r["uid"]
        issue_cyc = r["cycle"]
        comp_cyc = completes.get(uid, issue_cyc)
        pc_hex = hex(r["pc"])
        raw_dis = pc_disasm.get(r["pc"], f"PC={pc_hex}")
        ptx, op, space, pipe, exec_unit, src_file, src_line = classify_ptx_instruction(raw_dis)
        out_regs, in_regs = extract_regs_from_ptx(ptx)
        active_cnt = r["mask"].bit_count()

        l1_stages: List[List[Any]] = []
        inst_stall_by_field: Dict[str, int] = defaultdict(int)
        first_stall_start = issue_cyc

        while stall_idx < len(stalls_sorted) and int(stalls_sorted[stall_idx]["start"]) < issue_cyc:
            st = stalls_sorted[stall_idx]
            s_start = int(st["start"])
            s_end = int(st["end"])
            reason = st["reason"]
            if s_end <= prev_issue_cyc:
                stall_idx += 1
                continue
            clipped_start = max(s_start, prev_issue_cyc)
            clipped_end = min(s_end, issue_cyc)
            if clipped_end > clipped_start:
                dur = clipped_end - clipped_start
                stage_code, metric_field = ARC_STATE_TO_STAGE.get(reason, ("STL_DEP", "stallDepOther"))
                l1_stages.append([clipped_start, clipped_end, stage_code, f"WARP_STATE:{reason} ({dur} cyc)"])
                inst_stall_by_field[metric_field] += dur
                warp_stall_totals[metric_field] += dur
                first_stall_start = min(first_stall_start, clipped_start)
            if s_end <= issue_cyc:
                stall_idx += 1
            else:
                break

        start_cyc = min(issue_cyc, first_stall_start)
        exec_end = max(issue_cyc + 1, comp_cyc + 1)

        inst_reqs = sorted(mem_reqs_by_uid.get(uid, []), key=lambda m: (m["cycle"], m["req_id"]))
        l2_stages: List[List[Any]] = []
        hits = 0
        misses = 0
        max_resp_cyc = comp_cyc

        if inst_reqs:
            lats: List[int] = []
            for mrec in inst_reqs:
                req_id = mrec["req_id"]
                req_cyc = mrec["cycle"]
                resp_cyc = mem_resps_by_id.get(req_id, max(req_cyc + 1, comp_cyc))
                lat = max(1, resp_cyc - req_cyc)
                lats.append(lat)
                max_resp_cyc = max(max_resp_cyc, resp_cyc)
                status = "L1_HIT" if lat <= 60 else "DRAM_MISS"
                if status == "L1_HIT":
                    hits += 1
                else:
                    misses += 1
                mem_txns_out.append(
                    {
                        "id": len(mem_txns_out),
                        "mfUid": req_id,
                        "reqCyc": req_cyc,
                        "probeCyc": min(req_cyc + 20, resp_cyc),
                        "respCyc": resp_cyc,
                        "latency": lat,
                        "gw": gw_id,
                        "kid": kid,
                        "seq": kid + 1,
                        "pc": pc_hex,
                        "addr": hex(mrec["addr"]),
                        "size": 32,
                        "status": status,
                        "laneMask": r["mask"],
                        "secMask": "0x1",
                    }
                )
            min_req_c = min(m["cycle"] for m in inst_reqs)
            if len(inst_reqs) <= 4:
                for mrec in inst_reqs:
                    rc = mrec["cycle"]
                    resp_c = mem_resps_by_id.get(mrec["req_id"], max(rc + 1, comp_cyc))
                    lat = max(1, resp_c - rc)
                    st_lbl = "L1_HIT" if lat <= 60 else "DRAM_MISS"
                    l2_stages.append([rc, max(rc + 1, resp_c), st_lbl, f"{st_lbl} {hex(mrec['addr'])} ({lat} cyc)"])
            else:
                st_lbl = "DRAM_MISS" if misses > 0 else "L1_HIT"
                l2_stages.append(
                    [
                        min_req_c,
                        max(min_req_c + 1, max_resp_cyc),
                        st_lbl,
                        f"{len(inst_reqs)} reqs ({hits} L1 hits, {misses} misses; {min(lats)}..{max(lats)} cyc)",
                    ]
                )

        ret_cyc = max(exec_end, max_resp_cyc + 1)
        l0_stages: List[List[Any]] = []
        if start_cyc < issue_cyc:
            l0_stages.append([start_cyc, issue_cyc, "SCH"])
        l0_stages.append([issue_cyc, exec_end, exec_unit])

        raw_dep_pairs = deps_by_uid.get(uid, [])
        seen_prod = set()
        dep_kids: List[int] = []
        dep_regs: List[Dict[str, Any]] = []
        for prod_kid, reg_lbl in raw_dep_pairs:
            if prod_kid >= kid:
                continue
            if prod_kid not in seen_prod:
                seen_prod.add(prod_kid)
                dep_kids.append(prod_kid)
            prod_inst = insts_out[prod_kid]
            ptype = "SP_INT"
            if prod_inst["op"] == "LD" and prod_inst["space"] == "GLOBAL":
                ptype = "MEM_GLOBAL"
            elif prod_inst["execUnit"] == "X_SFU":
                ptype = "SFU"
            elif prod_inst["execUnit"] == "X_FP":
                ptype = "FP"
            dep_regs.append({"reg": reg_lbl, "prodKid": prod_kid, "prodType": ptype})

        inst_obj: Dict[str, Any] = {
            "kid": kid,
            "seq": kid + 1,
            "uid": uid,
            "sm": sm_id,
            "hwWarp": hw_warp,
            "gw": gw_id,
            "pc": pc_hex,
            "op": op,
            "space": space,
            "pipe": pipe,
            "execUnit": exec_unit,
            "ptx": ptx,
            "src": f"{src_file}:{src_line}" if src_file else "",
            "outRegs": out_regs,
            "inRegs": in_regs,
            "activeCnt": active_cnt,
            "activeMask": r["mask"],
            "liveCnt": 32,
            "flushed": False,
            "startCyc": start_cyc,
            "decodeCyc": start_cyc,
            "issueCyc": issue_cyc,
            "ocCyc": None,
            "execCyc": issue_cyc,
            "completeCyc": comp_cyc,
            "retCyc": ret_cyc,
            "l0": l0_stages,
            "l1": l1_stages,
            "l2": l2_stages,
            "l3": [[issue_cyc, exec_end, active_cnt]],
            "deps": sorted(dep_kids),
            "depRegs": dep_regs,
        }
        if inst_reqs:
            inst_obj["mem"] = {
                "reqCount": len(inst_reqs),
                "hits": hits,
                "misses": misses,
                "hitReserved": 0,
                "bypass": 0,
                "sectors": len(inst_reqs),
            }
        insts_out.append(inst_obj)

        pm = pc_stats.get(pc_hex)
        if pm is None:
            pm = {
                "pc": pc_hex,
                "op": op,
                "space": space,
                "srcFile": src_file,
                "srcLine": src_line,
                "ptx": ptx,
                "issueCount": 0,
                "activeLanesSum": 0,
                "inactiveLanesSum": 0,
                "stallDepGmem": 0,
                "stallDepAlu": 0,
                "stallDepOther": 0,
                "stallRes": 0,
                "stallNotSelected": 0,
                "ldstStall": 0,
                "gmemLoadSectors": 0,
                "gmemL1Hits": 0,
                "gmemL1Misses": 0,
                "gmemL1HitReserved": 0,
                "execLatencySum": 0,
                "completedCount": 0,
            }
            pc_stats[pc_hex] = pm
        pm["issueCount"] += 1
        pm["activeLanesSum"] += active_cnt
        pm["inactiveLanesSum"] += max(0, 32 - active_cnt)
        pm["stallDepGmem"] += inst_stall_by_field["stallDepGmem"]
        pm["stallDepAlu"] += inst_stall_by_field["stallDepAlu"]
        pm["stallDepOther"] += (
            inst_stall_by_field["stallDepSfu"]
            + inst_stall_by_field["stallDepSmem"]
            + inst_stall_by_field["stallDepBarrier"]
            + inst_stall_by_field["stallDepOther"]
        )
        pm["stallRes"] += inst_stall_by_field["stallResPipe"]
        pm["stallNotSelected"] += inst_stall_by_field["stallNotSelected"]
        pm["gmemLoadSectors"] += len(inst_reqs)
        pm["gmemL1Hits"] += hits
        pm["gmemL1Misses"] += misses
        pm["execLatencySum"] += max(1, comp_cyc - issue_cyc)
        pm["completedCount"] += 1

        prev_issue_cyc = issue_cyc

    while stall_idx < len(stalls_sorted):
        st = stalls_sorted[stall_idx]
        s_start = max(int(st["start"]), prev_issue_cyc)
        s_end = int(st["end"])
        if s_end > s_start:
            _, metric_field = ARC_STATE_TO_STAGE.get(st["reason"], ("STL_DEP", "stallDepOther"))
            warp_stall_totals[metric_field] += s_end - s_start
        stall_idx += 1

    edge_map: Dict[Tuple[str, str, str], int] = defaultdict(int)
    for inst in insts_out:
        if not inst["depRegs"] or not inst["l1"]:
            continue
        dep_stall = sum(
            (s[1] - s[0])
            for s in inst["l1"]
            if s[2] in ("STL_GMEM", "STL_ALU", "STL_SFU", "STL_SMEM", "STL_DEP", "STL_TC")
        )
        if dep_stall <= 0:
            continue
        has_gmem_stall = any(s[2] == "STL_GMEM" for s in inst["l1"])
        has_sfu_stall = any(s[2] == "STL_SFU" for s in inst["l1"])
        chosen = inst["depRegs"][-1]
        if has_gmem_stall:
            for dr in reversed(inst["depRegs"]):
                if dr["prodType"] == "MEM_GLOBAL":
                    chosen = dr
                    break
        elif has_sfu_stall:
            for dr in reversed(inst["depRegs"]):
                if dr["prodType"] == "SFU":
                    chosen = dr
                    break
        prod = insts_out[chosen["prodKid"]]
        edge_map[(prod["pc"], inst["pc"], chosen["prodType"])] += dep_stall

    stall_edges = [
        {
            "producerPc": k[0],
            "consumerPc": k[1],
            "producerType": k[2],
            "stallCycles": v,
        }
        for k, v in sorted(edge_map.items(), key=lambda kv: -kv[1])[:40]
    ]

    total_issued = len(insts_out)
    active_slots = sum(i["activeCnt"] for i in insts_out)
    inactive_slots = sum(max(0, 32 - i["activeCnt"]) for i in insts_out)
    simt_eff = active_slots / (32 * total_issued) if total_issued > 0 else 0.0
    cyc_min = min((i["startCyc"] for i in insts_out), default=0)
    cyc_max = max((i["retCyc"] for i in insts_out), default=max_observed_cyc)
    lifetime = max(1, cyc_max - cyc_min + 1)

    gmem_load_insts = sum(1 for i in insts_out if i.get("mem"))
    gmem_sectors = len(mem_txns_out)
    gmem_hits = sum(1 for m in mem_txns_out if m["status"] == "L1_HIT")
    gmem_misses = sum(1 for m in mem_txns_out if m["status"] == "DRAM_MISS")
    dep_edge_count = sum(len(i["deps"]) for i in insts_out)

    stall_total = sum(warp_stall_totals.values())

    valid_degs = [d for d in (lane_degs or []) if d > 0]
    min_deg = min(valid_degs) if valid_degs else None
    max_deg = max(valid_degs) if valid_degs else None
    mean_deg = (sum(valid_degs) / len(valid_degs)) if valid_degs else None
    deg_spread = (max_deg - min_deg) if (min_deg is not None and max_deg is not None) else None

    warp_metric = {
        "gw": gw_id,
        "sm": sm_id,
        "hwWarp": hw_warp,
        "lcta": 0,
        "cwarp": hw_warp,
        "firstCycle": cyc_min,
        "lastCycle": cyc_max,
        "lifetimeCycles": lifetime,
        "issuedInsts": total_issued,
        "activeLaneSlots": active_slots,
        "inactiveLaneSlots": inactive_slots,
        "exitedLaneSlots": 0,
        "simtEfficiency": simt_eff,
        "stallDepGmem": warp_stall_totals["stallDepGmem"],
        "stallDepSmem": warp_stall_totals["stallDepSmem"],
        "stallDepAlu": warp_stall_totals["stallDepAlu"],
        "stallDepSfu": warp_stall_totals["stallDepSfu"],
        "stallDepBarrier": warp_stall_totals["stallDepBarrier"],
        "stallDepOther": warp_stall_totals["stallDepOther"],
        "stallResPipe": warp_stall_totals["stallResPipe"],
        "stallResRf": 0,
        "stallNotSelected": warp_stall_totals["stallNotSelected"],
        "stallIbufEmpty": warp_stall_totals["stallIbufEmpty"],
        "ldstCoal": 0,
        "ldstBkConf": 0,
        "ldstMshr": 0,
        "ldstIcnt": 0,
        "gmemLoadInsts": gmem_load_insts,
        "gmemLoadSectors": gmem_sectors,
        "gmemL1Hits": gmem_hits,
        "gmemL1Misses": gmem_misses,
        "gmemL1HitReserved": 0,
        "minDeg": min_deg,
        "maxDeg": max_deg,
        "meanDeg": round(mean_deg, 2) if mean_deg is not None else None,
        "degSpread": deg_spread,
        "laneDegrees": lane_degs,
        "laneOrigNetIds": lane_nets,
    }

    spotlights: List[Dict[str, Any]] = []
    first_mem_inst = next((i for i in insts_out if i.get("mem")), insts_out[min(8, len(insts_out) - 1)])
    s1_start = cyc_min
    s1_end = min(cyc_max, max(cyc_min + 700, first_mem_inst["retCyc"] + 120))
    spotlights.append(
        {
            "id": "open_wave",
            "label": f"Opening Wave (SM{sm_id}/W{hw_warp})",
            "summary": f"Kernel launch into initial global pin-coordinate fetches on SM{sm_id}/warp{hw_warp}.",
            "cycleStart": s1_start,
            "cycleEnd": s1_end,
            "highlightSeq": first_mem_inst["seq"],
        }
    )

    sfu_insts = [i for i in insts_out if i["execUnit"] == "X_SFU"]
    pin_loop_pcs = set(p.lower() for p in summary.get("pin_loop_pcs", []))
    div_insts = [i for i in insts_out if i["pc"].lower() in pin_loop_pcs and i["activeCnt"] < 32]

    if spec["id"] in ("split_wa", "split_gradient") and sfu_insts:
        mid_sfu = sfu_insts[len(sfu_insts) // 2]
        s2_start = max(cyc_min, mid_sfu["startCyc"] - 350)
        s2_end = min(cyc_max, mid_sfu["retCyc"] + 450)
        spotlights.append(
            {
                "id": "sfu_gmem_loop",
                "label": "WA Exp (SFU) + GMEM Wait Loop",
                "summary": (
                    f"Pin-loop ex2.approx SFU instructions interleaved with global coordinate loads "
                    f"({warp_stall_totals['stallDepGmem']:,} GMEM vs. {warp_stall_totals['stallDepSfu']} SFU stall cyc)."
                ),
                "cycleStart": s2_start,
                "cycleEnd": s2_end,
                "highlightSeq": mid_sfu["seq"],
            }
        )
    elif div_insts and simt_eff < 0.75:
        pick = max(
            div_insts,
            key=lambda i: (sum(s[1] - s[0] for s in i["l1"]), 32 - i["activeCnt"]),
        )
        s2_start = max(cyc_min, pick["startCyc"] - 250)
        s2_end = min(cyc_max, pick["retCyc"] + 450)
        spotlights.append(
            {
                "id": "pin_loop_div",
                "label": f"Pin-Loop Divergence ({pick['activeCnt']}/32 Active)",
                "summary": (
                    f"Active lanes drop to {pick['activeCnt']}/32 (mask 0x{pick['activeMask']:08x}) "
                    f"during skewed pin traversal with long STL_GMEM waits."
                ),
                "cycleStart": s2_start,
                "cycleEnd": s2_end,
                "highlightSeq": pick["seq"],
            }
        )
    else:
        pick = max(
            insts_out,
            key=lambda i: (
                sum(s[1] - s[0] for s in i["l1"] if s[2] == "STL_GMEM"),
                i.get("mem", {}).get("reqCount", 0),
            ),
        )
        s2_start = max(cyc_min, pick["startCyc"] - 250)
        s2_end = min(cyc_max, pick["retCyc"] + 450)
        spotlights.append(
            {
                "id": "peak_gmem_stall",
                "label": f"Peak GMEM Contention ({pick['activeCnt']}/32 Active)",
                "summary": (
                    f"High-occupancy warp concentrates {gmem_sectors:,} global memory requests "
                    f"({gmem_misses} L1 misses), triggering {warp_stall_totals['stallDepGmem']:,} GMEM stall cycles."
                ),
                "cycleStart": s2_start,
                "cycleEnd": s2_end,
                "highlightSeq": pick["seq"],
            }
        )

    kernel_cycles = spec.get("stage_cycles_override") or sim_cyc or lifetime
    total_sim_insn = spec.get("stage_insn_override") or sim_insn or active_slots

    return {
        "version": 1,
        "id": spec["id"],
        "title": spec["title"],
        "category": "sm90_xplace",
        "subtitle": spec["subtitle"],
        "description": spec["description"],
        "tags": spec["tags"],
        "spotlights": spotlights,
        "meta": {
            "workload": spec["workload"],
            "order": spec["order"],
            "caseType": spec["id"],
            "axes": "xy",
            "kernelName": spec["kernel_name"],
            "gridDim": spec["grid_dim"],
            "blockDim": spec["block_dim"],
            "cycleMin": cyc_min,
            "cycleMax": cyc_max,
            "kernelCycles": kernel_cycles,
            "simInsn": total_sim_insn,
            "preprocessUs": 0.0,
            "numNets": spec["num_nets"],
            "numPins": spec["num_pins"],
            "maxAbsErr": 0.0,
            "mismatches": 0,
        },
        "metrics": {
            "activeWarps": 1,
            "issuedWarpInsts": total_issued,
            "retiredInsts": total_issued,
            "flushedInsts": 0,
            "activeLaneSlots": active_slots,
            "inactiveLaneSlots": inactive_slots,
            "exitedLaneSlots": 0,
            "simtEfficiency": simt_eff,
            "warpLifetimeMin": lifetime,
            "warpLifetimeMedian": lifetime,
            "warpLifetimeMax": lifetime,
            "warpLifetimeSkewRatio": 1.0,
            "stallCyclesTotal": stall_total,
            "stallDepGmem": warp_stall_totals["stallDepGmem"],
            "stallDepSmem": warp_stall_totals["stallDepSmem"],
            "stallDepAlu": warp_stall_totals["stallDepAlu"],
            "stallDepSfu": warp_stall_totals["stallDepSfu"],
            "stallDepBarrier": warp_stall_totals["stallDepBarrier"],
            "stallDepOther": warp_stall_totals["stallDepOther"],
            "stallResPipe": warp_stall_totals["stallResPipe"],
            "stallResRf": 0,
            "stallNotSelected": warp_stall_totals["stallNotSelected"],
            "stallIbufEmpty": warp_stall_totals["stallIbufEmpty"],
            "ldstStallsTotal": 0,
            "ldstCoal": 0,
            "ldstBkConf": 0,
            "ldstMshr": 0,
            "ldstIcnt": 0,
            "gmemLoadInsts": gmem_load_insts,
            "gmemLoadSectors": gmem_sectors,
            "sectorsPerGmemLoad": (gmem_sectors / gmem_load_insts) if gmem_load_insts > 0 else 0.0,
            "gmemL1Hits": gmem_hits,
            "gmemL1Misses": gmem_misses,
            "gmemL1HitReserved": 0,
            "gmemL1HitRate": (gmem_hits / (gmem_hits + gmem_misses)) if (gmem_hits + gmem_misses) > 0 else 0.0,
            "depEdgeCount": dep_edge_count,
        },
        "warps": [warp_metric],
        "pcs": sorted(pc_stats.values(), key=lambda p: int(p["pc"], 16)),
        "stallEdges": stall_edges,
        "insts": insts_out,
        "memTxns": mem_txns_out,
    }


def build_sm90_web_bundles(arc_root: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.json")
    existing_catalog: List[Dict[str, Any]] = []
    if os.path.exists(index_path):
        existing_catalog = json.load(open(index_path, "r", encoding="utf-8")).get("traces", [])

    kept = [entry for entry in existing_catalog if entry.get("category") != "sm90_xplace"]
    new_entries: List[Dict[str, Any]] = []

    for spec in ARC_SPECS:
        bundle = convert_arc_trace(spec, arc_root)
        out_path = os.path.join(out_dir, f"{spec['id']}.viz.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, separators=(",", ":"))
        sz = os.path.getsize(out_path)
        new_entries.append(
            {
                "id": spec["id"],
                "title": bundle["title"],
                "category": bundle["category"],
                "subtitle": bundle["subtitle"],
                "tags": bundle["tags"],
                "url": f"./traces/{spec['id']}.viz.json",
                "kernelCycles": bundle["meta"]["kernelCycles"],
                "issuedWarpInsts": bundle["metrics"]["issuedWarpInsts"],
                "simtEfficiency": round(bundle["metrics"]["simtEfficiency"], 6),
                "activeWarps": bundle["metrics"]["activeWarps"],
                "sectorsPerGmemLoad": round(bundle["metrics"]["sectorsPerGmemLoad"], 3),
            }
        )
        print(
            f"SM90_BUNDLE_OK {spec['id']:28s} insts={len(bundle['insts']):4d} "
            f"deps={bundle['metrics']['depEdgeCount']:4d} memTxns={len(bundle['memTxns']):4d} "
            f"simt={bundle['metrics']['simtEfficiency']*100:5.1f}% "
            f"gmemStall={bundle['metrics']['stallDepGmem']:5d} bytes={sz:,}"
        )

    merged = kept + new_entries
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "traces": merged}, f, indent=2)
    print(f"Updated catalog -> {index_path} ({len(kept)} existing + {len(new_entries)} SM90 = {len(merged)} total)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert arc_hw SM90_H100 FlashGPU-Sim traces into Web UI VizBundle .viz.json files."
    )
    parser.add_argument(
        "--arc-root",
        default=DEFAULT_ARC_ROOT,
        help="Path to extracted arc_hw directory (default: /tmp/arc_hw/arc_hw)",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(REPO_ROOT, "web", "public", "traces"),
        help="Output directory for .viz.json bundles and index.json",
    )
    parser.add_argument(
        "--build-sm90-web",
        action="store_true",
        help="Convert all 7 curated SM90_H100 & hpwl_split traces and merge into index.json",
    )
    args = parser.parse_args()
    if args.build_sm90_web:
        build_sm90_web_bundles(args.arc_root, args.out_dir)
    else:
        parser.error("Pass --build-sm90-web to build the 7 SM90_H100/XPlace bundles.")


if __name__ == "__main__":
    main()
