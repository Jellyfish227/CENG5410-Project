#!/usr/bin/env python3
"""Convert FlashGPU-Sim pipeline trace (.tsv or .tsv.gz) + summary.json + manifest.json
into compact self-describing VizBundle JSON files for the interactive Web UI."""

import argparse
from collections import defaultdict
import gzip
import json
import os
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from trace_to_viz import (
    compute_global_warp_id,
    group_contiguous_stalls,
    load_manifest,
    map_pipe_stage,
    parse_kv_extra,
    parse_ptx_snippet,
)


CASE_METADATA: Dict[str, Dict[str, Any]] = {
    "tc_dep_chain_ilp": {
        "title": "TC1 · RAW Dependency Chain vs. 4-Way ILP",
        "category": "microbench",
        "subtitle": "1 warp (32 threads) · Serialized SFU/FP/ALU chain vs. overlapped ILP burst",
        "description": (
            "Demonstrates instruction-level serialization vs. pipelined overlap: Phase 1 executes "
            "dependent rsqrtf/sinf (X_SFU) -> fmaf (X_FP) -> integer ops (X_ALU), generating long "
            "STL_SFU & STL_ALU scoreboard stalls and dependency edges; Phase 2 issues 4 independent "
            "rsqrtf/fmaf chains concurrently."
        ),
        "tags": ["SFU", "RAW Chain", "4-Way ILP", "Microbench"],
    },
    "tc_mem_coalesced": {
        "title": "TC2 · Coalesced Global Memory (DRAM Miss vs. L1 Hit)",
        "category": "microbench",
        "subtitle": "2 warps (64 threads) · Pass 1 cold misses vs. Pass 2 L1D cache hits",
        "description": (
            "Demonstrates clean unit-stride 128B global memory loads (3.25 sectors/load across all "
            "loads including params) and contrasts cold DRAM fetch latency in Pass 1 against warm "
            "L1D hit resolution in Pass 2."
        ),
        "tags": ["Coalesced GMEM", "DRAM_MISS", "L1_HIT", "Microbench"],
    },
    "tc_mem_strided_gather": {
        "title": "TC3 · Uncoalesced Strided Gather (32 Sectors/Load)",
        "category": "microbench",
        "subtitle": "2 warps (64 threads) · 32B-strided gather causing COAL_STALL bursts",
        "description": (
            "Contrasts directly with TC2 using a 32-byte per-lane stride across 6 cold iterations. "
            "Each warp load explodes into 32 sector transactions, causing LDST coalescing stalls "
            "(MEM_COAL), 0 L1 hits across global loads, and long STL_GMEM waits."
        ),
        "tags": ["Uncoalesced", "MEM_COAL", "32 Sectors/Load", "Microbench"],
    },
    "tc_smem_bank_barrier": {
        "title": "TC4 · CTA Barrier Skew & 32-Way SMEM Bank Conflicts",
        "category": "microbench",
        "subtitle": "4 warps (128 threads) · Asymmetric __syncthreads() + 32-way bank conflicts",
        "description": (
            "Warps 0-2 arrive early at __syncthreads() and stall in DEP_BARRIER (STL_BAR) for ~1,720 "
            "cycles while Warp 3 executes a serial SFU loop. Phase 2 triggers 32-way shared-memory "
            "bank conflicts (MEM_BK + STL_SMEM) before Phase 3's conflict-free pass."
        ),
        "tags": ["DEP_BARRIER", "BK_CONF", "STL_SMEM", "Microbench"],
    },
    "micro_uniform": {
        "title": "HPWL · Micro Uniform (32 Nets × Deg 2)",
        "category": "eda_hpwl",
        "subtitle": "1 warp · Balanced control workload achieving 100.0% SIMT efficiency",
        "description": (
            "Controlled 1-warp baseline of DREAMPlace computeHPWL where all 32 lanes process equal "
            "degree-2 nets. All global loads run at full 32/32 occupancy (0xffffffff) with 0 "
            "inactive divergent slots."
        ),
        "tags": ["DREAMPlace", "100% SIMT", "Baseline", "1-Warp"],
    },
    "micro_skewed": {
        "title": "HPWL · Micro Skewed (31 × Deg 2 + Lane 31 × Deg 18)",
        "category": "eda_hpwl",
        "subtitle": "1 warp · Single hub net leaves 31 lanes masked (37.0% SIMT efficiency)",
        "description": (
            "Identical setup to Micro Uniform except thread 31 receives a degree-18 net. Lanes 0-30 "
            "exit iteration 2 and remain masked across 32 tail global loads (mask 0x80000000), "
            "separating SIMT tail loss from GMEM/ALU stalls."
        ),
        "tags": ["DREAMPlace", "Lane-31 Tail", "SIMT Divergence", "1-Warp"],
    },
    "balanced_512_orig": {
        "title": "HPWL · Balanced 512 Nets (Deg 3–5, Original)",
        "category": "eda_hpwl",
        "subtitle": "16 warps · 512 nets, 2,048 pins, mean deg 4.00 · 70.3% SIMT eff · 2,978 cyc",
        "description": (
            "512-net placement benchmark with tight degree spread (3-5). All 16 warps finish within "
            "2,297-2,793 cycles (1.22x skew ratio) with high SIMD coalescence and 2,978-cycle Kernel 1 makespan."
        ),
        "tags": ["DREAMPlace", "512 Nets", "Balanced", "16 Warps"],
    },
    "skewed_512_orig": {
        "title": "HPWL · Skewed 512 Nets (Deg 2–68, Original Order)",
        "category": "eda_hpwl",
        "subtitle": "16 warps · Same 512 nets & 2,048 pins · 29.1% SIMT eff · 10,598 cyc",
        "description": (
            "Holds net/pin/node counts fixed while scattering 16 hub nets (deg 16-68) across 8 warps. "
            "SIMT efficiency drops to 29.1% (122,128 inactive slots), issued warp insts jump 2.51x, "
            "and Kernel 1 slows 3.56x to 10,598 cycles."
        ),
        "tags": ["DREAMPlace", "512 Nets", "Heavy Skew", "Baseline"],
    },
    "skewed_512_grouped": {
        "title": "HPWL · Skewed 512 Nets (Degree-Grouped Order)",
        "category": "eda_hpwl",
        "subtitle": "16 warps · Reordered desc · 78.7% SIMT eff (-88.9% inactive slots) · 30.3 us prep",
        "description": (
            "Sorts the exact Skewed-512 netlist by descending degree so hubs pack into W00 and 13/16 "
            "warps reach 100% SIMT efficiency. Cuts issued insts by 63.0% and scheduler stalls by "
            "51.7% while isolating the remaining single-net tail in W00."
        ),
        "tags": ["DREAMPlace", "Degree-Grouped", "78.7% SIMT", "Optimization"],
    },
}


def open_text_auto(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def parse_trace_file_to_bundle(
    run_id: str,
    trace_path: str,
    summary_path: str,
    manifest_path: Optional[str] = None,
) -> Dict[str, Any]:
    with open(summary_path, "r") as f:
        summary = json.load(f)
    manifest = load_manifest(manifest_path) if manifest_path else {}

    meta_info = CASE_METADATA.get(run_id, {})
    workload = manifest.get("workload", run_id)
    order = manifest.get("order", "custom")
    block_dim_x = int(manifest.get("block_dim", 0))
    kernels = summary.get("kernels", [])
    if kernels and block_dim_x <= 0:
        block_dim_x = int(kernels[0].get("block_dim", [512])[0])
    if block_dim_x <= 0:
        block_dim_x = 512
    warps_per_cta = max(1, (block_dim_x + 31) // 32)

    # Map nets from manifest into per-warp lane arrays
    warp_deg_map: Dict[int, Dict[str, Any]] = {}
    if manifest.get("nets"):
        by_warp: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for n in manifest["nets"]:
            gw = int(n["global_warp_id"])
            by_warp[gw].append(
                (int(n["lane_id"]), int(n["degree"]), int(n["orig_net_id"]))
            )
        for gw, items in by_warp.items():
            lane_degs = [0] * 32
            lane_nets = [-1] * 32
            degs: List[int] = []
            for lane, deg, nid in items:
                if 0 <= lane < 32:
                    lane_degs[lane] = deg
                    lane_nets[lane] = nid
                degs.append(deg)
            warp_deg_map[gw] = {
                "min_deg": min(degs),
                "max_deg": max(degs),
                "mean_deg": sum(degs) / len(degs),
                "deg_spread": max(degs) - min(degs),
                "lane_degs": lane_degs,
                "lane_nets": lane_nets,
            }

    sm_warp_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for w in summary.get("warps", []):
        key = (int(w["sm_id"]), int(w["warp_id"]))
        gw = compute_global_warp_id(w, block_dim_x)
        sm_warp_meta[key] = {
            "global_warp_id": gw,
            "lcta": int(w.get("logical_cta_id", -1)),
            "cwarp": int(w.get("cta_warp_id", -1)),
            "dyn": int(w.get("dyn_warp_id", w["warp_id"])),
        }

    pc_meta_map: Dict[str, Dict[str, Any]] = {
        p["pc"].lower(): p for p in summary.get("pcs", [])
    }

    ifetch_windows: Dict[Tuple[int, int, str], List[int]] = defaultdict(list)
    insts: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    uid_to_key: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    mf_records: Dict[Tuple[int, int], Dict[str, Any]] = {}
    raw_mem_resps_without_mf: List[Tuple[int, Tuple[int, int, int], int, str]] = []

    def ensure_inst(sm: int, warp: int, seq: int) -> Dict[str, Any]:
        k = (sm, warp, seq)
        if k not in insts:
            insts[k] = {
                "sm": sm,
                "warp": warp,
                "seq": seq,
                "uid": 0,
                "pc": "0x0",
                "op": "OTHER",
                "space": "NONE",
                "latency": 1,
                "ptx": "",
                "src": "",
                "out_regs": "",
                "in_regs": "",
                "ifetch_cyc": None,
                "decode_cyc": None,
                "flush_cyc": None,
                "flush_reason": "",
                "issue_cyc": None,
                "pipe": "",
                "active_cnt": 32,
                "active_mask": "0xffffffff",
                "live_cnt": 32,
                "lcta": -1,
                "cwarp": -1,
                "oc_cyc": None,
                "exec_cyc": None,
                "exec_unit": "",
                "access_count": 0,
                "complete_cyc": None,
                "stalls": [],
                "ldst_stalls": [],
                "gmem_reqs": [],
                "gmem_probes": [],
                "gmem_resps": [],
                "dep_seqs": set(),
                "dep_colls": [],  # (reg, pseq, ptype)
            }
        return insts[k]

    with open_text_auto(trace_path) as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 12:
                continue
            ev, cyc_s, sm_s, warp_s, seq_s, uid_s, pc_s, a1, a2, a3, a4, extra = parts[:12]
            cyc = int(cyc_s)
            sm = int(sm_s)
            warp = int(warp_s)
            seq = int(seq_s)
            uid = int(uid_s)
            pc = pc_s.lower()

            if ev == "WARP_INIT":
                hw_cta, lcta, cwarp, dyn = int(a1), int(a2), int(a3), int(a4)
                gw = (lcta * warps_per_cta + cwarp) if (lcta >= 0 and cwarp >= 0) else dyn
                sm_warp_meta[(sm, warp)] = {
                    "global_warp_id": gw,
                    "lcta": lcta,
                    "cwarp": cwarp,
                    "dyn": dyn,
                    "hw_cta": hw_cta,
                }
            elif ev == "IFETCH":
                ifetch_windows[(sm, warp, pc)].append(cyc)
            elif ev == "DECODE":
                rec = ensure_inst(sm, warp, seq)
                rec["decode_cyc"] = cyc
                rec["pc"] = pc
                rec["op"] = a2
                rec["space"] = a3
                try:
                    rec["latency"] = max(1, int(a4))
                except ValueError:
                    rec["latency"] = 1
                kv = parse_kv_extra(extra)
                rec["out_regs"] = kv.get("out", "-")
                rec["in_regs"] = kv.get("in", "-")
                rec["src"] = kv.get("src", "")
                rec["ptx"] = kv.get("ptx", "")
                if not rec["ptx"] and pc in pc_meta_map:
                    rec["ptx"] = pc_meta_map[pc].get("ptx", "")
                cand = ifetch_windows.get((sm, warp, pc))
                if cand:
                    while cand and cand[0] < cyc - 200:
                        cand.pop(0)
                    if cand and cand[0] < cyc:
                        rec["ifetch_cyc"] = cand.pop(0)
            elif ev == "IBUF_FLUSH":
                if seq != 0:
                    rec = ensure_inst(sm, warp, seq)
                    rec["flush_cyc"] = cyc
                    rec["flush_reason"] = a2
                    if rec["pc"] == "0x0":
                        rec["pc"] = pc
            elif ev == "STALL":
                if seq == 0:
                    continue
                rec = ensure_inst(sm, warp, seq)
                if rec["pc"] == "0x0" and pc != "0x0":
                    rec["pc"] = pc
                if a1 == "DEP_BARRIER":
                    stg = "STL_BAR"
                elif a1 == "DEP_SCOREBOARD" and a2 == "MEM_GLOBAL":
                    stg = "STL_GMEM"
                elif a1 == "DEP_SCOREBOARD" and a2 == "MEM_SHARED":
                    stg = "STL_SMEM"
                elif a1 == "DEP_SCOREBOARD" and a2 == "SP_INT":
                    stg = "STL_ALU"
                elif a1 == "DEP_SCOREBOARD" and a2 == "SFU":
                    stg = "STL_SFU"
                elif a1 == "DEP_SCOREBOARD" and a2 == "TENSOR":
                    stg = "STL_TC"
                elif a1 == "DEP_SCOREBOARD":
                    stg = "STL_DEP"
                elif a1 == "RES_PIPE":
                    stg = "STL_PIPE"
                elif a1 == "RES_RF":
                    stg = "STL_RF"
                elif a1 == "NOT_SELECTED":
                    stg = "STL_NSEL"
                elif a1 == "IBUF_EMPTY":
                    stg = "STL_IBUF"
                else:
                    stg = f"STL_{a1[:6]}"
                det = f"{a1}:{a2}"
                if extra and extra != "-":
                    det += f" ({extra})"
                    for tok in extra.split(","):
                        m = re.match(r"^(r\d+):uid(\d+):seq(\d+):(.+)$", tok.strip())
                        if m:
                            reg, _, pseq_s, ptype = m.groups()
                            pseq = int(pseq_s)
                            if pseq > 0 and pseq != seq:
                                rec["dep_seqs"].add(pseq)
                                rec["dep_colls"].append((reg, pseq, ptype))
                rec["stalls"].append((cyc, stg, det))
            elif ev == "ISSUE":
                if seq == 0:
                    continue
                rec = ensure_inst(sm, warp, seq)
                rec["uid"] = uid
                rec["pc"] = pc
                rec["issue_cyc"] = cyc
                rec["pipe"] = a2
                try:
                    rec["active_cnt"] = int(a3)
                except ValueError:
                    rec["active_cnt"] = 32
                rec["active_mask"] = a4
                kv = parse_kv_extra(extra)
                try:
                    rec["live_cnt"] = int(kv.get("live", "32"))
                except ValueError:
                    rec["live_cnt"] = 32
                if "lcta" in kv and "cwarp" in kv:
                    rec["lcta"] = int(kv["lcta"])
                    rec["cwarp"] = int(kv["cwarp"])
                if "op" in kv and rec["op"] == "OTHER":
                    rec["op"] = kv["op"]
                if "space" in kv and rec["space"] == "NONE":
                    rec["space"] = kv["space"]
                if not rec["ptx"] and pc in pc_meta_map:
                    pm = pc_meta_map[pc]
                    rec["ptx"] = pm.get("ptx", "")
                    if not rec["src"] and pm.get("src_file"):
                        rec["src"] = f"{pm['src_file']}:{pm.get('src_line', 0)}"
                if uid > 0:
                    uid_to_key[(sm, uid)] = (sm, warp, seq)
            elif ev == "OC_READY":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    insts[key]["oc_cyc"] = cyc
            elif ev == "EXEC_START":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    rec = insts[key]
                    if rec["exec_cyc"] is None:
                        rec["exec_cyc"] = cyc
                    rec["exec_unit"] = a1
                    try:
                        rec["access_count"] = int(a2)
                    except ValueError:
                        pass
            elif ev == "LDST_STALL":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    stg_map = {
                        "COAL_STALL": "MEM_COAL",
                        "BK_CONF": "MEM_BK",
                        "MSHR_RC_FAIL": "MEM_MSHR",
                        "ICNT_RC_FAIL": "MEM_ICNT",
                        "WB_ICNT_RC_FAIL": "MEM_ICNT",
                        "DATA_PORT_STALL": "MEM_PORT",
                    }
                    stg = stg_map.get(a1, f"MEM_{a1[:6]}")
                    insts[key]["ldst_stalls"].append((cyc, stg, f"{a1} (rem={a2})"))
            elif ev == "GMEM_REQ":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    insts[key]["gmem_reqs"].append((cyc, a1, a2, a3, a4, extra))
                    try:
                        mf_uid = int(a1)
                    except ValueError:
                        mf_uid = 0
                    if mf_uid > 0:
                        kv = parse_kv_extra(extra)
                        mf_records[(sm, mf_uid)] = {
                            "mfUid": mf_uid,
                            "reqCyc": cyc,
                            "probeCyc": None,
                            "respCyc": None,
                            "key": key,
                            "pc": pc,
                            "addr": a2,
                            "size": int(a3) if a3.isdigit() else 32,
                            "status": (
                                "GMEM_BYP"
                                if a4 == "BYPASS_ICNT"
                                else ("DRAM_MISS" if a4 in ("MISS", "HIT_RESERVED") else "L1_HIT")
                            ),
                            "rawStatus": a4,
                            "laneMask": int(kv.get("lane", "0xffffffff"), 16)
                            if kv.get("lane", "").startswith("0x")
                            else 0xFFFFFFFF,
                            "secMask": kv.get("sec", "0x0"),
                        }
            elif ev == "GMEM_L1_PROBE":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    insts[key]["gmem_probes"].append((cyc, a1, a2, a3))
                try:
                    mf_uid = int(a1)
                except ValueError:
                    mf_uid = 0
                if (sm, mf_uid) in mf_records:
                    mf_rec = mf_records[(sm, mf_uid)]
                    mf_rec["probeCyc"] = cyc
                    if a3 == "HIT":
                        mf_rec["status"] = "L1_HIT"
                    elif a3 == "HIT_RESERVED":
                        mf_rec["status"] = "HIT_RESERVED"
                    elif a3 == "MISS":
                        mf_rec["status"] = "DRAM_MISS"
                    mf_rec["rawStatus"] = a3
            elif ev == "GMEM_RESP":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    insts[key]["gmem_resps"].append((cyc, a1, a2, a3, a4))
                try:
                    mf_uid = int(a1)
                except ValueError:
                    mf_uid = 0
                if mf_uid > 0 and (sm, mf_uid) in mf_records:
                    mf_records[(sm, mf_uid)]["respCyc"] = cyc
                elif key:
                    raw_mem_resps_without_mf.append((sm, key, cyc, a4))
            elif ev == "COMPLETE":
                key = uid_to_key.get((sm, uid)) if uid > 0 else (sm, warp, seq)
                if key and key in insts:
                    insts[key]["complete_cyc"] = cyc

    prepared: List[Dict[str, Any]] = []
    for key, rec in insts.items():
        if rec["decode_cyc"] is None and rec["issue_cyc"] is None:
            continue
        if rec["issue_cyc"] is None and rec["flush_cyc"] is None:
            continue

        sm, warp = rec["sm"], rec["warp"]
        wm = sm_warp_meta.get((sm, warp), {})
        if rec["lcta"] >= 0 and rec["cwarp"] >= 0:
            gw = rec["lcta"] * warps_per_cta + rec["cwarp"]
        else:
            gw = wm.get("global_warp_id", warp)
        rec["global_warp"] = gw

        if rec["issue_cyc"] is None and rec["flush_cyc"] is not None:
            s_cyc = rec["ifetch_cyc"] if rec["ifetch_cyc"] is not None else rec["decode_cyc"]
            if s_cyc is None:
                s_cyc = rec["flush_cyc"]
            f_cyc = max(s_cyc + 1, rec["flush_cyc"])
            d_cyc = rec["decode_cyc"] if rec["decode_cyc"] is not None else s_cyc
            l0: List[List[Any]] = []
            if rec["ifetch_cyc"] is not None and rec["ifetch_cyc"] < d_cyc:
                l0.append([rec["ifetch_cyc"], d_cyc, "F"])
                l0.append([d_cyc, f_cyc, "D"])
            else:
                l0.append([s_cyc, f_cyc, "D"])
            l1 = [
                [st_s, st_e, st_name, st_det]
                for st_s, st_e, st_name, st_det in group_contiguous_stalls(rec["stalls"], d_cyc, f_cyc)
            ]
            rec.update(
                {
                    "start_cyc": s_cyc,
                    "ret_cyc": f_cyc,
                    "flushed": True,
                    "l0": l0,
                    "l1": l1,
                    "l2": [],
                    "l3": [],
                    "exec_stage_cyc": None,
                }
            )
            prepared.append(rec)
            continue

        issue_cyc = rec["issue_cyc"]
        decode_cyc = rec["decode_cyc"] if rec["decode_cyc"] is not None else issue_cyc
        start_cyc = (
            rec["ifetch_cyc"]
            if (rec["ifetch_cyc"] is not None and rec["ifetch_cyc"] < decode_cyc)
            else decode_cyc
        )
        if start_cyc > issue_cyc:
            start_cyc = issue_cyc

        oc_cyc = rec["oc_cyc"]
        exec_cyc = rec["exec_cyc"]
        if exec_cyc is None:
            exec_cyc = oc_cyc if (oc_cyc is not None and oc_cyc > issue_cyc) else (issue_cyc + 1)
        if exec_cyc < issue_cyc:
            exec_cyc = issue_cyc

        max_resp_cyc = max((r[0] for r in rec["gmem_resps"]), default=0)
        max_req_cyc = max((r[0] for r in rec["gmem_reqs"]), default=0)
        max_ldst_stl = max((s[0] for s in rec["ldst_stalls"]), default=0)
        comp_cyc = rec["complete_cyc"]
        if comp_cyc is None:
            comp_cyc = max(exec_cyc + rec["latency"], max_resp_cyc, max_req_cyc, max_ldst_stl)
        if comp_cyc <= exec_cyc:
            comp_cyc = max(exec_cyc + 1, max_resp_cyc + 1, max_ldst_stl + 1)
        ret_cyc = max(comp_cyc + 1, max_resp_cyc + 1, max_ldst_stl + 1)

        l0 = []
        cur = start_cyc
        if rec["ifetch_cyc"] is not None and rec["ifetch_cyc"] < decode_cyc:
            l0.append([rec["ifetch_cyc"], decode_cyc, "F"])
            cur = decode_cyc
        if issue_cyc > cur:
            d_end = min(issue_cyc, cur + 1)
            l0.append([cur, d_end, "D"])
            if d_end < issue_cyc:
                l0.append([d_end, issue_cyc, "SCH"])
            cur = issue_cyc
        if exec_cyc > cur:
            if oc_cyc is not None and cur < oc_cyc < exec_cyc:
                l0.append([cur, oc_cyc, "IS"])
                l0.append([oc_cyc, exec_cyc, "OC"])
            else:
                l0.append([cur, exec_cyc, "IS"])
            cur = exec_cyc

        x_stage = map_pipe_stage(rec["pipe"], rec["exec_unit"], rec["op"])
        x_end = max(cur + 1, comp_cyc)
        if x_end >= ret_cyc:
            ret_cyc = x_end + 1
        l0.append([cur, x_end, x_stage])
        l0.append([x_end, ret_cyc, "WB"])

        l1 = []
        l1_cursor = start_cyc
        for st_s, st_e, st_name, st_det in group_contiguous_stalls(
            rec["stalls"], decode_cyc, issue_cyc
        ):
            if st_s >= l1_cursor and st_e > st_s:
                l1.append([st_s, st_e, st_name, st_det])
                l1_cursor = st_e
        for st_s, st_e, st_name, st_det in group_contiguous_stalls(
            rec["ldst_stalls"], max(l1_cursor, cur), ret_cyc
        ):
            if st_s >= l1_cursor and st_e > st_s:
                l1.append([st_s, st_e, st_name, st_det])
                l1_cursor = st_e

        l2: List[List[Any]] = []
        mem_info: Optional[Dict[str, int]] = None
        if rec["gmem_reqs"]:
            req_min = max(cur, min(r[0] for r in rec["gmem_reqs"]))
            probe_min = min((p[0] for p in rec["gmem_probes"]), default=None)
            resp_max = max((r[0] for r in rec["gmem_resps"]), default=comp_cyc - 1)
            mem_end = min(ret_cyc, max(req_min + 1, resp_max + 1, comp_cyc))
            statuses = [r[4] for r in rec["gmem_reqs"]]
            pstatuses = [p[3] for p in rec["gmem_probes"]]
            n_hit = sum(1 for x in (statuses + pstatuses) if x == "HIT")
            n_miss = sum(1 for x in (statuses + pstatuses) if x == "MISS")
            n_hres = sum(1 for x in (statuses + pstatuses) if x == "HIT_RESERVED")
            n_byp = sum(1 for x in statuses if x == "BYPASS_ICNT")
            addrs = ",".join(dict.fromkeys(r[2] for r in rec["gmem_reqs"][:4]))
            mem_det = f"reqs={len(rec['gmem_reqs'])} hit={n_hit} miss={n_miss} hres={n_hres} byp={n_byp} addrs={addrs}"
            if n_byp > 0 and n_hit == 0 and n_miss == 0:
                l2.append([req_min, mem_end, "GMEM_BYP", mem_det])
            elif probe_min is not None and req_min < probe_min < mem_end:
                l2.append([req_min, probe_min, "L1_LATQ", mem_det])
                post_stg = "DRAM_MISS" if (n_miss > 0 or n_hres > 0) else "L1_HIT"
                l2.append([probe_min, mem_end, post_stg, mem_det])
            else:
                stg = "DRAM_MISS" if (n_miss > 0 or n_hres > 0) else "L1_HIT"
                l2.append([req_min, mem_end, stg, mem_det])
            mem_info = {
                "reqCount": len(rec["gmem_reqs"]),
                "hits": n_hit,
                "misses": n_miss,
                "hitReserved": n_hres,
                "bypass": n_byp,
                "sectors": max(rec["access_count"], len(rec["gmem_reqs"])),
            }

        l3 = [[issue_cyc, x_end, rec["active_cnt"]]]

        rec.update(
            {
                "start_cyc": start_cyc,
                "ret_cyc": ret_cyc,
                "flushed": False,
                "l0": l0,
                "l1": l1,
                "l2": l2,
                "l3": l3,
                "mem": mem_info,
                "exec_stage_cyc": cur,
            }
        )
        prepared.append(rec)

    prepared.sort(key=lambda r: (r["start_cyc"], r["sm"], r["warp"], r["seq"]))
    seq_to_kid: Dict[Tuple[int, int, int], int] = {}
    for kid, rec in enumerate(prepared):
        seq_to_kid[(rec["sm"], rec["warp"], rec["seq"])] = kid
        rec["kid"] = kid

    # Def-use fallback inside each (sm, warp)
    last_writer: Dict[Tuple[int, int, str], int] = {}
    for rec in prepared:
        if rec["flushed"]:
            continue
        sm, warp = rec["sm"], rec["warp"]
        if rec["in_regs"] and rec["in_regs"] != "-":
            for reg in rec["in_regs"].split(","):
                reg = reg.strip()
                if not reg:
                    continue
                pseq = last_writer.get((sm, warp, reg))
                if pseq is not None and pseq != rec["seq"]:
                    rec["dep_seqs"].add(pseq)
        if rec["out_regs"] and rec["out_regs"] != "-":
            for reg in rec["out_regs"].split(","):
                reg = reg.strip()
                if reg:
                    last_writer[(sm, warp, reg)] = rec["seq"]

    # Map fallback resp cycles onto mf_records that came back via LDST_WB (mf_uid=0)
    resps_by_key: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    for _, key, cyc, _ in raw_mem_resps_without_mf:
        resps_by_key[key].append(cyc)

    mem_txns: List[Dict[str, Any]] = []
    dep_edge_count = 0
    inst_out: List[Dict[str, Any]] = []

    for rec in prepared:
        sm, warp = rec["sm"], rec["warp"]
        dep_kids: List[int] = []
        for pseq in sorted(rec["dep_seqs"]):
            pkid = seq_to_kid.get((sm, warp, pseq))
            if pkid is not None and pkid < rec["kid"]:
                dep_kids.append(pkid)
        if not rec["flushed"]:
            dep_edge_count += len(dep_kids)

        # Unique colliding registers with resolved prodKid
        seen_coll = set()
        dep_regs = []
        for reg, pseq, ptype in rec["dep_colls"]:
            pkid = seq_to_kid.get((sm, warp, pseq))
            if pkid is not None and pkid < rec["kid"] and (reg, pkid) not in seen_coll:
                seen_coll.add((reg, pkid))
                dep_regs.append({"reg": reg, "prodKid": pkid, "prodType": ptype})

        try:
            mask_int = int(rec["active_mask"], 16) & 0xFFFFFFFF
        except ValueError:
            mask_int = 0xFFFFFFFF

        item: Dict[str, Any] = {
            "kid": rec["kid"],
            "seq": rec["seq"],
            "uid": rec["uid"],
            "sm": rec["sm"],
            "hwWarp": rec["warp"],
            "gw": rec["global_warp"],
            "pc": rec["pc"],
            "op": rec["op"],
            "space": rec["space"],
            "pipe": rec["pipe"],
            "execUnit": rec["exec_unit"],
            "ptx": rec["ptx"],
            "src": rec["src"],
            "outRegs": rec["out_regs"],
            "inRegs": rec["in_regs"],
            "activeCnt": rec["active_cnt"],
            "activeMask": mask_int,
            "liveCnt": rec["live_cnt"],
            "flushed": rec["flushed"],
            "startCyc": rec["start_cyc"],
            "decodeCyc": rec["decode_cyc"],
            "issueCyc": rec["issue_cyc"],
            "ocCyc": rec["oc_cyc"],
            "execCyc": rec["exec_cyc"],
            "completeCyc": rec["complete_cyc"],
            "retCyc": rec["ret_cyc"],
            "l0": rec["l0"],
            "l1": rec["l1"],
            "l2": rec["l2"],
            "l3": rec["l3"],
            "deps": dep_kids,
            "depRegs": dep_regs,
        }
        if rec.get("mem") is not None:
            item["mem"] = rec["mem"]
        inst_out.append(item)

    # Assemble memTxns sorted by reqCyc
    key_last_comp: Dict[Tuple[int, int, int], int] = {
        (r["sm"], r["warp"], r["seq"]): r["ret_cyc"] - 1 for r in prepared
    }
    for txn_id, (_, mfr) in enumerate(sorted(mf_records.items(), key=lambda kv: (kv[1]["reqCyc"], kv[1]["mfUid"]))):
        key = mfr["key"]
        inst_obj = insts.get(key)
        if not inst_obj or "kid" not in inst_obj:
            continue
        resp_cyc = mfr["respCyc"]
        if resp_cyc is None:
            # Check GMEM_RESP with mf_uid=0 on the same instruction
            key_resps = resps_by_key.get(key)
            if key_resps:
                resp_cyc = max(key_resps)
            elif inst_obj.get("complete_cyc") is not None:
                resp_cyc = inst_obj["complete_cyc"]
            else:
                resp_cyc = key_last_comp.get(key, mfr["reqCyc"] + 1)
        if resp_cyc < mfr["reqCyc"]:
            resp_cyc = mfr["reqCyc"] + 1
        mem_txns.append(
            {
                "id": txn_id,
                "mfUid": mfr["mfUid"],
                "reqCyc": mfr["reqCyc"],
                "probeCyc": mfr["probeCyc"],
                "respCyc": resp_cyc,
                "latency": resp_cyc - mfr["reqCyc"],
                "gw": inst_obj["global_warp"],
                "kid": inst_obj["kid"],
                "seq": inst_obj["seq"],
                "pc": mfr["pc"],
                "addr": mfr["addr"],
                "size": mfr["size"],
                "status": mfr["status"],
                "laneMask": mfr["laneMask"],
                "secMask": mfr["secMask"],
            }
        )
    mem_txns.sort(key=lambda t: (t["reqCyc"], t["id"]))
    for idx, t in enumerate(mem_txns):
        t["id"] = idx

    # Build warp metrics
    warp_rows = summary.get("warps", [])
    warps_out: List[Dict[str, Any]] = []
    for w in warp_rows:
        gw = compute_global_warp_id(w, block_dim_x)
        w_issued = int(w["issued_insts"])
        w_act = int(w["active_lane_slots_issued"])
        wd = warp_deg_map.get(gw, {})
        warps_out.append(
            {
                "gw": gw,
                "sm": int(w["sm_id"]),
                "hwWarp": int(w["warp_id"]),
                "lcta": int(w["logical_cta_id"]),
                "cwarp": int(w["cta_warp_id"]),
                "firstCycle": int(w["first_cycle"]),
                "lastCycle": int(w["last_cycle"]),
                "lifetimeCycles": int(w["lifetime_cycles"]),
                "issuedInsts": w_issued,
                "activeLaneSlots": w_act,
                "inactiveLaneSlots": int(w["inactive_lane_slots_issued"]),
                "exitedLaneSlots": int(w["exited_lane_slots_issued"]),
                "simtEfficiency": (w_act / (32.0 * w_issued)) if w_issued > 0 else 0.0,
                "stallDepGmem": int(w["stall_dep_gmem_cycles"]),
                "stallDepSmem": int(w["stall_dep_shared_cycles"]),
                "stallDepAlu": int(w["stall_dep_alu_cycles"]),
                "stallDepSfu": int(w["stall_dep_sfu_cycles"]),
                "stallDepBarrier": int(w["stall_dep_barrier_cycles"]),
                "stallDepOther": int(w["stall_dep_other_cycles"]),
                "stallResPipe": int(w["stall_res_pipe_cycles"]),
                "stallResRf": int(w["stall_res_rf_cycles"]),
                "stallNotSelected": int(w["stall_not_selected_cycles"]),
                "stallIbufEmpty": int(w["stall_ibuf_empty_cycles"]),
                "ldstCoal": int(w["ldst_coal_stall_cycles"]),
                "ldstBkConf": int(w["ldst_bk_conf_cycles"]),
                "ldstMshr": int(w["ldst_mshr_stall_cycles"]),
                "ldstIcnt": int(w["ldst_icnt_stall_cycles"]),
                "gmemLoadInsts": int(w["gmem_load_insts"]),
                "gmemLoadSectors": int(w["gmem_load_sectors"]),
                "gmemL1Hits": int(w["gmem_l1_hits"]),
                "gmemL1Misses": int(w["gmem_l1_misses"]),
                "gmemL1HitReserved": int(w["gmem_l1_hit_reserved"]),
                "minDeg": wd.get("min_deg"),
                "maxDeg": wd.get("max_deg"),
                "meanDeg": round(wd["mean_deg"], 2) if "mean_deg" in wd else None,
                "degSpread": wd.get("deg_spread"),
                "laneDegrees": wd.get("lane_degs"),
                "laneOrigNetIds": wd.get("lane_nets"),
            }
        )

    # Aggregate metrics
    lifetimes = [w["lifetimeCycles"] for w in warps_out if w["issuedInsts"] > 0]
    total_issued = sum(w["issuedInsts"] for w in warps_out)
    total_act = sum(w["activeLaneSlots"] for w in warps_out)
    total_inact = sum(w["inactiveLaneSlots"] for w in warps_out)
    total_exit = sum(w["exitedLaneSlots"] for w in warps_out)
    total_cap = total_issued * 32

    s_gmem = sum(w["stallDepGmem"] for w in warps_out)
    s_smem = sum(w["stallDepSmem"] for w in warps_out)
    s_alu = sum(w["stallDepAlu"] for w in warps_out)
    s_sfu = sum(w["stallDepSfu"] for w in warps_out)
    s_bar = sum(w["stallDepBarrier"] for w in warps_out)
    s_oth = sum(w["stallDepOther"] for w in warps_out)
    s_rpipe = sum(w["stallResPipe"] for w in warps_out)
    s_rrf = sum(w["stallResRf"] for w in warps_out)
    s_nsel = sum(w["stallNotSelected"] for w in warps_out)
    s_ibuf = sum(w["stallIbufEmpty"] for w in warps_out)
    l_coal = sum(w["ldstCoal"] for w in warps_out)
    l_bk = sum(w["ldstBkConf"] for w in warps_out)
    l_mshr = sum(w["ldstMshr"] for w in warps_out)
    l_icnt = sum(w["ldstIcnt"] for w in warps_out)
    g_loads = sum(w["gmemLoadInsts"] for w in warps_out)
    g_secs = sum(w["gmemLoadSectors"] for w in warps_out)
    g_hits = sum(w["gmemL1Hits"] for w in warps_out)
    g_miss = sum(w["gmemL1Misses"] for w in warps_out)
    g_hres = sum(w["gmemL1HitReserved"] for w in warps_out)
    g_probes = g_hits + g_miss + g_hres

    cyc_min = min((i["startCyc"] for i in inst_out), default=0)
    cyc_max = max((i["retCyc"] for i in inst_out), default=cyc_min + 100)
    k0 = kernels[0] if kernels else {}

    pcs_out = [
        {
            "pc": p["pc"].lower(),
            "op": p["op"],
            "space": p["space"],
            "srcFile": p.get("src_file", ""),
            "srcLine": int(p.get("src_line", 0)),
            "ptx": p.get("ptx", ""),
            "issueCount": int(p["issue_count"]),
            "activeLanesSum": int(p["active_lanes_sum"]),
            "inactiveLanesSum": int(p["inactive_lanes_sum"]),
            "stallDepGmem": int(p["stall_dep_gmem_cycles"]),
            "stallDepAlu": int(p["stall_dep_alu_cycles"]),
            "stallDepOther": int(p["stall_dep_other_cycles"]),
            "stallRes": int(p["stall_res_cycles"]),
            "stallNotSelected": int(p["stall_not_selected_cycles"]),
            "ldstStall": int(p["ldst_stall_cycles"]),
            "gmemLoadSectors": int(p["gmem_load_sectors"]),
            "gmemL1Hits": int(p["gmem_l1_hits"]),
            "gmemL1Misses": int(p["gmem_l1_misses"]),
            "gmemL1HitReserved": int(p["gmem_l1_hit_reserved"]),
            "execLatencySum": int(p["exec_latency_sum"]),
            "completedCount": int(p["completed_count"]),
        }
        for p in summary.get("pcs", [])
    ]

    edges_out = [
        {
            "producerPc": e["producer_pc"].lower(),
            "consumerPc": e["consumer_pc"].lower(),
            "producerType": e["producer_type"],
            "stallCycles": int(e["stall_cycles"]),
        }
        for e in summary.get("stall_edges", [])
    ]

    spotlights = build_spotlights(run_id, cyc_min, cyc_max, inst_out, warps_out)
    run_folder = os.path.basename(os.path.dirname(os.path.abspath(trace_path)))

    return {
        "version": 1,
        "id": run_id,
        "title": meta_info.get("title", run_id),
        "category": meta_info.get("category", "custom"),
        "subtitle": meta_info.get(
            "subtitle",
            f"{len(warps_out)} warps · {len(inst_out)} insts · {int(k0.get('kernel_cycles', cyc_max - cyc_min))} cycles",
        ),
        "description": meta_info.get("description", f"FlashGPU-Sim trace for {workload}."),
        "tags": meta_info.get("tags", ["FlashGPU-Sim"]),
        "pprofCmds": {
            "warpSlots": f"go tool pprof -http=:8080 traces/{run_folder}/viz/pprof_warp_slots.pb.gz",
            "stallAttribution": f"go tool pprof -http=:8080 traces/{run_folder}/viz/pprof_stall_attribution.pb.gz",
        },
        "spotlights": spotlights,
        "meta": {
            "workload": workload,
            "order": order,
            "caseType": manifest.get("case_type", workload),
            "axes": manifest.get("axes", "n/a"),
            "kernelName": k0.get("name", "kernel"),
            "gridDim": k0.get("grid_dim", [1, 1, 1]),
            "blockDim": k0.get("block_dim", [block_dim_x, 1, 1]),
            "cycleMin": cyc_min,
            "cycleMax": cyc_max,
            "kernelCycles": int(k0.get("kernel_cycles", cyc_max - cyc_min)),
            "simInsn": int(k0.get("sim_insn", 0)),
            "preprocessUs": float(manifest.get("preprocess_us", 0.0)),
            "numNets": int(manifest.get("num_nets", 0)),
            "numPins": int(manifest.get("num_pins", 0)),
            "maxAbsErr": float(manifest.get("max_abs_err", 0.0)),
            "mismatches": int(manifest.get("mismatches", 0)),
        },
        "metrics": {
            "activeWarps": len(lifetimes),
            "issuedWarpInsts": total_issued,
            "retiredInsts": sum(1 for i in inst_out if not i["flushed"]),
            "flushedInsts": sum(1 for i in inst_out if i["flushed"]),
            "activeLaneSlots": total_act,
            "inactiveLaneSlots": total_inact,
            "exitedLaneSlots": total_exit,
            "simtEfficiency": (total_act / total_cap) if total_cap > 0 else 0.0,
            "warpLifetimeMin": min(lifetimes) if lifetimes else 0,
            "warpLifetimeMedian": statistics.median(lifetimes) if lifetimes else 0,
            "warpLifetimeMax": max(lifetimes) if lifetimes else 0,
            "warpLifetimeSkewRatio": (
                (max(lifetimes) / min(lifetimes)) if (lifetimes and min(lifetimes) > 0) else 0.0
            ),
            "stallCyclesTotal": s_gmem + s_smem + s_alu + s_sfu + s_bar + s_oth + s_rpipe + s_rrf + s_nsel + s_ibuf,
            "stallDepGmem": s_gmem,
            "stallDepSmem": s_smem,
            "stallDepAlu": s_alu,
            "stallDepSfu": s_sfu,
            "stallDepBarrier": s_bar,
            "stallDepOther": s_oth,
            "stallResPipe": s_rpipe,
            "stallResRf": s_rrf,
            "stallNotSelected": s_nsel,
            "stallIbufEmpty": s_ibuf,
            "ldstStallsTotal": l_coal + l_bk + l_mshr + l_icnt,
            "ldstCoal": l_coal,
            "ldstBkConf": l_bk,
            "ldstMshr": l_mshr,
            "ldstIcnt": l_icnt,
            "gmemLoadInsts": g_loads,
            "gmemLoadSectors": g_secs,
            "sectorsPerGmemLoad": (g_secs / g_loads) if g_loads > 0 else 0.0,
            "gmemL1Hits": g_hits,
            "gmemL1Misses": g_miss,
            "gmemL1HitReserved": g_hres,
            "gmemL1HitRate": (g_hits / g_probes) if g_probes > 0 else 0.0,
            "depEdgeCount": dep_edge_count,
        },
        "warps": warps_out,
        "pcs": pcs_out,
        "stallEdges": edges_out,
        "insts": inst_out,
        "memTxns": mem_txns,
    }


def clamp_window(s: int, e: int, cyc_min: int, cyc_max: int) -> Tuple[int, int]:
    s2 = max(cyc_min, min(s, cyc_max - 20))
    e2 = min(cyc_max, max(e, s2 + 80))
    return s2, e2


def build_spotlights(
    run_id: str,
    cyc_min: int,
    cyc_max: int,
    insts: List[Dict[str, Any]],
    warps: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    spots: List[Dict[str, Any]] = []
    if not insts:
        return spots

    if run_id == "tc_dep_chain_ilp":
        sfu_insts = [i for i in insts if any(s[2] == "X_SFU" for s in i["l0"])]
        if sfu_insts:
            first_sfu = sfu_insts[0]
            s1, e1 = clamp_window(first_sfu["startCyc"] - 20, first_sfu["retCyc"] + 280, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "serial_chain",
                    "label": "Serialized SFU -> FP -> ALU Chain",
                    "summary": "Dependent rsqrtf/sinf (100-cycle X_SFU) blocks downstream fmaf with STL_SFU stalls.",
                    "cycleStart": s1,
                    "cycleEnd": e1,
                    "highlightSeq": first_sfu["seq"],
                }
            )
            last_sfu = sfu_insts[-4] if len(sfu_insts) >= 4 else sfu_insts[-1]
            s2, e2 = clamp_window(last_sfu["startCyc"] - 40, cyc_max, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "ilp_burst",
                    "label": "4-Way Independent ILP Burst",
                    "summary": "Four independent rsqrtf accumulators issue back-to-back into X_SFU before writeback.",
                    "cycleStart": s2,
                    "cycleEnd": e2,
                    "highlightSeq": last_sfu["seq"],
                }
            )
    elif run_id == "tc_mem_coalesced":
        gmem_lds = [i for i in insts if i["op"] == "LD" and i["space"] == "GLOBAL"]
        misses = [i for i in gmem_lds if any(s[2] == "DRAM_MISS" for s in i["l2"])]
        hits = [i for i in gmem_lds if any(s[2] == "L1_HIT" for s in i["l2"])]
        if misses:
            m0 = misses[0]
            s1, e1 = clamp_window(m0["startCyc"] - 30, m0["retCyc"] + 80, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "cold_miss",
                    "label": "Pass 1: Cold DRAM Miss",
                    "summary": "First coalesced unit-stride wave traverses L1_LATQ then fetches from DRAM.",
                    "cycleStart": s1,
                    "cycleEnd": e1,
                    "highlightSeq": m0["seq"],
                }
            )
        if hits:
            h0 = hits[0]
            s2, e2 = clamp_window(h0["startCyc"] - 30, h0["retCyc"] + 80, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "warm_hit",
                    "label": "Pass 2: Warm L1D Hit",
                    "summary": "Pass 2 re-reads identical cache lines cleanly via L1_LATQ -> L1_HIT in ~22 cycles.",
                    "cycleStart": s2,
                    "cycleEnd": e2,
                    "highlightSeq": h0["seq"],
                }
            )
    elif run_id == "tc_mem_strided_gather":
        coal_insts = [i for i in insts if any(s[2] == "MEM_COAL" for s in i["l1"])]
        if coal_insts:
            c0 = coal_insts[0]
            s1, e1 = clamp_window(c0["startCyc"] - 30, c0["retCyc"] + 90, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "coal_burst",
                    "label": "32-Sector COAL_STALL Burst",
                    "summary": "Uncoalesced 32B-strided load splits into 32 sectors and stalls LDST in MEM_COAL.",
                    "cycleStart": s1,
                    "cycleEnd": e1,
                    "highlightSeq": c0["seq"],
                }
            )
            c_last = coal_insts[-1]
            s2, e2 = clamp_window(c_last["startCyc"] - 40, c_last["retCyc"] + 80, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "gmem_chain",
                    "label": "Late Gather + GMEM Wait",
                    "summary": "Consumer FMA blocks in STL_GMEM until all 32 cold DRAM sectors return.",
                    "cycleStart": s2,
                    "cycleEnd": e2,
                    "highlightSeq": c_last["seq"],
                }
            )
    elif run_id == "tc_smem_bank_barrier":
        bar_insts = [i for i in insts if any(s[2] == "STL_BAR" for s in i["l1"])]
        bk_insts = [i for i in insts if any(s[2] == "MEM_BK" for s in i["l1"])]
        if bar_insts:
            b0 = max(bar_insts, key=lambda x: sum(s[1] - s[0] for s in x["l1"] if s[2] == "STL_BAR"))
            s1, e1 = clamp_window(b0["startCyc"] - 40, b0["retCyc"] + 80, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "barrier_wait",
                    "label": "Asymmetric __syncthreads() Wait",
                    "summary": "Warps 0-2 block in STL_BAR waiting ~1,720 cycles while Warp 3 completes SFU work.",
                    "cycleStart": s1,
                    "cycleEnd": e1,
                    "highlightSeq": b0["seq"],
                }
            )
        if bk_insts:
            k_post = [i for i in bk_insts if i["startCyc"] > (bar_insts[0]["retCyc"] if bar_insts else cyc_min)]
            pick = k_post[0] if k_post else bk_insts[0]
            s2, e2 = clamp_window(pick["startCyc"] - 30, pick["retCyc"] + 160, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "bank_conf",
                    "label": "32-Way Shared Bank Conflicts",
                    "summary": "Stride-32 shared loads trigger MEM_BK stalls and STL_SMEM scoreboard dependencies.",
                    "cycleStart": s2,
                    "cycleEnd": e2,
                    "highlightSeq": pick["seq"],
                }
            )
    elif run_id == "micro_uniform":
        glds = [i for i in insts if i["op"] == "LD" and i["space"] == "GLOBAL"]
        if glds:
            g0 = glds[len(glds) // 2]
            s1, e1 = clamp_window(g0["startCyc"] - 40, g0["retCyc"] + 120, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "full_warp",
                    "label": "Full 32/32 Coalesced Pin Loop",
                    "summary": "All 32 lanes execute active (0xffffffff) with 0 divergence; stalls come only from GMEM.",
                    "cycleStart": s1,
                    "cycleEnd": e1,
                    "highlightSeq": g0["seq"],
                }
            )
    elif run_id == "micro_skewed":
        tails = [i for i in insts if i["activeCnt"] == 1 and i["op"] == "LD" and i["space"] == "GLOBAL"]
        fulls = [i for i in insts if i["activeCnt"] == 32 and i["op"] == "LD" and i["space"] == "GLOBAL"]
        if fulls:
            f0 = fulls[-1]
            s1, e1 = clamp_window(f0["startCyc"] - 40, f0["retCyc"] + 260, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "div_split",
                    "label": "Prologue -> Lane-31 Divergence Split",
                    "summary": "Lanes 0-30 finish after degree 2 while Lane 31 enters the serialized deg-18 tail.",
                    "cycleStart": s1,
                    "cycleEnd": e1,
                    "highlightSeq": f0["seq"],
                }
            )
        if tails:
            t0 = tails[len(tails) // 2]
            s2, e2 = clamp_window(t0["startCyc"] - 40, t0["retCyc"] + 140, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "tail_1_32",
                    "label": "1/32 Lane-31 Tail Execution",
                    "summary": "Red Lane-3 (LANES_1_TAIL) shows 31 masked lanes (mask 0x80000000) across global loads.",
                    "cycleStart": s2,
                    "cycleEnd": e2,
                    "highlightSeq": t0["seq"],
                }
            )
    else:
        # 16-warp workloads (balanced_512_orig, skewed_512_orig, skewed_512_grouped)
        s1, e1 = clamp_window(cyc_min, cyc_min + 1200, cyc_min, cyc_max)
        spots.append(
            {
                "id": "early_wave",
                "label": "All-16-Warp Issue Window",
                "summary": "Opening cycles showing round-robin warp scheduling and global coordinate fetch latency.",
                "cycleStart": s1,
                "cycleEnd": e1,
            }
        )
        max_w = max(warps, key=lambda w: w["lifetimeCycles"], default=None)
        if max_w and (cyc_max - cyc_min) > 2500:
            s2, e2 = clamp_window(cyc_max - 1500, cyc_max, cyc_min, cyc_max)
            spots.append(
                {
                    "id": "tail_phase",
                    "label": f"Tail Straggler Phase (W{max_w['gw']:02d})",
                    "summary": (
                        f"Final 1,500 cycles showing longest warp W{max_w['gw']:02d} "
                        f"({max_w['lifetimeCycles']} cycles, eff {max_w['simtEfficiency']*100:.1f}%)."
                    ),
                    "cycleStart": s2,
                    "cycleEnd": e2,
                    "warpFilter": max_w["gw"],
                }
            )
    return spots


def build_all_web_bundles(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    specs = [
        ("tc_dep_chain_ilp", "traces/tc_dep_chain_ilp_ON"),
        ("tc_mem_coalesced", "traces/tc_mem_coalesced_ON"),
        ("tc_mem_strided_gather", "traces/tc_mem_strided_gather_ON"),
        ("tc_smem_bank_barrier", "traces/tc_smem_bank_barrier_ON"),
        ("micro_uniform", "traces/micro_uniform_ON"),
        ("micro_skewed", "traces/micro_skewed_ON"),
        ("balanced_512_orig", "traces/balanced_512_orig_ON"),
        ("skewed_512_orig", "traces/skewed_512_orig_ON"),
        ("skewed_512_grouped", "traces/skewed_512_grouped_ON"),
    ]
    catalog = []
    for run_id, rel_dir in specs:
        run_dir = os.path.join(REPO_ROOT, rel_dir)
        trace_path = os.path.join(run_dir, "trace.tsv.gz")
        if not os.path.exists(trace_path):
            trace_path = os.path.join(run_dir, "trace.tsv")
        summary_path = os.path.join(run_dir, "summary.json")
        manifest_path = os.path.join(run_dir, "manifest.json")
        bundle = parse_trace_file_to_bundle(
            run_id,
            trace_path,
            summary_path,
            manifest_path if os.path.exists(manifest_path) else None,
        )
        out_path = os.path.join(out_dir, f"{run_id}.viz.json")
        with open(out_path, "w") as f:
            json.dump(bundle, f, separators=(",", ":"))
        sz = os.path.getsize(out_path)
        catalog.append(
            {
                "id": run_id,
                "title": bundle["title"],
                "category": bundle["category"],
                "subtitle": bundle["subtitle"],
                "tags": bundle["tags"],
                "url": f"./traces/{run_id}.viz.json",
                "kernelCycles": bundle["meta"]["kernelCycles"],
                "issuedWarpInsts": bundle["metrics"]["issuedWarpInsts"],
                "simtEfficiency": round(bundle["metrics"]["simtEfficiency"], 6),
                "activeWarps": bundle["metrics"]["activeWarps"],
                "sectorsPerGmemLoad": round(bundle["metrics"]["sectorsPerGmemLoad"], 3),
            }
        )
        print(
            f"BUNDLE_OK {run_id:24s} insts={len(bundle['insts']):4d} "
            f"memTxns={len(bundle['memTxns']):4d} warps={len(bundle['warps']):2d} "
            f"spots={len(bundle['spotlights'])} bytes={sz:,}"
        )

    index_path = os.path.join(out_dir, "index.json")
    with open(index_path, "w") as f:
        json.dump({"version": 1, "traces": catalog}, f, indent=2)
    print(f"Wrote catalog -> {index_path} ({len(catalog)} traces)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert FlashGPU-Sim traces to compact web VizBundle JSON."
    )
    parser.add_argument("--build-all-web", action="store_true")
    parser.add_argument("--trace", default="")
    parser.add_argument("--summary", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--id", default="custom_trace")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.build_all_web:
        build_all_web_bundles(os.path.join(REPO_ROOT, "web", "public", "traces"))
    else:
        if not args.trace or not args.summary or not args.out:
            parser.error("Provide --build-all-web OR (--trace, --summary, --out)")
        bundle = parse_trace_file_to_bundle(
            args.id, args.trace, args.summary, args.manifest or None
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(bundle, f, separators=(",", ":"))
        print(f"Wrote {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
