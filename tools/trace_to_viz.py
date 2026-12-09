#!/usr/bin/env python3
"""Convert FlashGPU-Sim pipeline traces + summaries into Konata 0004 logs,
Google pprof .pb.gz profiles, 32-lane warp timelines, and case-study metrics."""

import argparse
from collections import defaultdict
import json
import os
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from pprof_writer import PprofBuilder


STALL_SHORT_STAGE = {
    ("DEP_SCOREBOARD", "MEM_GLOBAL"): "STL_GMEM",
    ("DEP_SCOREBOARD", "MEM_SHARED"): "STL_SMEM",
    ("DEP_SCOREBOARD", "SP_INT"): "STL_ALU",
    ("DEP_SCOREBOARD", "SFU"): "STL_SFU",
    ("DEP_SCOREBOARD", "TENSOR"): "STL_TC",
    ("DEP_SCOREBOARD", "OTHER"): "STL_DEP",
    ("DEP_BARRIER", "BARRIER"): "STL_BAR",
    ("RES_PIPE", "PIPE_BUSY"): "STL_PIPE",
    ("RES_RF", "RF_PORT"): "STL_RF",
    ("NOT_SELECTED", "ARB"): "STL_NSEL",
    ("IBUF_EMPTY", "IBUF_EMPTY"): "STL_IBUF",
}

LDST_SHORT_STAGE = {
    "COAL_STALL": "MEM_COAL",
    "BK_CONF": "MEM_BK",
    "MSHR_RC_FAIL": "MEM_MSHR",
    "ICNT_RC_FAIL": "MEM_ICNT",
    "WB_ICNT_RC_FAIL": "MEM_WBICNT",
    "DATA_PORT_STALL": "MEM_PORT",
}

PIPE_TO_XSTAGE = {
    "SP": "X_FP",
    "DP": "X_DP",
    "INTP": "X_ALU",
    "INT": "X_ALU",
    "SFU": "X_SFU",
    "MEM": "X_MEM",
    "LDST": "X_MEM",
    "X_FP": "X_FP",
    "X_DP": "X_DP",
    "X_ALU": "X_ALU",
    "X_SFU": "X_SFU",
    "X_MEM": "X_MEM",
}


def kanata_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\t", " ")
        .replace("\r", " ")
        .replace("\n", "\\n")
    )


def parse_kv_extra(extra: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not extra or extra == "-":
        return out
    for part in extra.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def parse_ptx_snippet(ptx: str, max_len: int = 44) -> str:
    s = re.sub(r"\s+", " ", ptx or "").strip()
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def map_pipe_stage(pipe_name: str, exec_unit: str, op_name: str) -> str:
    if exec_unit and exec_unit != "-":
        if "X" in exec_unit:
            return exec_unit
        if exec_unit in PIPE_TO_XSTAGE:
            return PIPE_TO_XSTAGE[exec_unit]
    if pipe_name in PIPE_TO_XSTAGE:
        return PIPE_TO_XSTAGE[pipe_name]
    if op_name in ("LD", "ST", "LDSM", "STMATRIX"):
        return "X_MEM"
    if op_name == "SFU":
        return "X_SFU"
    if op_name in ("SP", "DP"):
        return "X_FP" if op_name == "SP" else "X_DP"
    return "X_ALU"


def stage_from_stall(cat: str, reason: str) -> str:
    if (cat, reason) in STALL_SHORT_STAGE:
        return STALL_SHORT_STAGE[(cat, reason)]
    if cat == "DEP_SCOREBOARD":
        return f"STL_{reason[:8]}" if reason and reason != "-" else "STL_DEP"
    return f"STL_{cat[:8]}" if cat and cat != "-" else "STL_OTH"


def group_contiguous_stalls(
    events: List[Tuple[int, str, str]], min_cyc: int, max_cyc: int
) -> List[Tuple[int, int, str, str]]:
    """Group sorted (cycle, stage_name, detail) tuples within [min_cyc, max_cyc)."""
    filtered = [
        (c, stg, det)
        for c, stg, det in sorted(events, key=lambda x: x[0])
        if min_cyc <= c < max_cyc
    ]
    if not filtered:
        return []
    groups: List[Tuple[int, int, str, str]] = []
    cur_s, cur_e, cur_stg, cur_det = (
        filtered[0][0],
        filtered[0][0] + 1,
        filtered[0][1],
        filtered[0][2],
    )
    for c, stg, det in filtered[1:]:
        if c < cur_e:
            continue
        if c == cur_e and stg == cur_stg:
            cur_e = c + 1
            if det and det != "-" and det not in cur_det:
                if len(cur_det) < 80:
                    cur_det = f"{cur_det}, {det}" if cur_det != "-" else det
        else:
            groups.append((cur_s, cur_e, cur_stg, cur_det))
            cur_s, cur_e, cur_stg, cur_det = c, c + 1, stg, det
    groups.append((cur_s, cur_e, cur_stg, cur_det))
    return groups


def load_manifest(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def build_warp_degree_map(manifest: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    nets = manifest.get("nets", [])
    by_warp: Dict[int, List[int]] = defaultdict(list)
    by_warp_orig: Dict[int, List[int]] = defaultdict(list)
    for n in nets:
        gw = int(n["global_warp_id"])
        by_warp[gw].append(int(n["degree"]))
        by_warp_orig[gw].append(int(n["orig_net_id"]))
    out: Dict[int, Dict[str, Any]] = {}
    for gw, degs in by_warp.items():
        out[gw] = {
            "global_warp_id": gw,
            "num_nets": len(degs),
            "min_deg": min(degs),
            "max_deg": max(degs),
            "mean_deg": sum(degs) / len(degs),
            "total_pins": sum(degs),
            "deg_spread": max(degs) - min(degs),
            "degrees": degs,
            "orig_net_ids": by_warp_orig[gw],
        }
    return out


def compute_global_warp_id(
    warp_row: Dict[str, Any], block_dim_x: int
) -> int:
    lcta = int(warp_row.get("logical_cta_id", -1))
    cwarp = int(warp_row.get("cta_warp_id", -1))
    if lcta >= 0 and cwarp >= 0 and block_dim_x > 0:
        warps_per_cta = max(1, (block_dim_x + 31) // 32)
        return lcta * warps_per_cta + cwarp
    return int(warp_row.get("dyn_warp_id", warp_row.get("warp_id", 0)))


def parse_trace_and_emit_kanata(
    trace_path: str,
    summary: Dict[str, Any],
    manifest: Dict[str, Any],
    kanata_out: str,
) -> Dict[str, Any]:
    block_dim_x = int(manifest.get("block_dim", 512))
    kernels = summary.get("kernels", [])
    if kernels and block_dim_x <= 0:
        block_dim_x = int(kernels[0].get("block_dim", [512])[0])
    warps_per_cta = max(1, (block_dim_x + 31) // 32)
    warp_deg_map = build_warp_degree_map(manifest)

    # Map (sm, warp) -> warp metadata from WARP_INIT / summary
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

    # PC metadata fallback from summary["pcs"]
    pc_meta_map: Dict[str, Dict[str, Any]] = {}
    for p in summary.get("pcs", []):
        pc_meta_map[p["pc"].lower()] = p

    ifetch_windows: Dict[Tuple[int, int, str], List[int]] = defaultdict(list)
    insts: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    uid_to_key: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    warp_timeline_events: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    trace_gmem_req_cnt = 0
    trace_gmem_resp_cnt = 0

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
                "stalls": [],  # (cyc, stg, det)
                "ldst_stalls": [],  # (cyc, stg, det)
                "gmem_reqs": [],  # (cyc, mf_uid, addr, size, status, extra)
                "gmem_probes": [],  # (cyc, mf_uid, addr, status)
                "gmem_resps": [],  # (cyc, mf_uid, addr, rem, src)
                "dep_seqs": set(),
            }
        return insts[k]

    with open(trace_path, "r") as f:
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
                hw_cta = int(a1)
                lcta = int(a2)
                cwarp = int(a3)
                dyn = int(a4)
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
                # Match earliest unused IFETCH near DECODE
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
                stg = stage_from_stall(a1, a2)
                det = f"{a1}:{a2}"
                if extra and extra != "-":
                    det += f" ({extra})"
                    # Parse producer dependencies: r10:uid42:seq17:MEM_GLOBAL
                    for tok in extra.split(","):
                        m = re.search(r":seq(\d+):", tok)
                        if m:
                            pseq = int(m.group(1))
                            if pseq > 0 and pseq != seq:
                                rec["dep_seqs"].add(pseq)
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

                wm = sm_warp_meta.get((sm, warp), {})
                gw = (
                    (rec["lcta"] * warps_per_cta + rec["cwarp"])
                    if (rec["lcta"] >= 0 and rec["cwarp"] >= 0)
                    else wm.get("global_warp_id", warp)
                )
                warp_timeline_events[gw].append(
                    {
                        "cycle": cyc,
                        "sm": sm,
                        "hw_warp": warp,
                        "global_warp": gw,
                        "seq": seq,
                        "uid": uid,
                        "pc": pc,
                        "op": rec["op"],
                        "space": rec["space"],
                        "pipe": a2,
                        "active_cnt": rec["active_cnt"],
                        "active_mask": a4,
                        "live_cnt": rec["live_cnt"],
                        "ptx": rec["ptx"],
                    }
                )
            elif ev == "OC_READY":
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
                if key and key in insts:
                    insts[key]["oc_cyc"] = cyc
            elif ev == "EXEC_START":
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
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
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
                if key and key in insts:
                    stg = LDST_SHORT_STAGE.get(a1, f"MEM_{a1[:6]}")
                    insts[key]["ldst_stalls"].append((cyc, stg, f"{a1} (rem={a2})"))
            elif ev == "GMEM_REQ":
                trace_gmem_req_cnt += 1
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
                if key and key in insts:
                    insts[key]["gmem_reqs"].append((cyc, a1, a2, a3, a4, extra))
            elif ev == "GMEM_L1_PROBE":
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
                if key and key in insts:
                    insts[key]["gmem_probes"].append((cyc, a1, a2, a3))
            elif ev == "GMEM_RESP":
                trace_gmem_resp_cnt += 1
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
                if key and key in insts:
                    insts[key]["gmem_resps"].append((cyc, a1, a2, a3, a4))
            elif ev == "COMPLETE":
                key = uid_to_key.get((sm, uid)) if uid > 0 else None
                if key is None and seq != 0:
                    key = (sm, warp, seq)
                if key and key in insts:
                    insts[key]["complete_cyc"] = cyc

    # Compute deterministic timeline intervals for every instruction
    prepared: List[Dict[str, Any]] = []
    for key, rec in insts.items():
        if rec["decode_cyc"] is None and rec["issue_cyc"] is None:
            continue
        if rec["issue_cyc"] is None and rec["flush_cyc"] is None:
            # Decoded only near trace cutoff; still valid to emit briefly if needed,
            # but skip trailing unissued EOF fragments unless cleanly decoded
            continue

        sm = rec["sm"]
        warp = rec["warp"]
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
            rec["start_cyc"] = s_cyc
            rec["ret_cyc"] = f_cyc
            rec["flushed"] = True
            stages_by_lane: Dict[int, List[Tuple[int, int, str, str]]] = defaultdict(list)
            d_cyc = rec["decode_cyc"] if rec["decode_cyc"] is not None else s_cyc
            if rec["ifetch_cyc"] is not None and rec["ifetch_cyc"] < d_cyc:
                stages_by_lane[0].append((rec["ifetch_cyc"], d_cyc, "F", ""))
                stages_by_lane[0].append((d_cyc, f_cyc, "D", f"Flushed: {rec['flush_reason']}"))
            else:
                stages_by_lane[0].append((s_cyc, f_cyc, "D", f"Flushed: {rec['flush_reason']}"))
            for st_s, st_e, st_name, st_det in group_contiguous_stalls(rec["stalls"], d_cyc, f_cyc):
                stages_by_lane[1].append((st_s, st_e, st_name, st_det))
            rec["stages"] = stages_by_lane
            rec["exec_stage_cyc"] = None
            prepared.append(rec)
            continue

        # Issued instruction
        issue_cyc = rec["issue_cyc"]
        decode_cyc = rec["decode_cyc"] if rec["decode_cyc"] is not None else issue_cyc
        if rec["ifetch_cyc"] is not None and rec["ifetch_cyc"] < decode_cyc:
            start_cyc = rec["ifetch_cyc"]
        else:
            start_cyc = decode_cyc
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

        stages_by_lane = defaultdict(list)
        # Lane 0: Core pipeline stages
        cur = start_cyc
        if rec["ifetch_cyc"] is not None and rec["ifetch_cyc"] < decode_cyc:
            stages_by_lane[0].append((rec["ifetch_cyc"], decode_cyc, "F", ""))
            cur = decode_cyc
        if issue_cyc > cur:
            d_end = min(issue_cyc, cur + 1)
            stages_by_lane[0].append((cur, d_end, "D", ""))
            if d_end < issue_cyc:
                stages_by_lane[0].append((d_end, issue_cyc, "SCH", "In ibuffer / scheduler wait"))
            cur = issue_cyc

        if exec_cyc > cur:
            if oc_cyc is not None and cur < oc_cyc < exec_cyc:
                stages_by_lane[0].append((cur, oc_cyc, "IS", f"Issued to {rec['pipe']}"))
                stages_by_lane[0].append((oc_cyc, exec_cyc, "OC", "Operand Collector ready"))
            else:
                stages_by_lane[0].append((cur, exec_cyc, "IS", f"Issued to {rec['pipe']}"))
            cur = exec_cyc

        x_stage = map_pipe_stage(rec["pipe"], rec["exec_unit"], rec["op"])
        # Ensure cur == exec_cyc and x_end > cur
        x_end = max(cur + 1, comp_cyc)
        if x_end >= ret_cyc:
            ret_cyc = x_end + 1
        stages_by_lane[0].append(
            (cur, x_end, x_stage, f"unit={rec['exec_unit'] or rec['pipe']} acc={rec['access_count']}")
        )
        stages_by_lane[0].append((x_end, ret_cyc, "WB", "Completed / Writeback"))

        # Lane 1: Scheduler + LDST stall sub-lane
        l1_cursor = start_cyc
        for st_s, st_e, st_name, st_det in group_contiguous_stalls(rec["stalls"], decode_cyc, issue_cyc):
            if st_s >= l1_cursor and st_e > st_s:
                stages_by_lane[1].append((st_s, st_e, st_name, st_det))
                l1_cursor = st_e
        for st_s, st_e, st_name, st_det in group_contiguous_stalls(rec["ldst_stalls"], max(l1_cursor, cur), ret_cyc):
            if st_s >= l1_cursor and st_e > st_s:
                stages_by_lane[1].append((st_s, st_e, st_name, st_det))
                l1_cursor = st_e

        # Lane 2: Global memory transaction sub-lane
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
                stages_by_lane[2].append((req_min, mem_end, "GMEM_BYP", mem_det))
            elif probe_min is not None and req_min < probe_min < mem_end:
                stages_by_lane[2].append((req_min, probe_min, "L1_LATQ", mem_det))
                post_stg = "DRAM_MISS" if (n_miss > 0 or n_hres > 0) else "L1_HIT"
                stages_by_lane[2].append((probe_min, mem_end, post_stg, mem_det))
            else:
                stg = "DRAM_MISS" if (n_miss > 0 or n_hres > 0) else "L1_HIT"
                stages_by_lane[2].append((req_min, mem_end, stg, mem_det))

        # Lane 3: SIMT active-lane utilization sub-lane
        act = rec["active_cnt"]
        if act >= 32:
            lane_stg = "LANES_32"
        elif act == 1:
            lane_stg = "LANES_1_TAIL"
        elif act == 0:
            lane_stg = "LANES_0"
        else:
            lane_stg = f"LANES_{act}"
        w_deg = warp_deg_map.get(gw)
        deg_info = (
            f" deg[{w_deg['min_deg']}..{w_deg['max_deg']}]"
            if w_deg
            else ""
        )
        stages_by_lane[3].append(
            (
                issue_cyc,
                x_end,
                lane_stg,
                f"active={act}/32 live={rec['live_cnt']}/32 mask={rec['active_mask']}{deg_info}",
            )
        )

        rec["start_cyc"] = start_cyc
        rec["ret_cyc"] = ret_cyc
        rec["flushed"] = False
        rec["stages"] = stages_by_lane
        rec["exec_stage_cyc"] = cur
        prepared.append(rec)

    # Sort prepared instructions by (start_cyc, sm, warp, seq) so prod_kid < cons_kid always holds
    prepared.sort(key=lambda r: (r["start_cyc"], r["sm"], r["warp"], r["seq"]))
    seq_to_kid: Dict[Tuple[int, int, int], int] = {}
    for kid, rec in enumerate(prepared):
        seq_to_kid[(rec["sm"], rec["warp"], rec["seq"])] = kid
        rec["kid"] = kid

    # Assign monotonic rid for retired (non-flushed) ops sorted by ret_cyc
    retired_sorted = sorted(
        [r for r in prepared if not r["flushed"]],
        key=lambda r: (r["ret_cyc"], r["kid"]),
    )
    for rid, r in enumerate(retired_sorted):
        r["rid"] = rid
    for r in prepared:
        if r["flushed"]:
            r["rid"] = 0

    # Also construct register def-use edges inside each (sm, warp) to supplement STALL dep_seqs
    last_writer_by_reg: Dict[Tuple[int, int, str], int] = {}
    for rec in prepared:
        if rec["flushed"]:
            continue
        sm, warp = rec["sm"], rec["warp"]
        if rec["in_regs"] and rec["in_regs"] != "-":
            for reg in rec["in_regs"].split(","):
                reg = reg.strip()
                if not reg:
                    continue
                pseq = last_writer_by_reg.get((sm, warp, reg))
                if pseq is not None and pseq != rec["seq"]:
                    rec["dep_seqs"].add(pseq)
        if rec["out_regs"] and rec["out_regs"] != "-":
            for reg in rec["out_regs"].split(","):
                reg = reg.strip()
                if reg:
                    last_writer_by_reg[(sm, warp, reg)] = rec["seq"]

    # Build event stream keyed by cycle with deterministic intra-cycle priority:
    # 0=I & L, 1=E, 2=S & L2, 3=W, 4=R
    events_by_cyc: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)

    for rec in prepared:
        kid = rec["kid"]
        gid = rec["seq"]
        tid = rec["global_warp"]
        sc = rec["start_cyc"]
        ptx_short = parse_ptx_snippet(rec["ptx"], 36)
        w_deg = warp_deg_map.get(tid)
        deg_tag = f" d[{w_deg['min_deg']}..{w_deg['max_deg']}]" if w_deg else ""
        left_lbl = kanata_escape(
            f"[W{tid:02d} {rec['active_cnt']:02d}/32{deg_tag}] {rec['pc']} {ptx_short}"
        )
        detail_lines = [
            f"pc={rec['pc']} op={rec['op']} space={rec['space']} sm={rec['sm']} hw_warp={rec['warp']} global_warp={tid}",
            f"active={rec['active_cnt']}/32 mask={rec['active_mask']} live={rec['live_cnt']}/32 out={rec['out_regs']} in={rec['in_regs']}",
        ]
        if rec["src"]:
            detail_lines.append(f"src={rec['src']}")
        if rec["ptx"]:
            detail_lines.append(f"ptx={rec['ptx']}")
        if w_deg:
            detail_lines.append(
                f"warp_net_degrees min={w_deg['min_deg']} max={w_deg['max_deg']} mean={w_deg['mean_deg']:.2f} pins={w_deg['total_pins']}"
            )
        detail_lbl = kanata_escape("\n".join(detail_lines))

        events_by_cyc[sc].append((0, kid, f"I\t{kid}\t{gid}\t{tid}"))
        events_by_cyc[sc].append((0, kid, f"L\t{kid}\t0\t{left_lbl}"))
        events_by_cyc[sc].append((0, kid, f"L\t{kid}\t1\t{detail_lbl}"))

        for lane, stgs in rec["stages"].items():
            for st_s, st_e, st_name, st_det in stgs:
                if st_e <= st_s:
                    continue
                events_by_cyc[st_s].append((2, kid, f"S\t{kid}\t{lane}\t{st_name}"))
                if st_det:
                    events_by_cyc[st_s].append((2, kid, f"L\t{kid}\t2\t{kanata_escape(st_det)}"))
                events_by_cyc[st_e].append((1, kid, f"E\t{kid}\t{lane}\t{st_name}"))

        if not rec["flushed"] and rec["exec_stage_cyc"] is not None:
            w_cyc = rec["exec_stage_cyc"]
            for pseq in sorted(rec["dep_seqs"]):
                pkid = seq_to_kid.get((rec["sm"], rec["warp"], pseq))
                if pkid is not None and pkid < kid:
                    events_by_cyc[w_cyc].append((3, kid, f"W\t{kid}\t{pkid}\t0"))

        events_by_cyc[rec["ret_cyc"]].append(
            (4, kid, f"R\t{kid}\t{rec['rid']}\t{1 if rec['flushed'] else 0}")
        )

    os.makedirs(os.path.dirname(os.path.abspath(kanata_out)), exist_ok=True)
    sorted_cycles = sorted(events_by_cyc.keys())
    w_edge_count = 0
    with open(kanata_out, "w") as out_f:
        out_f.write("Kanata\t0004\n")
        if sorted_cycles:
            base = sorted_cycles[0]
            out_f.write(f"C=\t{base}\n")
            prev = base
            for cyc in sorted_cycles:
                if cyc > prev:
                    out_f.write(f"C\t{cyc - prev}\n")
                    prev = cyc
                for _, _, cmd in sorted(events_by_cyc[cyc], key=lambda x: (x[0], x[1])):
                    if cmd.startswith("W\t"):
                        w_edge_count += 1
                    out_f.write(cmd + "\n")

    return {
        "kanata_instructions": len(prepared),
        "kanata_retired": sum(1 for r in prepared if not r["flushed"]),
        "kanata_flushed": sum(1 for r in prepared if r["flushed"]),
        "kanata_dep_edges": w_edge_count,
        "trace_gmem_reqs": trace_gmem_req_cnt,
        "trace_gmem_resps": trace_gmem_resp_cnt,
        "warp_timeline_events": warp_timeline_events,
    }


def generate_pprof_profiles(
    summary: Dict[str, Any],
    manifest: Dict[str, Any],
    out_dir: str,
) -> Dict[str, int]:
    workload = manifest.get("workload", "hpwl")
    order = manifest.get("order", "original")
    block_dim_x = int(manifest.get("block_dim", 512))
    kernels = summary.get("kernels", [])
    total_kernel_cycles = sum(int(k.get("kernel_cycles", 0)) for k in kernels)
    warp_deg_map = build_warp_degree_map(manifest)

    # 1. Warp & SIMT active-slot profile
    warp_prof = PprofBuilder(
        sample_types=[
            ("issue_cycles", "cycles"),
            ("active_lane_slots", "slots"),
            ("inactive_divergence_slots", "slots"),
            ("exited_lane_slots", "slots"),
        ],
        period_type=("cycles", "count"),
        period=1,
        default_sample_type=1,  # active_lane_slots (always > 0)
        comments=[
            f"FlashGPU-Sim SM7_QV100 pipeline profile: workload={workload} order={order}",
            "Distinguishes active vs inactive SIMT lane slots across warp net-degree distributions",
        ],
    )
    root_loc = warp_prof.intern_location(
        f"computeHPWL<float> ({workload}, {order})", address=0x1000, line_num=31
    )

    warp_rows = summary.get("warps", [])
    if warp_rows:
        for w in warp_rows:
            gw = compute_global_warp_id(w, block_dim_x)
            deg_info = warp_deg_map.get(gw)
            if deg_info:
                bucket = (
                    "uniform_deg"
                    if deg_info["deg_spread"] == 0
                    else (
                        "high_skew_spread>=16"
                        if deg_info["deg_spread"] >= 16
                        else "mild_skew_spread<16"
                    )
                )
                warp_fn = (
                    f"GlobalWarp_W{gw:02d} (SM{w['sm_id']}.W{w['warp_id']} "
                    f"deg={deg_info['min_deg']}..{deg_info['max_deg']}, "
                    f"mean={deg_info['mean_deg']:.1f})"
                )
            else:
                bucket = "kernel_warps"
                warp_fn = f"Warp_SM{w['sm_id']}_W{w['warp_id']}"

            bucket_loc = warp_prof.intern_location(bucket, address=0x1100)
            warp_loc = warp_prof.intern_location(warp_fn, address=0x1200 + gw * 4)
            issue_c = int(w["issue_cycles"])
            act_s = int(w["active_lane_slots_issued"])
            inact_s = int(w["inactive_lane_slots_issued"])
            exit_s = int(w["exited_lane_slots_issued"])
            if issue_c == 0 and act_s == 0 and inact_s == 0 and exit_s == 0:
                continue
            warp_prof.add_sample(
                [warp_loc, bucket_loc, root_loc],
                [issue_c, act_s, inact_s, exit_s],
                str_labels={"workload": workload, "order": order},
                num_labels={"global_warp": (gw, "id")},
            )
    else:
        warp_prof.add_sample([root_loc], [1, 1, 0, 0])

    warp_pprof_path = os.path.join(out_dir, "pprof_warp_slots.pb.gz")
    warp_bytes = warp_prof.write_pb_gz(
        warp_pprof_path, duration_nanos=max(1, total_kernel_cycles)
    )

    # 2. Stall attribution profile (PC + dependency producer attribution)
    stall_prof = PprofBuilder(
        sample_types=[
            ("stall_cycles", "cycles"),
            ("dep_gmem_cycles", "cycles"),
            ("dep_alu_cycles", "cycles"),
            ("resource_and_sched_cycles", "cycles"),
        ],
        period_type=("stall_cycles", "cycles"),
        period=1,
        default_sample_type=0,
        comments=[
            f"FlashGPU-Sim SM7_QV100 stall attribution: workload={workload} order={order}",
            "Separates GMEM dependency, ALU dependency, and resource/scheduler stalls per PTX PC",
        ],
    )
    sroot_loc = stall_prof.intern_location(
        f"computeHPWL<float>::stalls ({workload}, {order})",
        address=0x2000,
        line_num=31,
    )

    pc_rows = summary.get("pcs", [])
    pc_text_map = {p["pc"].lower(): p for p in pc_rows}
    edge_rows = summary.get("stall_edges", [])

    # Track edge dep cycles per consumer PC to break out exact producer edges without double-counting
    edges_by_cons: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in edge_rows:
        edges_by_cons[e["consumer_pc"].lower()].append(e)

    total_samples_added = 0
    for p in pc_rows:
        pc_hex = p["pc"].lower()
        pc_int = int(pc_hex, 16)
        src_line = int(p.get("src_line", 0))
        src_file = p.get("src_file") or "hpwl_harness.cu"
        snippet = parse_ptx_snippet(p.get("ptx", ""), 42)
        pc_label = f"{pc_hex} [{p['op']}/{p['space']}] {snippet}"
        pc_loc = stall_prof.intern_location(
            pc_label, address=0x3000 + (pc_int & 0xFFFF), line_num=src_line, filename=src_file
        )

        dep_gmem = int(p["stall_dep_gmem_cycles"])
        dep_alu = int(p["stall_dep_alu_cycles"])
        dep_oth = int(p["stall_dep_other_cycles"])
        res_c = int(p["stall_res_cycles"]) + int(p["ldst_stall_cycles"])
        nsel_c = int(p["stall_not_selected_cycles"])

        # Add dependency edge leaves matching dep_gmem / dep_alu / dep_oth
        cons_edges = edges_by_cons.get(pc_hex, [])
        if cons_edges:
            for e in cons_edges:
                c_val = int(e["stall_cycles"])
                if c_val <= 0:
                    continue
                prod_pc = e["producer_pc"].lower()
                prod_op = pc_text_map.get(prod_pc, {}).get("op", "PROD")
                ptype = e["producer_type"]
                cat = (
                    "DEP_GMEM"
                    if ptype == "MEM_GLOBAL"
                    else ("DEP_ALU" if ptype == "SP_INT" else "DEP_OTHER")
                )
                cat_loc = stall_prof.intern_location(cat, address=0x2100)
                edge_loc = stall_prof.intern_location(
                    f"WAIT_ON {ptype} {prod_pc} ({prod_op})", address=0x4000 + (int(prod_pc, 16) & 0xFFFF)
                )
                dg = c_val if ptype == "MEM_GLOBAL" else 0
                da = c_val if ptype == "SP_INT" else 0
                stall_prof.add_sample([edge_loc, pc_loc, cat_loc, sroot_loc], [c_val, dg, da, 0])
                total_samples_added += c_val
        elif (dep_gmem + dep_alu + dep_oth) > 0:
            if dep_gmem > 0:
                cat_loc = stall_prof.intern_location("DEP_GMEM", address=0x2100)
                stall_prof.add_sample([pc_loc, cat_loc, sroot_loc], [dep_gmem, dep_gmem, 0, 0])
                total_samples_added += dep_gmem
            if dep_alu > 0:
                cat_loc = stall_prof.intern_location("DEP_ALU", address=0x2110)
                stall_prof.add_sample([pc_loc, cat_loc, sroot_loc], [dep_alu, 0, dep_alu, 0])
                total_samples_added += dep_alu
            if dep_oth > 0:
                cat_loc = stall_prof.intern_location("DEP_OTHER", address=0x2120)
                stall_prof.add_sample([pc_loc, cat_loc, sroot_loc], [dep_oth, 0, 0, 0])
                total_samples_added += dep_oth

        if res_c > 0:
            cat_loc = stall_prof.intern_location("RES_PIPE_RF_LDST", address=0x2130)
            stall_prof.add_sample([pc_loc, cat_loc, sroot_loc], [res_c, 0, 0, res_c])
            total_samples_added += res_c
        if nsel_c > 0:
            cat_loc = stall_prof.intern_location("SCHED_NOT_SELECTED", address=0x2140)
            stall_prof.add_sample([pc_loc, cat_loc, sroot_loc], [nsel_c, 0, 0, nsel_c])
            total_samples_added += nsel_c

    # Include warp-level IBUF_EMPTY stalls if present
    ibuf_total = sum(int(w.get("stall_ibuf_empty_cycles", 0)) for w in warp_rows)
    if ibuf_total > 0:
        ib_loc = stall_prof.intern_location("IBUF_EMPTY (ifetch / branch)", address=0x2150)
        stall_prof.add_sample([ib_loc, sroot_loc], [ibuf_total, 0, 0, ibuf_total])
        total_samples_added += ibuf_total

    if total_samples_added == 0:
        stall_prof.add_sample([sroot_loc], [1, 0, 0, 1])

    stall_pprof_path = os.path.join(out_dir, "pprof_stall_attribution.pb.gz")
    stall_bytes = stall_prof.write_pb_gz(
        stall_pprof_path, duration_nanos=max(1, total_kernel_cycles)
    )
    return {
        "pprof_warp_slots_bytes": warp_bytes,
        "pprof_stall_attribution_bytes": stall_bytes,
    }


def compute_metrics(
    summary: Dict[str, Any],
    manifest: Dict[str, Any],
    kanata_stats: Dict[str, Any],
    pprof_stats: Dict[str, int],
) -> Dict[str, Any]:
    kernels = summary.get("kernels", [])
    warps = summary.get("warps", [])
    pcs = summary.get("pcs", [])
    block_dim_x = int(manifest.get("block_dim", 512))
    warp_deg_map = build_warp_degree_map(manifest)

    total_issued = sum(int(w["issued_insts"]) for w in warps)
    total_active_slots = sum(int(w["active_lane_slots_issued"]) for w in warps)
    total_inactive_slots = sum(int(w["inactive_lane_slots_issued"]) for w in warps)
    total_exited_slots = sum(int(w["exited_lane_slots_issued"]) for w in warps)
    total_slot_capacity = total_issued * 32

    simt_eff = (total_active_slots / total_slot_capacity) if total_slot_capacity > 0 else 0.0
    inact_frac = (total_inactive_slots / total_slot_capacity) if total_slot_capacity > 0 else 0.0
    exited_frac = (total_exited_slots / total_slot_capacity) if total_slot_capacity > 0 else 0.0

    lifetimes = [int(w["lifetime_cycles"]) for w in warps if int(w["issued_insts"]) > 0]
    stall_dep_gmem = sum(int(w["stall_dep_gmem_cycles"]) for w in warps)
    stall_dep_alu = sum(int(w["stall_dep_alu_cycles"]) for w in warps)
    stall_dep_other = sum(
        int(w["stall_dep_shared_cycles"])
        + int(w["stall_dep_sfu_cycles"])
        + int(w["stall_dep_other_cycles"])
        + int(w["stall_dep_barrier_cycles"])
        for w in warps
    )
    stall_res = sum(int(w["stall_res_pipe_cycles"]) + int(w["stall_res_rf_cycles"]) for w in warps)
    stall_nsel = sum(int(w["stall_not_selected_cycles"]) for w in warps)
    stall_ibuf = sum(int(w["stall_ibuf_empty_cycles"]) for w in warps)
    ldst_coal = sum(int(w["ldst_coal_stall_cycles"]) for w in warps)
    ldst_bk = sum(int(w["ldst_bk_conf_cycles"]) for w in warps)
    ldst_mshr = sum(int(w["ldst_mshr_stall_cycles"]) for w in warps)
    ldst_icnt = sum(int(w["ldst_icnt_stall_cycles"]) for w in warps)
    ldst_other = sum(int(w["ldst_other_stall_cycles"]) for w in warps)
    ldst_stalls_total = ldst_coal + ldst_bk + ldst_mshr + ldst_icnt + ldst_other

    total_stall_cycles = (
        stall_dep_gmem + stall_dep_alu + stall_dep_other + stall_res + stall_nsel + stall_ibuf
    )
    total_warp_slot_cycles = total_issued + total_stall_cycles

    gmem_load_insts = sum(int(w["gmem_load_insts"]) for w in warps)
    gmem_load_sectors = sum(int(w["gmem_load_sectors"]) for w in warps)
    gmem_l1_hits = sum(int(w["gmem_l1_hits"]) for w in warps)
    gmem_l1_misses = sum(int(w["gmem_l1_misses"]) for w in warps)
    gmem_l1_hres = sum(int(w["gmem_l1_hit_reserved"]) for w in warps)
    gmem_l1_probes = gmem_l1_hits + gmem_l1_misses + gmem_l1_hres

    per_warp = []
    for w in warps:
        gw = compute_global_warp_id(w, block_dim_x)
        w_issued = int(w["issued_insts"])
        w_act = int(w["active_lane_slots_issued"])
        w_inact = int(w["inactive_lane_slots_issued"])
        deg_info = warp_deg_map.get(gw, {})
        per_warp.append(
            {
                "global_warp_id": gw,
                "sm_id": int(w["sm_id"]),
                "warp_id": int(w["warp_id"]),
                "logical_cta_id": int(w["logical_cta_id"]),
                "cta_warp_id": int(w["cta_warp_id"]),
                "lifetime_cycles": int(w["lifetime_cycles"]),
                "issued_insts": w_issued,
                "active_lane_slots": w_act,
                "inactive_lane_slots": w_inact,
                "exited_lane_slots": int(w["exited_lane_slots_issued"]),
                "simt_efficiency": (w_act / (32.0 * w_issued)) if w_issued > 0 else 0.0,
                "stall_dep_gmem_cycles": int(w["stall_dep_gmem_cycles"]),
                "stall_dep_alu_cycles": int(w["stall_dep_alu_cycles"]),
                "stall_res_cycles": int(w["stall_res_pipe_cycles"]) + int(w["stall_res_rf_cycles"]),
                "stall_not_selected_cycles": int(w["stall_not_selected_cycles"]),
                "stall_ibuf_empty_cycles": int(w["stall_ibuf_empty_cycles"]),
                "ldst_stalls": (
                    int(w["ldst_coal_stall_cycles"])
                    + int(w["ldst_bk_conf_cycles"])
                    + int(w["ldst_mshr_stall_cycles"])
                    + int(w["ldst_icnt_stall_cycles"])
                ),
                "gmem_load_insts": int(w["gmem_load_insts"]),
                "gmem_load_sectors": int(w["gmem_load_sectors"]),
                "gmem_l1_hits": int(w["gmem_l1_hits"]),
                "gmem_l1_misses": int(w["gmem_l1_misses"]),
                "gmem_l1_hit_reserved": int(w["gmem_l1_hit_reserved"]),
                "min_deg": deg_info.get("min_deg"),
                "max_deg": deg_info.get("max_deg"),
                "mean_deg": deg_info.get("mean_deg"),
                "deg_spread": deg_info.get("deg_spread"),
            }
        )

    return {
        "workload": manifest.get("workload", "unknown"),
        "order": manifest.get("order", "unknown"),
        "axes": manifest.get("axes", "x"),
        "preprocess_us": float(manifest.get("preprocess_us", 0.0)),
        "num_nets": int(manifest.get("num_nets", 0)),
        "num_pins": int(manifest.get("num_pins", 0)),
        "kernels": kernels,
        "target_kernel_cycles": int(kernels[0]["kernel_cycles"]) if kernels else 0,
        "target_kernel_insn": int(kernels[0]["sim_insn"]) if kernels else 0,
        "active_warps": len(lifetimes),
        "issued_warp_insts": total_issued,
        "active_lane_slots": total_active_slots,
        "inactive_lane_slots": total_inactive_slots,
        "exited_lane_slots": total_exited_slots,
        "simt_efficiency": simt_eff,
        "inactive_lane_fraction": inact_frac,
        "exited_lane_fraction": exited_frac,
        "warp_lifetime_min": min(lifetimes) if lifetimes else 0,
        "warp_lifetime_median": statistics.median(lifetimes) if lifetimes else 0,
        "warp_lifetime_max": max(lifetimes) if lifetimes else 0,
        "warp_lifetime_skew_ratio": (
            (max(lifetimes) / min(lifetimes)) if (lifetimes and min(lifetimes) > 0) else 0.0
        ),
        "warp_scheduler_cycles_total": total_warp_slot_cycles,
        "stall_cycles_total": total_stall_cycles,
        "stall_dep_gmem_cycles": stall_dep_gmem,
        "stall_dep_alu_cycles": stall_dep_alu,
        "stall_dep_other_cycles": stall_dep_other,
        "stall_res_cycles": stall_res,
        "stall_not_selected_cycles": stall_nsel,
        "stall_ibuf_empty_cycles": stall_ibuf,
        "ldst_stalls_total": ldst_stalls_total,
        "ldst_coal_stall_cycles": ldst_coal,
        "ldst_bk_conf_cycles": ldst_bk,
        "ldst_mshr_stall_cycles": ldst_mshr,
        "ldst_icnt_stall_cycles": ldst_icnt,
        "gmem_load_insts": gmem_load_insts,
        "gmem_load_sectors": gmem_load_sectors,
        "sectors_per_gmem_load": (
            (gmem_load_sectors / gmem_load_insts) if gmem_load_insts > 0 else 0.0
        ),
        "gmem_l1_hits": gmem_l1_hits,
        "gmem_l1_misses": gmem_l1_misses,
        "gmem_l1_hit_reserved": gmem_l1_hres,
        "gmem_l1_hit_rate": (gmem_l1_hits / gmem_l1_probes) if gmem_l1_probes > 0 else 0.0,
        "kanata_stats": {
            k: v for k, v in kanata_stats.items() if k != "warp_timeline_events"
        },
        "pprof_stats": pprof_stats,
        "per_warp": per_warp,
        "top_stall_pcs": sorted(
            pcs,
            key=lambda p: (
                int(p["stall_dep_gmem_cycles"])
                + int(p["stall_dep_alu_cycles"])
                + int(p["stall_dep_other_cycles"])
                + int(p["stall_res_cycles"])
                + int(p["ldst_stall_cycles"])
            ),
            reverse=True,
        )[:12],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert FlashGPU-Sim pipeline trace + summary into Konata, pprof, and JSON metrics."
    )
    parser.add_argument("--trace", required=True, help="Input TSV trace file")
    parser.add_argument("--summary", required=True, help="Input summary JSON file")
    parser.add_argument("--manifest", default="", help="Optional harness manifest JSON")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.summary, "r") as f:
        summary = json.load(f)
    manifest = load_manifest(args.manifest)

    kanata_path = os.path.join(args.out_dir, "pipeline.kanata")
    kstats = parse_trace_and_emit_kanata(args.trace, summary, manifest, kanata_path)
    pstats = generate_pprof_profiles(summary, manifest, args.out_dir)

    warp_timeline = {
        "workload": manifest.get("workload", "unknown"),
        "order": manifest.get("order", "unknown"),
        "warps": {
            str(gw): evs for gw, evs in sorted(kstats["warp_timeline_events"].items())
        },
    }
    timeline_path = os.path.join(args.out_dir, "warp_timeline.json")
    with open(timeline_path, "w") as f:
        json.dump(warp_timeline, f, indent=2)

    metrics = compute_metrics(summary, manifest, kstats, pstats)
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"CONVERT_OK out_dir={args.out_dir} kanata_insts={kstats['kanata_instructions']} "
        f"dep_edges={kstats['kanata_dep_edges']} simt_eff={metrics['simt_efficiency']:.4f} "
        f"gmem_loads={metrics['gmem_load_insts']} sectors={metrics['gmem_load_sectors']}"
    )


if __name__ == "__main__":
    main()
