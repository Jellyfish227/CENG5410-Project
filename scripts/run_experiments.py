#!/usr/bin/env python3
"""End-to-end experiment, visualization conversion, and 4-gate verification suite
for FlashGPU-Sim + DREAMPlace computeHPWL case study (Option 2)."""

import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


ROOT = "/home/antigravity/eda_hpwl_project"
FLASHGPU_ROOT = "/home/antigravity/FlashGPU-Sim"
CUDA_ROOT = "/home/antigravity/cuda_root"
HARNESS = os.path.join(ROOT, "workloads", "hpwl_harness")
NETLIST_DIR = os.path.join(ROOT, "workloads", "netlists")
SIM_CONFIG = os.path.join(ROOT, "sim_config", "gpgpusim.config")
CONVERTER = os.path.join(ROOT, "tools", "trace_to_viz.py")
KONATA_CLI = "/home/antigravity/Konata/dist-cli/konata-cli.js"
TRACES_DIR = os.path.join(ROOT, "traces")
RESULTS_DIR = os.path.join(ROOT, "results")


def find_flashgpu_lib_dir() -> str:
    candidates = sorted(glob.glob(os.path.join(FLASHGPU_ROOT, "lib", "gcc-*", "cuda-*", "release")))
    for c in candidates:
        if os.path.exists(os.path.join(c, "libcudart.so")):
            so12 = os.path.join(c, "libcudart.so.12")
            if not os.path.exists(so12):
                # Check if another libcudart.so.* exists or create libcudart.so.12 symlink -> libcudart.so
                os.symlink("libcudart.so", so12)
            return c
    raise RuntimeError(f"Could not find FlashGPU-Sim release libcudart.so under {FLASHGPU_ROOT}/lib")


def build_sim_env(sim_lib_dir: str, extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    old_ld = env.get("LD_LIBRARY_PATH", "")
    ld_parts = [p for p in old_ld.split(":") if p and CUDA_ROOT not in p and FLASHGPU_ROOT not in p]
    env["LD_LIBRARY_PATH"] = ":".join([sim_lib_dir] + ld_parts)
    env["CUDA_INSTALL_PATH"] = CUDA_ROOT
    env["PTXAS_CUDA_INSTALL_PATH"] = CUDA_ROOT
    env["CUOBJDUMP_SIM_FILE"] = "jj"
    old_path = env.get("PATH", "")
    cuda_bin = os.path.join(CUDA_ROOT, "bin")
    path_parts = [p for p in old_path.split(":") if p and p != cuda_bin]
    env["PATH"] = ":".join([cuda_bin] + path_parts)
    # Force FlashGPU-Sim environment clean of stale trace and PTX override vars
    for k in [
        "FGSIM_PIPE_TRACE_FILE",
        "FGSIM_PIPE_SUMMARY_FILE",
        "FGSIM_PIPE_TRACE_KERNEL",
        "FGSIM_PIPE_TRACE_SM",
        "FGSIM_PIPE_TRACE_WARPS",
        "FGSIM_PIPE_TRACE_CYCLE_START",
        "FGSIM_PIPE_TRACE_CYCLE_END",
        "PTX_SIM_USE_PTX_FILE",
        "PTX_SIM_KERNELFILE",
        "GPGPUSIM_SELECTED_PTX_OVERRIDE",
    ]:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    return env


def parse_sim_stdout(stdout: str) -> Dict[str, Any]:
    cyc_matches = re.findall(r"gpu_tot_sim_cycle\s*=\s*(\d+)", stdout)
    insn_matches = re.findall(r"gpu_tot_sim_insn\s*=\s*(\d+)", stdout)
    if not cyc_matches or not insn_matches:
        raise RuntimeError(f"Missing gpu_tot_sim_cycle / gpu_tot_sim_insn in simulator output:\n{stdout[-1500:]}")
    hpwl_m = re.search(
        r"HPWL_RESULT\s+workload=(\S+)\s+order=(\S+)\s+axes=(\S+)\s+nets=(\d+)\s+pins=(\d+)\s+"
        r"grid=(\d+)\s+block=(\d+)\s+preprocess_us=([\d.eE+-]+)\s+gpu_total=([\d.eE+-]+)\s+"
        r"cpu_total=([\d.eE+-]+)\s+max_abs_err=([\d.eE+-]+)\s+mismatches=(\d+)\s+status=(\S+)",
        stdout,
    )
    if not hpwl_m:
        raise RuntimeError(f"Missing HPWL_RESULT line in simulator output:\n{stdout[-1500:]}")
    return {
        "gpu_tot_sim_cycle": int(cyc_matches[-1]),
        "gpu_tot_sim_insn": int(insn_matches[-1]),
        "workload": hpwl_m.group(1),
        "order": hpwl_m.group(2),
        "axes": hpwl_m.group(3),
        "nets": int(hpwl_m.group(4)),
        "pins": int(hpwl_m.group(5)),
        "grid": int(hpwl_m.group(6)),
        "block": int(hpwl_m.group(7)),
        "preprocess_us": float(hpwl_m.group(8)),
        "gpu_total": float(hpwl_m.group(9)),
        "cpu_total": float(hpwl_m.group(10)),
        "max_abs_err": float(hpwl_m.group(11)),
        "mismatches": int(hpwl_m.group(12)),
        "status": hpwl_m.group(13),
    }


def run_single_sim(
    run_name: str,
    sim_lib_dir: str,
    netlist_file: str,
    order: str,
    axes: str,
    block_size: int,
    trace_mode: str,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    run_dir = os.path.join(TRACES_DIR, f"{run_name}_{trace_mode}")
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy2(SIM_CONFIG, os.path.join(run_dir, "gpgpusim.config"))

    manifest_path = os.path.join(run_dir, "manifest.json")
    env_vars = dict(extra_env or {})
    trace_path = os.path.join(run_dir, "trace.tsv")
    summary_path = os.path.join(run_dir, "summary.json")
    if trace_mode != "OFF":
        if trace_mode != "SUMMARY_ONLY":
            env_vars["FGSIM_PIPE_TRACE_FILE"] = trace_path
        env_vars["FGSIM_PIPE_SUMMARY_FILE"] = summary_path

    env = build_sim_env(sim_lib_dir, env_vars)
    cmd = [
        HARNESS,
        "--netlist",
        os.path.join(NETLIST_DIR, netlist_file),
        "--order",
        order,
        "--axes",
        axes,
        "--block-size",
        str(block_size),
        "--manifest-out",
        manifest_path,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True)
    wall_sec = time.perf_counter() - t0
    with open(os.path.join(run_dir, "sim_stdout.log"), "w") as f:
        f.write(proc.stdout)
    if proc.stderr:
        with open(os.path.join(run_dir, "sim_stderr.log"), "w") as f:
            f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Run {run_name}_{trace_mode} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    parsed = parse_sim_stdout(proc.stdout)
    parsed["run_dir"] = run_dir
    parsed["run_name"] = run_name
    parsed["trace_mode"] = trace_mode
    parsed["wall_sec"] = wall_sec
    parsed["manifest_path"] = manifest_path
    parsed["trace_path"] = trace_path if os.path.exists(trace_path) else ""
    parsed["summary_path"] = summary_path if os.path.exists(summary_path) else ""
    parsed["trace_bytes"] = os.path.getsize(trace_path) if os.path.exists(trace_path) else 0
    parsed["summary_bytes"] = os.path.getsize(summary_path) if os.path.exists(summary_path) else 0
    return parsed


def convert_and_validate_run(run_info: Dict[str, Any]) -> Dict[str, Any]:
    run_dir = run_info["run_dir"]
    viz_dir = os.path.join(run_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    cmd = [
        sys.executable,
        CONVERTER,
        "--trace",
        run_info["trace_path"],
        "--summary",
        run_info["summary_path"],
        "--manifest",
        run_info["manifest_path"],
        "--out-dir",
        viz_dir,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Converter failed for {run_dir}:\n{proc.stdout}\n{proc.stderr}")

    kanata_path = os.path.join(viz_dir, "pipeline.kanata")
    warp_pb = os.path.join(viz_dir, "pprof_warp_slots.pb.gz")
    stall_pb = os.path.join(viz_dir, "pprof_stall_attribution.pb.gz")
    metrics_path = os.path.join(viz_dir, "metrics.json")
    timeline_path = os.path.join(viz_dir, "warp_timeline.json")

    # Validate Kanata with upstream CLI
    k_proc = subprocess.run(
        ["node", KONATA_CLI, "--jsonl", kanata_path],
        input="wait\noverview\nstatus\n",
        capture_output=True,
        text=True,
    )
    if k_proc.returncode != 0:
        raise RuntimeError(f"konata-cli failed for {kanata_path}:\n{k_proc.stdout}\n{k_proc.stderr}")
    konata_msgs = [json.loads(line) for line in k_proc.stdout.strip().splitlines() if line.strip()]
    overview = next((m for m in konata_msgs if m.get("command") == "overview"), None)
    wait_msg = next((m for m in konata_msgs if m.get("command") == "wait"), None)
    if not overview or not overview.get("ok"):
        raise RuntimeError(f"Konata overview failed for {kanata_path}: {konata_msgs}")
    ov_state = overview.get("state", {})
    if ov_state.get("warningCount", -1) != 0:
        raise RuntimeError(f"Konata reported non-zero warnings for {kanata_path}: {overview}")
    if ov_state.get("instructionCount", 0) <= 0:
        raise RuntimeError(f"Konata reported 0 instructions for {kanata_path}: {overview}")

    # Validate both pprof files with go tool pprof -top
    pprof_tops: Dict[str, str] = {}
    for label, pb_path in [("warp_slots", warp_pb), ("stall_attribution", stall_pb)]:
        p_proc = subprocess.run(
            ["go", "tool", "pprof", "-top", pb_path],
            capture_output=True,
            text=True,
        )
        if p_proc.returncode != 0 or "Showing nodes accounting for" not in p_proc.stdout:
            raise RuntimeError(f"go tool pprof failed on {pb_path}:\n{p_proc.stdout}\n{p_proc.stderr}")
        pprof_tops[label] = p_proc.stdout

    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    with open(timeline_path, "r") as f:
        timeline = json.load(f)

    ov_range = ov_state.get("range", {})
    run_info["viz_dir"] = viz_dir
    run_info["kanata_path"] = kanata_path
    run_info["kanata_bytes"] = os.path.getsize(kanata_path)
    run_info["pprof_warp_bytes"] = os.path.getsize(warp_pb)
    run_info["pprof_stall_bytes"] = os.path.getsize(stall_pb)
    run_info["konata_overview"] = {
        "ok": bool(overview.get("ok")),
        "instructionCount": int(ov_state.get("instructionCount", 0)),
        "warningCount": int(ov_state.get("warningCount", 0)),
        "cycleMin": int(ov_range.get("begin", 0)),
        "cycleMax": int(ov_range.get("end", 0)),
        "totalInstructions": int(overview.get("result", {}).get("totalInstructions", 0)),
    }
    run_info["konata_wait"] = wait_msg
    run_info["pprof_tops"] = pprof_tops
    run_info["metrics"] = metrics
    run_info["timeline"] = timeline
    return run_info


def verify_micro_ground_truth(uniform_run: Dict[str, Any], skewed_run: Dict[str, Any]) -> Dict[str, Any]:
    u_tl = uniform_run["timeline"]["warps"].get("0", [])
    s_tl = skewed_run["timeline"]["warps"].get("0", [])

    # Check global LD instructions in pin loop (op == "LD", space == "GLOBAL")
    u_glds = [e for e in u_tl if e["op"] == "LD" and e["space"] == "GLOBAL"]
    s_glds = [e for e in s_tl if e["op"] == "LD" and e["space"] == "GLOBAL"]

    # In micro_uniform (32 nets x degree 2): loop body loads x[flat_netpin[j]] and flat_netpin[j].
    # Every pin-loop global load must be full-warp (32/32, 0xffffffff), and 0 tail 1-lane global loads!
    u_full_glds = [e for e in u_glds if e["active_cnt"] == 32 and e["active_mask"] == "0xffffffff"]
    u_tail_glds = [e for e in u_glds if e["active_cnt"] == 1]

    # In micro_skewed (31 nets x deg 2 + lane 31 x deg 18):
    # Iterations 1..2 execute with 32/32 (0xffffffff); iterations 3..18 execute with 1/32 (0x80000000, lane 31 only).
    s_full_glds = [e for e in s_glds if e["active_cnt"] == 32 and e["active_mask"] == "0xffffffff"]
    s_tail_glds = [e for e in s_glds if e["active_cnt"] == 1 and e["active_mask"] == "0x80000000"]

    assert len(u_full_glds) > 0 and len(u_tail_glds) == 0, (
        f"Unexpected micro_uniform LD masks: full={len(u_full_glds)}, tail={len(u_tail_glds)}"
    )
    assert len(s_full_glds) > 0 and len(s_tail_glds) >= 16, (
        f"Expected >=16 lane-31 (0x80000000) tail global loads in micro_skewed, got "
        f"full={len(s_full_glds)}, tail={len(s_tail_glds)}, all_glds={[(e['active_cnt'], e['active_mask']) for e in s_glds]}"
    )

    # Check Konata dependency arrows and GMEM REQ/RESP pairing in trace.tsv
    for label, run in [("micro_uniform", uniform_run), ("micro_skewed", skewed_run)]:
        kstats = run["metrics"]["kanata_stats"]
        assert kstats["kanata_dep_edges"] > 0, f"{label} has 0 dependency edges"
        assert kstats["trace_gmem_reqs"] > 0 and kstats["trace_gmem_resps"] > 0, (
            f"{label} missing GMEM_REQ/GMEM_RESP: {kstats}"
        )

    return {
        "micro_uniform_global_loads_total": len(u_glds),
        "micro_uniform_full_32_loads": len(u_full_glds),
        "micro_uniform_lane31_tail_loads": len(u_tail_glds),
        "micro_skewed_global_loads_total": len(s_glds),
        "micro_skewed_full_32_loads": len(s_full_glds),
        "micro_skewed_lane31_0x80000000_tail_loads": len(s_tail_glds),
        "micro_uniform_dep_edges": uniform_run["metrics"]["kanata_stats"]["kanata_dep_edges"],
        "micro_skewed_dep_edges": skewed_run["metrics"]["kanata_stats"]["kanata_dep_edges"],
    }


def main() -> None:
    os.makedirs(TRACES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sim_lib_dir = find_flashgpu_lib_dir()
    print(f"Using FlashGPU-Sim lib dir: {sim_lib_dir}")

    # Verify ldd resolution picks FlashGPU-Sim's libcudart.so.12
    ldd_env = build_sim_env(sim_lib_dir)
    ldd_proc = subprocess.run(["ldd", HARNESS], env=ldd_env, capture_output=True, text=True, check=True)
    if sim_lib_dir not in ldd_proc.stdout:
        raise RuntimeError(f"HARNESS did not resolve FlashGPU-Sim libcudart.so.12!\n{ldd_proc.stdout}")
    print("Verified dynamic libcudart linkage to FlashGPU-Sim.")

    # 1. Run all 5 core configurations (both OFF and ON for exact 0-cycle verification)
    configs = [
        ("micro_uniform", "micro_uniform.json", "original", "x", 32,
         {"FGSIM_PIPE_TRACE_KERNEL": "1", "FGSIM_PIPE_TRACE_SM": "-1", "FGSIM_PIPE_TRACE_WARPS": "-1"}),
        ("micro_skewed", "micro_skewed.json", "original", "x", 32,
         {"FGSIM_PIPE_TRACE_KERNEL": "1", "FGSIM_PIPE_TRACE_SM": "-1", "FGSIM_PIPE_TRACE_WARPS": "-1"}),
        ("balanced_512_orig", "balanced_512.json", "original", "xy", 512,
         {"FGSIM_PIPE_TRACE_KERNEL": "1", "FGSIM_PIPE_TRACE_SM": "-1", "FGSIM_PIPE_TRACE_WARPS": "-1"}),
        ("skewed_512_orig", "skewed_512.json", "original", "xy", 512,
         {"FGSIM_PIPE_TRACE_KERNEL": "1", "FGSIM_PIPE_TRACE_SM": "-1", "FGSIM_PIPE_TRACE_WARPS": "-1"}),
        ("skewed_512_grouped", "skewed_512.json", "degree_grouped", "xy", 512,
         {"FGSIM_PIPE_TRACE_KERNEL": "1", "FGSIM_PIPE_TRACE_SM": "-1", "FGSIM_PIPE_TRACE_WARPS": "-1"}),
    ]

    runs: Dict[str, Dict[str, Any]] = {}
    off_runs: Dict[str, Dict[str, Any]] = {}
    for name, nl, order, axes, blk, trace_env in configs:
        print(f"Running {name} OFF...")
        r_off = run_single_sim(name, sim_lib_dir, nl, order, axes, blk, "OFF")
        assert r_off["status"] == "PASS" and r_off["mismatches"] == 0, r_off
        assert r_off["max_abs_err"] <= 1e-4, r_off
        off_runs[name] = r_off

        print(f"Running {name} ON...")
        r_on = run_single_sim(name, sim_lib_dir, nl, order, axes, blk, "ON", trace_env)
        assert r_on["status"] == "PASS" and r_on["mismatches"] == 0, r_on
        assert r_on["max_abs_err"] <= 1e-4, r_on
        assert r_on["gpu_tot_sim_cycle"] == r_off["gpu_tot_sim_cycle"], (
            f"CYCLE PERTURBATION in {name}: ON={r_on['gpu_tot_sim_cycle']} != OFF={r_off['gpu_tot_sim_cycle']}"
        )
        assert r_on["gpu_tot_sim_insn"] == r_off["gpu_tot_sim_insn"], (
            f"INSN PERTURBATION in {name}: ON={r_on['gpu_tot_sim_insn']} != OFF={r_off['gpu_tot_sim_insn']}"
        )
        print(f"Converting & validating {name}...")
        convert_and_validate_run(r_on)
        runs[name] = r_on
        m = r_on["metrics"]
        print(
            f"  {name}: tot_cycles={r_on['gpu_tot_sim_cycle']} k1_cycles={m['target_kernel_cycles']} "
            f"simt_eff={m['simt_efficiency']*100:.2f}% gmem_stalls={m['stall_dep_gmem_cycles']} "
            f"kanata_insts={m['kanata_stats']['kanata_instructions']} warnings={r_on['konata_overview']['warningCount']}"
        )

    # Verify Gate 1 equivalence between skewed_512_orig and skewed_512_grouped
    hpwl_diff = abs(runs["skewed_512_orig"]["gpu_total"] - runs["skewed_512_grouped"]["gpu_total"])
    assert hpwl_diff <= 1e-3, f"Order equivalence failed: diff={hpwl_diff}"

    # Verify Gate 3 micro-benchmarks
    gate3_info = verify_micro_ground_truth(runs["micro_uniform"], runs["micro_skewed"])
    print("Gate 3 micro-benchmark verification passed:", gate3_info)

    # 2. Overhead & bounded-window benchmark on skewed_512 (original, xy, block=512)
    # Inspect active SM for skewed_512_orig so BOUNDED_TRACE targets the active SM
    active_sm = int(runs["skewed_512_orig"]["metrics"]["per_warp"][0]["sm_id"])
    overhead_specs = [
        ("OFF", None),
        ("SUMMARY_ONLY", {"FGSIM_PIPE_TRACE_KERNEL": "1"}),
        ("BOUNDED_TRACE", {
            "FGSIM_PIPE_TRACE_KERNEL": "1",
            "FGSIM_PIPE_TRACE_SM": str(active_sm),
            "FGSIM_PIPE_TRACE_WARPS": "0,1",
            "FGSIM_PIPE_TRACE_CYCLE_END": "5000",
        }),
        ("FULL_TRACE", {
            "FGSIM_PIPE_TRACE_KERNEL": "-1",
            "FGSIM_PIPE_TRACE_SM": "-1",
            "FGSIM_PIPE_TRACE_WARPS": "-1",
            "FGSIM_PIPE_TRACE_CYCLE_END": "0",
        }),
    ]
    overhead_results: List[Dict[str, Any]] = []
    base_cyc = off_runs["skewed_512_orig"]["gpu_tot_sim_cycle"]
    base_insn = off_runs["skewed_512_orig"]["gpu_tot_sim_insn"]
    for mode_label, extra in overhead_specs:
        print(f"Running overhead mode skewed_512_overhead_{mode_label}...")
        r = run_single_sim(
            "skewed_512_overhead", sim_lib_dir, "skewed_512.json", "original", "xy", 512, mode_label, extra
        )
        assert r["status"] == "PASS" and r["mismatches"] == 0
        assert r["gpu_tot_sim_cycle"] == base_cyc and r["gpu_tot_sim_insn"] == base_insn, (
            f"Zero-perturbation failed in overhead {mode_label}: {(r['gpu_tot_sim_cycle'], r['gpu_tot_sim_insn'])} != {(base_cyc, base_insn)}"
        )
        if mode_label in ("BOUNDED_TRACE", "FULL_TRACE"):
            convert_and_validate_run(r)
        overhead_results.append({
            "mode": mode_label,
            "wall_sec": round(r["wall_sec"], 4),
            "gpu_tot_sim_cycle": r["gpu_tot_sim_cycle"],
            "gpu_tot_sim_insn": r["gpu_tot_sim_insn"],
            "trace_bytes": r["trace_bytes"],
            "summary_bytes": r["summary_bytes"],
            "kanata_bytes": r.get("kanata_bytes", 0),
            "pprof_warp_bytes": r.get("pprof_warp_bytes", 0),
            "pprof_stall_bytes": r.get("pprof_stall_bytes", 0),
        })
    base_wall = overhead_results[0]["wall_sec"]
    for row in overhead_results:
        row["wall_ratio_vs_off"] = round(row["wall_sec"] / base_wall, 3) if base_wall > 0 else 1.0

    # 3. Write comparison_table.csv
    csv_path = os.path.join(RESULTS_DIR, "comparison_table.csv")
    csv_cols = [
        "workload", "order", "axes", "num_nets", "num_pins", "preprocess_us",
        "gpu_tot_sim_cycle", "gpu_tot_sim_insn", "target_kernel_cycles", "target_kernel_insn",
        "active_warps", "issued_warp_insts", "active_lane_slots", "inactive_lane_slots",
        "exited_lane_slots", "simt_efficiency_pct", "inactive_lane_pct",
        "warp_lifetime_min", "warp_lifetime_median", "warp_lifetime_max", "warp_lifetime_skew_ratio",
        "stall_cycles_total", "stall_dep_gmem_cycles", "stall_dep_alu_cycles", "stall_dep_other_cycles",
        "stall_res_cycles", "stall_not_selected_cycles", "stall_ibuf_empty_cycles",
        "ldst_stalls_total", "ldst_coal_stall_cycles", "ldst_bk_conf_cycles", "ldst_mshr_stall_cycles",
        "gmem_load_insts", "gmem_load_sectors", "sectors_per_gmem_load",
        "gmem_l1_hits", "gmem_l1_misses", "gmem_l1_hit_reserved", "gmem_l1_hit_rate_pct",
        "kanata_instructions", "kanata_dep_edges", "kanata_warnings",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for name, _, _, _, _, _ in configs:
            r = runs[name]
            m = r["metrics"]
            w.writerow({
                "workload": name,
                "order": m["order"],
                "axes": m["axes"],
                "num_nets": m["num_nets"],
                "num_pins": m["num_pins"],
                "preprocess_us": round(r["preprocess_us"], 3),
                "gpu_tot_sim_cycle": r["gpu_tot_sim_cycle"],
                "gpu_tot_sim_insn": r["gpu_tot_sim_insn"],
                "target_kernel_cycles": m["target_kernel_cycles"],
                "target_kernel_insn": m["target_kernel_insn"],
                "active_warps": m["active_warps"],
                "issued_warp_insts": m["issued_warp_insts"],
                "active_lane_slots": m["active_lane_slots"],
                "inactive_lane_slots": m["inactive_lane_slots"],
                "exited_lane_slots": m["exited_lane_slots"],
                "simt_efficiency_pct": round(m["simt_efficiency"] * 100.0, 2),
                "inactive_lane_pct": round(m["inactive_lane_fraction"] * 100.0, 2),
                "warp_lifetime_min": m["warp_lifetime_min"],
                "warp_lifetime_median": m["warp_lifetime_median"],
                "warp_lifetime_max": m["warp_lifetime_max"],
                "warp_lifetime_skew_ratio": round(m["warp_lifetime_skew_ratio"], 2),
                "stall_cycles_total": m["stall_cycles_total"],
                "stall_dep_gmem_cycles": m["stall_dep_gmem_cycles"],
                "stall_dep_alu_cycles": m["stall_dep_alu_cycles"],
                "stall_dep_other_cycles": m["stall_dep_other_cycles"],
                "stall_res_cycles": m["stall_res_cycles"],
                "stall_not_selected_cycles": m["stall_not_selected_cycles"],
                "stall_ibuf_empty_cycles": m["stall_ibuf_empty_cycles"],
                "ldst_stalls_total": m["ldst_stalls_total"],
                "ldst_coal_stall_cycles": m["ldst_coal_stall_cycles"],
                "ldst_bk_conf_cycles": m["ldst_bk_conf_cycles"],
                "ldst_mshr_stall_cycles": m["ldst_mshr_stall_cycles"],
                "gmem_load_insts": m["gmem_load_insts"],
                "gmem_load_sectors": m["gmem_load_sectors"],
                "sectors_per_gmem_load": round(m["sectors_per_gmem_load"], 3),
                "gmem_l1_hits": m["gmem_l1_hits"],
                "gmem_l1_misses": m["gmem_l1_misses"],
                "gmem_l1_hit_reserved": m["gmem_l1_hit_reserved"],
                "gmem_l1_hit_rate_pct": round(m["gmem_l1_hit_rate"] * 100.0, 2),
                "kanata_instructions": m["kanata_stats"]["kanata_instructions"],
                "kanata_dep_edges": m["kanata_stats"]["kanata_dep_edges"],
                "kanata_warnings": r["konata_overview"]["warningCount"],
            })

    # 4. Save verification_report.json (compact summary without huge timelines)
    verif = {
        "gate1_functional_and_order_equivalence": {
            "passed": True,
            "skewed_512_orig_vs_grouped_hpwl_diff": hpwl_diff,
            "max_abs_err_across_runs": max(r["max_abs_err"] for r in runs.values()),
        },
        "gate2_zero_cycle_perturbation": {
            "passed": True,
            "pairs": {
                k: {
                    "off_cycle": off_runs[k]["gpu_tot_sim_cycle"],
                    "on_cycle": runs[k]["gpu_tot_sim_cycle"],
                    "off_insn": off_runs[k]["gpu_tot_sim_insn"],
                    "on_insn": runs[k]["gpu_tot_sim_insn"],
                }
                for k in runs
            },
            "overhead_modes": overhead_results,
        },
        "gate3_microbenchmark_ground_truth": gate3_info,
        "gate4_konata_and_pprof_cli": {
            "passed": True,
            "konata": {
                k: runs[k]["konata_overview"] for k in runs
            },
            "pprof_top_samples": {
                k: runs[k]["pprof_tops"] for k in runs
            },
        },
        "workloads": {
            k: {
                "run_dir": runs[k]["run_dir"],
                "viz_dir": runs[k]["viz_dir"],
                "preprocess_us": runs[k]["preprocess_us"],
                "gpu_total": runs[k]["gpu_total"],
                "cpu_total": runs[k]["cpu_total"],
                "gpu_tot_sim_cycle": runs[k]["gpu_tot_sim_cycle"],
                "gpu_tot_sim_insn": runs[k]["gpu_tot_sim_insn"],
                "trace_bytes": runs[k]["trace_bytes"],
                "summary_bytes": runs[k]["summary_bytes"],
                "kanata_bytes": runs[k]["kanata_bytes"],
                "pprof_warp_bytes": runs[k]["pprof_warp_bytes"],
                "pprof_stall_bytes": runs[k]["pprof_stall_bytes"],
                "metrics": runs[k]["metrics"],
            }
            for k in runs
        },
    }
    verif_path = os.path.join(RESULTS_DIR, "verification_report.json")
    with open(verif_path, "w") as f:
        json.dump(verif, f, indent=2)
    print(f"\nALL 4 VERIFICATION GATES PASSED!\nWrote {csv_path}\nWrote {verif_path}")


if __name__ == "__main__":
    main()
