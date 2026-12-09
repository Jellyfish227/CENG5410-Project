#!/usr/bin/env python3
"""Compile verification, simulation, conversion, and phenomenon validation
for the 4 targeted FlashGPU-Sim pipeline micro-benchmarks."""

import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLASHGPU_ROOT = os.environ.get("FLASHGPU_ROOT", "/home/antigravity/FlashGPU-Sim")
CUDA_ROOT = os.environ.get("CUDA_ROOT", "/home/antigravity/cuda_root")
BINARY = os.path.join(REPO_ROOT, "workloads", "pipeline_microbench")
SIM_CONFIG = os.path.join(REPO_ROOT, "sim_config", "gpgpusim.config")
CONVERTER = os.path.join(REPO_ROOT, "tools", "trace_to_viz.py")
KONATA_CLI = os.environ.get("KONATA_CLI", "/home/antigravity/Konata/dist-cli/konata-cli.js")
TRACES_DIR = os.path.join(REPO_ROOT, "traces")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def find_flashgpu_lib_dir() -> str:
    candidates = sorted(
        glob.glob(os.path.join(FLASHGPU_ROOT, "lib", "gcc-*", "cuda-*", "release"))
    )
    for c in candidates:
        if os.path.exists(os.path.join(c, "libcudart.so")):
            so12 = os.path.join(c, "libcudart.so.12")
            if not os.path.exists(so12):
                os.symlink("libcudart.so", so12)
            return c
    raise RuntimeError(
        f"Could not find FlashGPU-Sim release libcudart.so under {FLASHGPU_ROOT}/lib"
    )


def build_sim_env(
    sim_lib_dir: str, extra_env: Optional[Dict[str, str]] = None
) -> Dict[str, str]:
    env = os.environ.copy()
    old_ld = env.get("LD_LIBRARY_PATH", "")
    ld_parts = [
        p
        for p in old_ld.split(":")
        if p and CUDA_ROOT not in p and FLASHGPU_ROOT not in p
    ]
    env["LD_LIBRARY_PATH"] = ":".join([sim_lib_dir] + ld_parts)
    env["CUDA_INSTALL_PATH"] = CUDA_ROOT
    env["PTXAS_CUDA_INSTALL_PATH"] = CUDA_ROOT
    env["CUOBJDUMP_SIM_FILE"] = "jj"
    old_path = env.get("PATH", "")
    cuda_bin = os.path.join(CUDA_ROOT, "bin")
    path_parts = [p for p in old_path.split(":") if p and p != cuda_bin]
    env["PATH"] = ":".join([cuda_bin] + path_parts)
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
        raise RuntimeError(
            f"Missing gpu_tot_sim_cycle / gpu_tot_sim_insn:\n{stdout[-1500:]}"
        )
    res_m = re.search(
        r"MICROBENCH_RESULT\s+case=(\S+)\s+grid=(\d+)\s+block=(\d+)\s+"
        r"max_abs_err=([\d.eE+-]+)\s+mismatches=(\d+)\s+status=(\S+)",
        stdout,
    )
    if not res_m:
        raise RuntimeError(f"Missing MICROBENCH_RESULT:\n{stdout[-1500:]}")
    return {
        "gpu_tot_sim_cycle": int(cyc_matches[-1]),
        "gpu_tot_sim_insn": int(insn_matches[-1]),
        "case": res_m.group(1),
        "grid": int(res_m.group(2)),
        "block": int(res_m.group(3)),
        "max_abs_err": float(res_m.group(4)),
        "mismatches": int(res_m.group(5)),
        "status": res_m.group(6),
    }


def run_case(
    case_name: str,
    sim_lib_dir: str,
    run_dir: str,
    trace_on: bool,
) -> Dict[str, Any]:
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy2(SIM_CONFIG, os.path.join(run_dir, "gpgpusim.config"))

    manifest_path = os.path.join(run_dir, "manifest.json")
    trace_path = os.path.join(run_dir, "trace.tsv")
    summary_path = os.path.join(run_dir, "summary.json")
    extra_env: Dict[str, str] = {}
    if trace_on:
        extra_env = {
            "FGSIM_PIPE_TRACE_FILE": trace_path,
            "FGSIM_PIPE_SUMMARY_FILE": summary_path,
            "FGSIM_PIPE_TRACE_KERNEL": "1",
            "FGSIM_PIPE_TRACE_SM": "-1",
            "FGSIM_PIPE_TRACE_WARPS": "-1",
        }
    env = build_sim_env(sim_lib_dir, extra_env)
    cmd = [BINARY, "--case", case_name, "--manifest-out", manifest_path]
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
            f"{case_name} (trace={trace_on}) failed rc={proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    parsed = parse_sim_stdout(proc.stdout)
    parsed.update(
        {
            "run_dir": run_dir,
            "wall_sec": round(wall_sec, 4),
            "manifest_path": manifest_path,
            "trace_path": trace_path,
            "summary_path": summary_path,
        }
    )
    return parsed


def convert_and_validate(case_name: str, run_info: Dict[str, Any]) -> Dict[str, Any]:
    run_dir = run_info["run_dir"]
    viz_dir = os.path.join(run_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    proc = subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Converter failed for {case_name}:\n{proc.stdout}\n{proc.stderr}")

    kanata_path = os.path.join(viz_dir, "pipeline.kanata")
    warp_pb = os.path.join(viz_dir, "pprof_warp_slots.pb.gz")
    stall_pb = os.path.join(viz_dir, "pprof_stall_attribution.pb.gz")
    metrics_path = os.path.join(viz_dir, "metrics.json")

    k_proc = subprocess.run(
        ["node", KONATA_CLI, "--jsonl", kanata_path],
        input="wait\noverview\nstatus\n",
        capture_output=True,
        text=True,
    )
    if k_proc.returncode != 0:
        raise RuntimeError(f"konata-cli failed for {case_name}:\n{k_proc.stdout}\n{k_proc.stderr}")
    konata_msgs = [json.loads(ln) for ln in k_proc.stdout.splitlines() if ln.strip()]
    overview = next((m for m in konata_msgs if m.get("command") == "overview"), None)
    if not overview or not overview.get("ok"):
        raise RuntimeError(f"Konata overview failed for {case_name}: {konata_msgs}")
    ov_state = overview.get("state", {})
    assert ov_state.get("warningCount", -1) == 0, f"{case_name} warnings: {overview}"
    assert ov_state.get("instructionCount", 0) > 0, f"{case_name} 0 instructions: {overview}"

    for pb_path in (warp_pb, stall_pb):
        p_proc = subprocess.run(
            ["go", "tool", "pprof", "-top", pb_path],
            capture_output=True,
            text=True,
        )
        if p_proc.returncode != 0 or "Showing nodes accounting for" not in p_proc.stdout:
            raise RuntimeError(f"pprof failed on {pb_path}:\n{p_proc.stdout}\n{p_proc.stderr}")

    with open(run_info["summary_path"], "r") as f:
        summary = json.load(f)
    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    # Check raw trace & summary phenomenon invariants
    trace_lines = []
    with open(run_info["trace_path"], "r") as f:
        for line in f:
            if not line.startswith("#") and line.strip():
                trace_lines.append(line.rstrip("\n").split("\t"))

    exec_units = {cols[7] for cols in trace_lines if cols[0] == "EXEC_START"}
    stall_reasons = {
        (cols[7], cols[8]) for cols in trace_lines if cols[0] == "STALL"
    }
    ldst_reasons = {cols[7] for cols in trace_lines if cols[0] == "LDST_STALL"}

    warps = summary.get("warps", [])
    stall_dep_sfu = sum(int(w.get("stall_dep_sfu_cycles", 0)) for w in warps)
    stall_dep_shared = sum(int(w.get("stall_dep_shared_cycles", 0)) for w in warps)
    stall_dep_barrier = sum(int(w.get("stall_dep_barrier_cycles", 0)) for w in warps)
    stall_dep_alu = metrics["stall_dep_alu_cycles"]
    stall_dep_gmem = metrics["stall_dep_gmem_cycles"]

    if case_name == "dep_chain_ilp":
        assert "X_SFU" in exec_units, f"dep_chain_ilp missing X_SFU in EXEC_START: {exec_units}"
        assert (stall_dep_alu + stall_dep_sfu) > 0, (
            f"dep_chain_ilp missing ALU/SFU stalls: alu={stall_dep_alu}, sfu={stall_dep_sfu}"
        )
        assert metrics["kanata_stats"]["kanata_dep_edges"] >= 20, metrics["kanata_stats"]
    elif case_name == "mem_coalesced":
        assert metrics["sectors_per_gmem_load"] <= 6.0, metrics
        assert metrics["gmem_l1_misses"] > 0 and metrics["gmem_l1_hits"] > 0, metrics
    elif case_name == "mem_strided_gather":
        assert metrics["sectors_per_gmem_load"] >= 16.0, metrics
        assert metrics["ldst_coal_stall_cycles"] > 0, f"ldst_reasons={ldst_reasons} metrics={metrics}"
        assert metrics["gmem_l1_misses"] > 0 and stall_dep_gmem > 0, metrics
    elif case_name == "smem_bank_barrier":
        assert stall_dep_barrier > 0, f"missing barrier stall: warps={warps}"
        assert metrics["ldst_bk_conf_cycles"] > 0, f"missing BK_CONF: ldst_reasons={ldst_reasons}"
        assert stall_dep_shared > 0, f"missing SMEM scoreboard stall: stall_reasons={stall_reasons}"

    # Gzip raw trace.tsv -> trace.tsv.gz and clean ephemeral logs
    gz_path = run_info["trace_path"] + ".gz"
    with open(run_info["trace_path"], "rb") as src_f:
        with gzip.open(gz_path, "wb", compresslevel=6) as dst_f:
            shutil.copyfileobj(src_f, dst_f)
    os.remove(run_info["trace_path"])
    for tmp_name in ("sim_stdout.log", "sim_stderr.log", "gpgpusim.config"):
        p = os.path.join(run_dir, tmp_name)
        if os.path.exists(p):
            os.remove(p)

    # Clean up FlashGPU-Sim scratch files inside run_dir if any
    for extra_pat in ("_cuobjdump_*", "_app_cuda_version_*", "*.ptx"):
        for p in glob.glob(os.path.join(run_dir, extra_pat)):
            if os.path.isfile(p):
                os.remove(p)

    ov_range = ov_state.get("range", {})
    return {
        "case": case_name,
        "run_dir": os.path.relpath(run_dir, REPO_ROOT),
        "gpu_tot_sim_cycle": run_info["gpu_tot_sim_cycle"],
        "gpu_tot_sim_insn": run_info["gpu_tot_sim_insn"],
        "target_kernel_cycles": metrics["target_kernel_cycles"],
        "max_abs_err": run_info["max_abs_err"],
        "mismatches": run_info["mismatches"],
        "issued_warp_insts": metrics["issued_warp_insts"],
        "simt_efficiency": round(metrics["simt_efficiency"], 6),
        "stall_dep_gmem_cycles": stall_dep_gmem,
        "stall_dep_alu_cycles": stall_dep_alu,
        "stall_dep_sfu_cycles": stall_dep_sfu,
        "stall_dep_shared_cycles": stall_dep_shared,
        "stall_dep_barrier_cycles": stall_dep_barrier,
        "ldst_coal_stall_cycles": metrics["ldst_coal_stall_cycles"],
        "ldst_bk_conf_cycles": metrics["ldst_bk_conf_cycles"],
        "gmem_load_insts": metrics["gmem_load_insts"],
        "gmem_load_sectors": metrics["gmem_load_sectors"],
        "sectors_per_gmem_load": round(metrics["sectors_per_gmem_load"], 3),
        "gmem_l1_hits": metrics["gmem_l1_hits"],
        "gmem_l1_misses": metrics["gmem_l1_misses"],
        "exec_units_observed": sorted(exec_units),
        "konata_instructions": int(ov_state["instructionCount"]),
        "konata_warnings": int(ov_state["warningCount"]),
        "konata_cycle_range": [int(ov_range.get("begin", 0)), int(ov_range.get("end", 0))],
        "kanata_dep_edges": int(metrics["kanata_stats"]["kanata_dep_edges"]),
        "trace_gz_bytes": os.path.getsize(gz_path),
        "kanata_bytes": os.path.getsize(kanata_path),
    }


def main() -> None:
    os.makedirs(TRACES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sim_lib_dir = find_flashgpu_lib_dir()
    print(f"Using FlashGPU-Sim lib dir: {sim_lib_dir}")

    ldd_env = build_sim_env(sim_lib_dir)
    ldd_proc = subprocess.run(["ldd", BINARY], env=ldd_env, capture_output=True, text=True, check=True)
    if sim_lib_dir not in ldd_proc.stdout:
        raise RuntimeError(f"pipeline_microbench did not link to FlashGPU-Sim libcudart.so.12!\n{ldd_proc.stdout}")

    cases = [
        "dep_chain_ilp",
        "mem_coalesced",
        "mem_strided_gather",
        "smem_bank_barrier",
    ]
    report_cases: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="fgsim_off_") as off_root:
        for case_name in cases:
            print(f"\n=== [{case_name}] Running OFF ===")
            r_off = run_case(
                case_name, sim_lib_dir, os.path.join(off_root, case_name), trace_on=False
            )
            assert r_off["status"] == "PASS" and r_off["mismatches"] == 0, r_off
            assert r_off["max_abs_err"] <= 1e-4, r_off

            print(f"=== [{case_name}] Running ON ===")
            on_dir = os.path.join(TRACES_DIR, f"tc_{case_name}_ON")
            r_on = run_case(case_name, sim_lib_dir, on_dir, trace_on=True)
            assert r_on["status"] == "PASS" and r_on["mismatches"] == 0, r_on
            assert r_on["max_abs_err"] <= 1e-4, r_on
            assert r_on["gpu_tot_sim_cycle"] == r_off["gpu_tot_sim_cycle"], (
                f"CYCLE PERTURBATION {case_name}: ON={r_on['gpu_tot_sim_cycle']} != OFF={r_off['gpu_tot_sim_cycle']}"
            )
            assert r_on["gpu_tot_sim_insn"] == r_off["gpu_tot_sim_insn"], (
                f"INSN PERTURBATION {case_name}: ON={r_on['gpu_tot_sim_insn']} != OFF={r_off['gpu_tot_sim_insn']}"
            )

            print(f"=== [{case_name}] Converting & verifying invariants ===")
            summary_row = convert_and_validate(case_name, r_on)
            summary_row["zero_perturbation_verified"] = True
            report_cases.append(summary_row)
            print("  PASS:", json.dumps(summary_row, indent=2))

    out_path = os.path.join(RESULTS_DIR, "microbench_verification.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "flashgpu_lib_dir": sim_lib_dir,
                "cases": report_cases,
            },
            f,
            indent=2,
        )
    print(f"\nAll 4 microbenchmarks verified cleanly -> {out_path}")


if __name__ == "__main__":
    main()
