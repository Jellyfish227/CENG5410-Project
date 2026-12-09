#!/bin/bash
set -eo pipefail
ROOT=/research/d7/ascstd/qkduan25/arc_hw
cd "$ROOT"
export CUDA_INSTALL_PATH=/usr/local/cuda-12.8 OMP_NUM_THREADS=1
export PATH="$ROOT/deps/local/usr/bin:$PATH"
source FlashGPU-Sim/setup_environment >/dev/null
run() (
 k=$1
 name=trace_$k
 if [ "$k" = 0 ]; then name=baseline; fi
 d="$ROOT/results/split_sim_checked/$name"
 mkdir -p "$d"
 cp "$ROOT"/FlashGPU-Sim/configs/SM90_H100/* "$d/"
 cd "$d"
 if [ "$k" != 0 ]; then
 export ARC_TRACE_FILE="$d/events.tsv" ARC_TRACE_KERNEL=$k ARC_TRACE_SM=0 ARC_TRACE_WARP=0 ARC_TRACE_END=100000000
 export FGSIM_ISSUE_TRACE_FILE="$d/issue_text.log" FGSIM_ISSUE_TRACE_SM=0 FGSIM_ISSUE_TRACE_WARP=0 FGSIM_ISSUE_TRACE_MAX=10000000
 fi
 "$ROOT/bin/split_sim_checked" "$ROOT/data/hpwl_split/fft" "$d" > simulation.log 2>&1
)
pids=()
for k in 0 1 2 3; do run "$k" & pids+=("$!"); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
