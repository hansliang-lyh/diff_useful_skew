#!/usr/bin/env bash
# Per-level profile, CPU side: instrumented copy of the binary, same env as gpu/run_flow.sh DEVICE=cpu,
# short schedule, post-processing off (does not affect training).
# Usage: run_cpu_profile.sh <threads> <mode 0|2> <case> <log>
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
T=$1 MODE=$2 CASE=$3 LOG=$4
export GPU_TRAINER="" TOPOLOGY_CONNECTION_PRUNE=full EPOCH_MODE=full TIMING_CLEANUP_MAX_MOVES=100000
export WATCHDOG_SEC=0 TIME_LIMIT_SEC=10000000
for v in TOPOLOGY TOPOLOGY_INTERP SIZING SIZING_INTERP TIMING_CLEANUP; do export ${v}_TIME_LIMIT_SEC=1000000; done
export TOPOLOGY_EPOCHS=300 SIZING_EPOCHS=600 SIZING_INTERP_EPOCHS=300 TIMING_CLEANUP=0 AREA_RECOVERY=0
export OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores PROF_MODE=$MODE
OUT=$(mktemp); trap 'rm -f "$OUT"' EXIT
echo "# threads=$T mode=$MODE case=$CASE load=$(cut -d' ' -f1 /proc/loadavg) date=$(date -Is)" > "$LOG"
taskset -c 0-$((T-1)) paper_experiments/cpu_profile/cadd0037 "$CASE" "$OUT" >> "$LOG" 2>&1
echo "# rc=$? end=$(date -Is)" >> "$LOG"
