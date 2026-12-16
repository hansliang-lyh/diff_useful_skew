#!/usr/bin/env bash
#
# Full flow with every optimization stage trained on the GPU (gpu/train.py).
# The C++ binary still parses, builds the graph, legalizes and writes; only
# DifferentiableFlow::run() is handed to the GPU trainer.
#
# Research defaults (each can be overridden from the environment):
#   - unpruned graph (TOPOLOGY_CONNECTION_PRUNE=full)
#   - full epoch schedule on every case (EPOCH_MODE=full)
#   - no CPU time budget and no watchdog for the optimization stages
#   - timing cleanup without a time or move limit
#
# FLOW_MODE=contest keeps the 600 s contest limit instead (see below).
#
# Usage: gpu/run_flow.sh <testcase_dir> <output_file>
#   CUDA_VISIBLE_DEVICES=2 gpu/run_flow.sh benchmark19 /tmp/b19.structure
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CASE=$(basename "${1%/}")

# Extra train.py options, e.g. GPU_TRAINER_ARGS="--setup-margin 0.01 --hold-margin 0.01"
export GPU_TRAINER="${GPU_TRAINER:-$ROOT/.venv/bin/python $ROOT/gpu/train.py ${GPU_TRAINER_ARGS:-}}"
# DEVICE=cpu: same research settings, but the C++ optimizer trains on the CPU
# (OpenMP, OMP_NUM_THREADS threads). Baseline for the CPU-vs-GPU speedup study.
if [ "${DEVICE:-gpu}" = cpu ]; then export GPU_TRAINER=""; fi
export GPU_TRAINER_WORKDIR="${GPU_TRAINER_WORKDIR:-$ROOT/gpu_work/$CASE}"
export TOPOLOGY_CONNECTION_PRUNE="${TOPOLOGY_CONNECTION_PRUNE:-full}"
export EPOCH_MODE="${EPOCH_MODE:-full}"

export TIMING_CLEANUP_MAX_MOVES="${TIMING_CLEANUP_MAX_MOVES:-100000}"

if [ "${FLOW_MODE:-research}" = contest ]; then
    # Contest rules: 600 s per case including I/O. Keep the binary's own budget
    # (585 s target, watchdog at 595 s, default stage caps); train.py compresses
    # each run's schedule to the deadline the C++ side hands it. Cleanup gets
    # 40 s (benchmark20 needs ~18 s on an idle machine).
    export TIMING_CLEANUP_TIME_LIMIT_SEC="${TIMING_CLEANUP_TIME_LIMIT_SEC:-40}"
else
    big=1000000
    export WATCHDOG_SEC="${WATCHDOG_SEC:-0}"
    # The total must exceed the stage caps: each stage's budget is what is left
    # after reserving the area-recovery + cleanup caps, so equal values leave 0.
    export TIME_LIMIT_SEC="${TIME_LIMIT_SEC:-$((10 * big))}"
    export TOPOLOGY_TIME_LIMIT_SEC="${TOPOLOGY_TIME_LIMIT_SEC:-$big}"
    export TOPOLOGY_INTERP_TIME_LIMIT_SEC="${TOPOLOGY_INTERP_TIME_LIMIT_SEC:-$big}"
    export SIZING_TIME_LIMIT_SEC="${SIZING_TIME_LIMIT_SEC:-$big}"
    export SIZING_INTERP_TIME_LIMIT_SEC="${SIZING_INTERP_TIME_LIMIT_SEC:-$big}"
    export TIMING_CLEANUP_TIME_LIMIT_SEC="${TIMING_CLEANUP_TIME_LIMIT_SEC:-$big}"
fi

exec "$ROOT/cadd0037" "$@"
