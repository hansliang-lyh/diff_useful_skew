#!/usr/bin/env bash
#
# Ablation study of the GPU flow (research mode: full schedule, no deadline, so
# results are deterministic and independent of machine load).
#
# Each configuration turns one component off; every run keeps only its log.
#   full              everything on (reference)
#   retype_only       timing cleanup without buffer insertion (TIMING_CLEANUP_INSERT=0)
#   no_area_recovery  skip the chain-greedy area recovery (AREA_RECOVERY=none)
#   no_sizing_prob    sizing = interp run only; no restart into the prob run (SIZING_EPOCHS=2500)
#   prob_only         one prob run per stage; no interp run, no restart (TYPE_MODEL=prob)
#   no_topology       skip the topology stage; sizing only (TOPOLOGY_EPOCHS=0)
#   pruned            adaptive connection pruning instead of the full graph
#   cpu_epochs        the CPU large-case schedule (400 / 1000+1000) on b17-b20
# "no cleanup" needs no run: cleanup is the last stage and its log line gives
# the exact before/after (gpu/ablation_table.py derives it from the full logs).
#
# Usage: gpu/ablation.sh <out_dir> [jobs]     e.g. CUDA_VISIBLE_DEVICES=0 gpu/ablation.sh /tmp/abl 3
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?usage: gpu/ablation.sh <out_dir> [jobs]}
JOBS=${2:-3}
mkdir -p "$OUT"

SMALL="testcase0 testcase1 testcase2 testcase3 testcase4 benchmark3 benchmark7 benchmark13"
LARGE="benchmark16 benchmark17 benchmark18 benchmark19 benchmark20"

declare -A ENV=(
    [full]=""
    [retype_only]="TIMING_CLEANUP_INSERT=0"
    [no_area_recovery]="AREA_RECOVERY=none"
    [no_sizing_prob]="SIZING_EPOCHS=2500"
    [prob_only]="TYPE_MODEL=prob"
    [no_topology]="TOPOLOGY_EPOCHS=0"
    [pruned]="TOPOLOGY_CONNECTION_PRUNE=adaptive"
    [cpu_epochs]="EPOCH_MODE=adaptive"
)
CONFIGS=${CONFIGS:-"full retype_only no_area_recovery no_sizing_prob prob_only no_topology pruned cpu_epochs"}

# Job list, largest cases first so the long runs do not end up last.
jobs_list() {
    for c in benchmark19 benchmark20 benchmark17 benchmark18 benchmark16 $SMALL; do
        for cfg in $CONFIGS; do
            if [ "$cfg" = cpu_epochs ] && [[ " $SMALL benchmark16 " == *" $c "* ]]; then continue; fi
            echo "$cfg $c"
        done
    done
}

run_one() {
    local cfg=$1 case=$2 dir="$OUT/$1"
    mkdir -p "$dir"
    [ -f "$dir/$case.log" ] && grep -q "stage=total" "$dir/$case.log" && return 0   # resume
    local work="$ROOT/gpu_work/ablation/$cfg/$case"
    (cd "$ROOT" && env ${ENV[$cfg]} GPU_TRAINER_WORKDIR="$work" \
        gpu/run_flow.sh "$case" "$dir/$case.structure" > "$dir/$case.log" 2>&1)
    rm -rf "$work" "$dir/$case.structure"
    echo "$(date +%T) $cfg $case $(grep -o 'time_sec=[0-9.]*' "$dir/$case.log" | tail -1)"
}
export -f run_one
export OUT ROOT
export ENV_DUMP=$(declare -p ENV)

jobs_list | xargs -P "$JOBS" -L 1 bash -c 'eval "$ENV_DUMP"; run_one "$@"' _
