#!/usr/bin/env bash
#
# CPU-vs-GPU speedup study for the paper. Every run is research mode
# (gpu/run_flow.sh: unpruned graph, no deadline), so CPU and GPU execute the
# same schedule on the same graph; only the trainer differs. Runs are strictly
# sequential: timing is only meaningful on an otherwise idle machine.
#
# Phases (pick one per call; results resume, so a phase can be re-run):
#   threads     CPU thread sweep (1/8/16/32/64) vs GPU, short schedule,
#               on SWEEP_CASES. Picks the CPU baseline that is fair to compare.
#   throughput  all 13 cases, CPU at CPU_THREADS vs GPU, short schedule,
#               REPEATS runs each: ms/epoch per stage.
#   full        all 13 cases, CPU at CPU_THREADS vs GPU, full schedule, one
#               run each (deterministic): end-to-end time and final score.
#
# Short schedule: TOPOLOGY_EPOCHS=SHORT_TOPO, SIZING_EPOCHS=SHORT_SIZING
# (sizing split into equal interp + prob halves via SIZING_INTERP_EPOCHS).
#
# CPU_ONLY=1 runs only the CPU configurations and skips the GPU probe: the CPU
# baselines take hours on b17-b20, so they can run while the GPU is unavailable.
#
# Usage: CUDA_VISIBLE_DEVICES=0 gpu/speedup.sh <out_dir> <phase>
#        then: .venv/bin/python gpu/speedup_table.py <out_dir>
#
# Each run writes <out>/<phase>/<config>/<case>.r<k>.log and a .meta file with
# the machine state (load average before/after, CPU, GPU, git revision).
# Each run waits up to LOAD_WAIT s for the 1-minute load average to drop to
# LOAD_MAX, then is refused unless FORCE=1, and flagged in the table either way.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?usage: gpu/speedup.sh <out_dir> <threads|throughput|full>}
PHASE=${2:?usage: gpu/speedup.sh <out_dir> <threads|throughput|full>}

ALL_CASES="testcase0 testcase1 testcase2 testcase3 testcase4 benchmark3 benchmark7 benchmark13 benchmark16 benchmark17 benchmark18 benchmark19 benchmark20"
CASES=${CASES:-$ALL_CASES}
SWEEP_CASES=${SWEEP_CASES:-"testcase4 benchmark16 benchmark19"}
SWEEP_THREADS=${SWEEP_THREADS:-"1 8 16 32 64"}
CPU_THREADS=${CPU_THREADS:-32}          # set from the threads phase
SHORT_TOPO=${SHORT_TOPO:-300}
SHORT_SIZING=${SHORT_SIZING:-600}
REPEATS=${REPEATS:-3}
LOAD_MAX=${LOAD_MAX:-8}
LOAD_WAIT=${LOAD_WAIT:-1800}            # max seconds to wait for the load to drop
FORCE=${FORCE:-0}
PHYS_CORES=$(lscpu -p=CORE | grep -v '^#' | sort -un | wc -l)

load1() { cut -d' ' -f1 /proc/loadavg; }

# The GPU probe runs once per call. A hung NVIDIA driver leaves the probe in
# uninterruptible sleep, so it is detached and given up on after 60 s rather
# than letting every GPU run hang.
gpu_ok() {
    local f; f=$(mktemp)
    ( "$ROOT/.venv/bin/python" -c "import torch; torch.cuda.init(); print(torch.cuda.get_device_name(0))" > "$f" 2>&1 & )
    for _ in $(seq 60); do
        [ -s "$f" ] && break
        sleep 1
    done
    if grep -q . "$f" && ! grep -qi "error\|Traceback" "$f"; then GPU_NAME=$(tail -1 "$f"); rm -f "$f"; return 0; fi
    echo "GPU probe failed or hung (driver problem?): $(cat "$f")" >&2; rm -f "$f"; return 1
}

# run_one <config> <case> <rep> <threads> <device> [extra env...]
run_one() {
    local cfg=$1 case=$2 rep=$3 threads=$4 device=$5; shift 5
    local dir="$OUT/$PHASE/$cfg" log meta
    mkdir -p "$dir"
    log="$dir/$case.r$rep.log"; meta="$dir/$case.r$rep.meta"
    if [ -f "$log" ] && grep -q "stage=total" "$log"; then return 0; fi   # resume

    # Our own previous run leaves the 1-minute load high: wait for it to decay.
    local before waited=0; before=$(load1)
    while [ "$FORCE" != 1 ] && [ "$waited" -lt "$LOAD_WAIT" ] &&
          awk -v l="$before" -v m="$LOAD_MAX" 'BEGIN{exit !(l > m)}'; do
        sleep 10; waited=$((waited + 10)); before=$(load1)
    done
    if awk -v l="$before" -v m="$LOAD_MAX" 'BEGIN{exit !(l > m)}' && [ "$FORCE" != 1 ]; then
        echo "load average $before > LOAD_MAX=$LOAD_MAX: refusing to time on a busy machine (FORCE=1 to override)" >&2
        exit 2
    fi

    # Pin the OpenMP team to distinct physical cores (no SMT siblings).
    local cpus="0-$((threads - 1))"
    [ "$threads" -gt "$PHYS_CORES" ] && cpus="0-$(($(nproc) - 1))"
    local work="$ROOT/gpu_work/speedup/$PHASE/$cfg/$case"
    local start end
    start=$(date +%s.%N)
    (cd "$ROOT" && env "$@" DEVICE="$device" OMP_NUM_THREADS="$threads" \
        OMP_PROC_BIND=close OMP_PLACES=cores GPU_TRAINER_WORKDIR="$work" \
        taskset -c "$cpus" gpu/run_flow.sh "$case" "$dir/$case.r$rep.structure" > "$log" 2>&1)
    local rc=$?
    end=$(date +%s.%N)
    cat > "$meta" <<EOF
config=$cfg
case=$case
repeat=$rep
device=$device
threads=$threads
cpus=$cpus
env=$*
exit_code=$rc
wall_sec=$(echo "$end - $start" | bc)
load_before=$before
load_after=$(load1)
date=$(date -Is)
host=$(hostname)
cpu=$(lscpu | sed -n 's/^Model name: *//p')
gpu=${GPU_NAME:-}
git=$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet || echo -dirty)
EOF
    rm -rf "$work" "$dir/$case.r$rep.structure"
    echo "$(date +%T) $PHASE $cfg $case r$rep rc=$rc $(grep -o 'stage=total.*time_sec=[0-9.]*' "$log" | grep -o 'time_sec=.*') load=$before"
}

SHORT_ENV=(TOPOLOGY_EPOCHS="$SHORT_TOPO" SIZING_EPOCHS="$SHORT_SIZING" SIZING_INTERP_EPOCHS="$((SHORT_SIZING / 2))")

GPU_NAME=""
CPU_ONLY=${CPU_ONLY:-0}
if [ "$CPU_ONLY" = 1 ]; then
    run_gpu() { :; }
else
    gpu_ok || { echo "GPU unavailable: not starting (CPU_ONLY=1 runs the CPU baselines alone)." >&2; exit 1; }
    run_gpu() { run_one "$@"; }
fi
echo "GPU: $GPU_NAME   CPU threads baseline: $CPU_THREADS   load: $(load1)"

case $PHASE in
threads)
    for c in $SWEEP_CASES; do
        for t in $SWEEP_THREADS; do run_one "cpu$t" "$c" 1 "$t" cpu "${SHORT_ENV[@]}"; done
        run_gpu gpu "$c" 1 "$CPU_THREADS" gpu "${SHORT_ENV[@]}"
    done ;;
throughput)
    for r in $(seq "$REPEATS"); do
        for c in $CASES; do
            run_one "cpu$CPU_THREADS" "$c" "$r" "$CPU_THREADS" cpu "${SHORT_ENV[@]}"
            run_gpu gpu "$c" "$r" "$CPU_THREADS" gpu "${SHORT_ENV[@]}"
        done
    done ;;
full)
    for c in $CASES; do
        run_gpu gpu "$c" 1 "$CPU_THREADS" gpu
        run_one "cpu$CPU_THREADS" "$c" 1 "$CPU_THREADS" cpu
    done ;;
*) echo "unknown phase: $PHASE" >&2; exit 1 ;;
esac
