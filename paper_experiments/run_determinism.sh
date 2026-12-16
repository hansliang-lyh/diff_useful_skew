#!/usr/bin/env bash
# Determinism study: GPU deterministic vs nondeterministic, 3 runs each, short schedule.
# Same schedule, pinning and load check as gpu/speedup.sh, but keeps and hashes every
# stage's best_*.npy and the final output structure. GPU only: no CPU configuration runs.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/paper_experiments/determinism
THREADS=64 LOAD_MAX=8 LOAD_WAIT=1800
export CUDA_VISIBLE_DEVICES=0
load1() { cut -d' ' -f1 /proc/loadavg; }
for rep in 1 2 3; do
 for mode in det nondet; do
  args=""; [ $mode = nondet ] && args="--nondeterministic"
  for case in benchmark16 benchmark19; do
    d=$OUT/$mode/r$rep; mkdir -p "$d"; log=$d/$case.log
    if [ -f "$log" ] && grep -q stage=total "$log"; then continue; fi
    waited=0; before=$(load1)
    while [ $waited -lt $LOAD_WAIT ] && awk -v l=$before -v m=$LOAD_MAX 'BEGIN{exit !(l>m)}'; do sleep 10; waited=$((waited+10)); before=$(load1); done
    if awk -v l=$before -v m=$LOAD_MAX 'BEGIN{exit !(l>m)}'; then echo "load $before > $LOAD_MAX: stopping"; exit 2; fi
    work=$ROOT/gpu_work/paper_det/$mode/r$rep/$case; st=$d/$case.structure
    start=$(date +%s.%N)
    (cd "$ROOT" && env TOPOLOGY_EPOCHS=300 SIZING_EPOCHS=600 SIZING_INTERP_EPOCHS=300 DEVICE=gpu \
      GPU_TRAINER_ARGS="$args" OMP_NUM_THREADS=$THREADS OMP_PROC_BIND=close OMP_PLACES=cores \
      GPU_TRAINER_WORKDIR="$work" taskset -c 0-$((THREADS-1)) gpu/run_flow.sh "$case" "$st" > "$log" 2>&1)
    rc=$?; end=$(date +%s.%N)
    ( cd "$work" && for s in topology_interp sizing_interp sizing_prob; do
        for f in "$s"/best_*.npy; do [ -f "$f" ] && sha256sum "$f"; done; done
      cd "$d" && sha256sum "$case.structure" ) > "$d/$case.sha256" 2>&1
    cat > "$d/$case.meta" <<M
mode=$mode
repeat=$rep
case=$case
GPU_TRAINER_ARGS=$args
threads=$THREADS
cpus=0-$((THREADS-1))
schedule=TOPOLOGY_EPOCHS=300 SIZING_EPOCHS=600 SIZING_INTERP_EPOCHS=300
exit_code=$rc
wall_sec=$(echo "$end - $start" | bc)
load_before=$before
date=$(date -Is)
host=$(hostname)
git=$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet || echo -dirty)
M
    rm -rf "$work" "$st"
    echo "$(date +%T) det-study $mode r$rep $case rc=$rc hashes=$(wc -l < "$d/$case.sha256") $(grep -oE 'stage=total.*' "$log" | grep -oE 'time_sec=[0-9.]+') load=$before"
  done
 done
done
