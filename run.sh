#!/usr/bin/env bash
#
# run.sh -- run the flow on one or more testcases.
#
# Usage:
#   ./run.sh [--mode MODE] <testcase_dir> [<testcase_dir> ...]
#
# Modes:
#   cpu           C++/OpenMP flow under the contest time budget (default; ./cadd0037)
#   gpu           every optimization stage on the GPU, research schedule, no deadline
#   gpu-contest   GPU flow with the 600 s contest limit (FLOW_MODE=contest)
#   cpu-research  same research schedule as "gpu", trained by the C++/OpenMP engine
#                 (the CPU baseline of the speedup study)
#
# Output: out/<mode>/<case>.structure and out/<mode>/<case>.log (stderr of the run).
# The final score and stage times are printed from the log.
#
# Environment: OUT (output root, default out), OMP_NUM_THREADS (CPU threads; the binary
# caps its default at 8), CUDA_VISIBLE_DEVICES (GPU to use), plus every setting in README.md.
#
# Examples:
#   ./run.sh testcase0
#   OMP_NUM_THREADS=64 ./run.sh --mode cpu-research benchmark16
#   CUDA_VISIBLE_DEVICES=0 ./run.sh --mode gpu benchmark16 benchmark19

set -uo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)

MODE=cpu
CASES=()
while [ $# -gt 0 ]; do
    case $1 in
        --mode) MODE=${2:?--mode needs a value}; shift 2 ;;
        --mode=*) MODE=${1#--mode=}; shift ;;
        -h|--help) sed -n '3,24p' "$0"; exit 0 ;;
        *) CASES+=("$1"); shift ;;
    esac
done
[ ${#CASES[@]} -gt 0 ] || { sed -n '3,24p' "$0"; exit 2; }

case $MODE in
    cpu)          CMD=("$ROOT/cadd0037") ;;
    gpu)          CMD=(env FLOW_MODE=research DEVICE=gpu "$ROOT/gpu/run_flow.sh") ;;
    gpu-contest)  CMD=(env FLOW_MODE=contest DEVICE=gpu "$ROOT/gpu/run_flow.sh") ;;
    cpu-research) CMD=(env FLOW_MODE=research DEVICE=cpu "$ROOT/gpu/run_flow.sh") ;;
    *) echo "unknown mode: $MODE (cpu, gpu, gpu-contest, cpu-research)" >&2; exit 2 ;;
esac

[ -x "$ROOT/cadd0037" ] || { echo "ERROR: ./cadd0037 not built; run ./build.sh" >&2; exit 1; }
if [[ $MODE == gpu* ]] && [ ! -x "$ROOT/.venv/bin/python" ]; then
    echo "ERROR: .venv not found; run ./build.sh --gpu" >&2; exit 1
fi

OUTDIR=${OUT:-out}/$MODE
mkdir -p "$OUTDIR"
fail=0
for dir in "${CASES[@]}"; do
    dir=${dir%/}; name=$(basename "$dir")
    for f in clk_tree.structure buf.lib SS_delay.rpt FF_delay.rpt; do
        [ -f "$dir/$f" ] || { echo "$name: missing $dir/$f, skipped" >&2; fail=1; continue 2; }
    done
    out=$OUTDIR/$name.structure log=$OUTDIR/$name.log
    start=$(date +%s.%N)
    "${CMD[@]}" "$dir" "$out" > "$log" 2>&1
    rc=$?
    wall=$(awk -v s="$start" -v e="$(date +%s.%N)" 'BEGIN{printf "%.1f", e-s}')
    score=$(grep -oE 'score = [0-9.eE+-]+' "$log" | tail -1)
    echo "$name  mode=$MODE  rc=$rc  wall=${wall}s  ${score:-score=?}  -> $out"
    [ $rc = 0 ] || { fail=1; echo "  see $log" >&2; }
done
exit $fail
