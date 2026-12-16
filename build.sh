#!/usr/bin/env bash
#
# build.sh -- build everything needed to run the flow.
#
# Usage:
#   ./build.sh              # C++ binary ./cadd0037 (CPU flow)
#   ./build.sh --gpu        # also the Python venv in .venv/ for the GPU trainer
#   ./build.sh --profile    # also the per-level profiling binary (paper_experiments/cpu_profile)
#   ./build.sh --test       # also build and run the C++ unit tests
#   ./build.sh --all        # all of the above
#
# Environment: JOBS (parallel make jobs, default: all CPUs), PYTHON (default python3),
# CXX / OPENMP_FLAGS are passed through to make (OPENMP_FLAGS= builds without OpenMP).

set -euo pipefail
cd "$(dirname "$0")"

GPU=0 PROFILE=0 TEST=0
for arg in "$@"; do
    case $arg in
        --gpu) GPU=1 ;;
        --profile) PROFILE=1 ;;
        --test) TEST=1 ;;
        --all) GPU=1 PROFILE=1 TEST=1 ;;
        -h|--help) sed -n '3,14p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done
JOBS=${JOBS:-$(nproc)}
PYTHON=${PYTHON:-python3}

need() { command -v "$1" >/dev/null || { echo "ERROR: $1 not found ($2)" >&2; exit 1; }; }
need "${CXX:-g++}" "a C++17 compiler with OpenMP is required"
need make "GNU make is required"

echo "== C++ flow: ./cadd0037"
make -j"$JOBS"

if [ $TEST = 1 ]; then
    echo "== C++ unit tests"
    make test-lse test-timing-cleanup test-schedule test-connection-pruning
fi

if [ $PROFILE = 1 ]; then
    echo "== profiling binary: paper_experiments/cpu_profile/cadd0037"
    make -C paper_experiments/cpu_profile -j"$JOBS"
fi

if [ $GPU = 1 ]; then
    echo "== Python environment: .venv/"
    need "$PYTHON" "Python 3.12 was used for the paper"
    [ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
    .venv/bin/python - <<'EOF'
import torch
print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no CUDA device visible; the GPU flow will not run (DEVICE=cpu still works)")
EOF
fi

echo "== done"
