# diff_useful_skew

Code, experiment scripts and measured results for the paper
**Level-Parallel Differentiable Useful-Skew Optimization of Fixed Clock Trees**.

The method optimizes useful skew on a fixed clock tree with a differentiable
timing model. Its forward and backward passes go through the tree level by
level and process all nodes of a level in parallel. There is a C++/OpenMP
implementation and a PyTorch GPU trainer.

The problem is ICCAD 2026 CAD Contest Problem D, *Timing Fixing by Useful Skew*:
insert and size buffers in a given clock tree to remove setup and hold
violations at the lowest area cost. The flow:

1. **Load and build** the clock tree, the buffer library and the timing reports
   (`src/structure`).
2. **Topology optimization**: buffer insertion is relaxed into a differentiable
   timing graph (soft buffer counts, log-sum-exp slack) and trained with Adam
   (`src/diff_flow`).
3. **Sizing**: buffer types are optimized the same way. An interpolated
   type model runs first, then a probabilistic one restarts from its result.
4. **Projection** of the trained solution to discrete buffers, checked for
   legality (`src/legality`).
5. **Area recovery** (chain greedy) and a final **timing cleanup** that retypes
   buffers and inserts single buffers on the worst remaining paths
   (`src/heuristic`).

Steps 2 and 3 can run on the CPU (OpenMP) or be handed to the GPU trainer
(`gpu/train.py`), which replays the same schedule in fp64 PyTorch.

## Data

The contest problem statement, testcases (`testcase0`–`testcase4`,
`benchmark*`), official checker and leaderboard are owned by the contest
organizers and are **not included**. Get them from the contest and place each
testcase directory (`clk_tree.structure`, `buf.lib`, `SS_delay.rpt`,
`FF_delay.rpt`) in the repository root.

`make testcase-description` writes the small worked example from the problem
statement to `testcase0/`, which is enough to check that the build works.

## Hardware and environment

All experiments in the paper ran on one host with a 64-core (128-thread) AMD
EPYC 9575F CPU and one NVIDIA GeForce RTX 5090 GPU. The GPU implementation uses
PyTorch 2.11 with CUDA 12.8. End-to-end runtimes include file I/O.

| component | version used for the paper |
|---|---|
| CPU | AMD EPYC 9575F, 1 socket, 64 cores / 128 threads, 1 NUMA node, 256 MiB L3 |
| Memory | 314 GiB |
| GPU | NVIDIA GeForce RTX 5090 (32 GB), driver 575.57.08; one GPU per run |
| OS | Ubuntu 24.04.2 LTS, Linux 6.8 |
| C++ | g++ 13.3.0, GNU make 4.3; flags `-std=c++17 -pthread -Ofast -fopenmp` (no `-march`) |
| Python | 3.12.3; PyTorch 2.11.0 (CUDA 12.8 build), NumPy 2.5.4, Matplotlib 3.11.2 |

CPU timings in the paper use 64 OpenMP threads pinned to the 64 physical cores
(`taskset -c 0-63`, `OMP_PROC_BIND=close OMP_PLACES=cores`). The GPU trainer
computes in fp64 and runs in PyTorch's deterministic mode. More detail is in
`paper_experiments/ENVIRONMENT.md`.

**Minimum to run.** The CPU flow needs Linux, a C++17 compiler with OpenMP and
GNU make; it has no other dependencies. The GPU flow also needs an NVIDIA GPU
with a CUDA driver, Python 3.12 and the packages in `requirements.txt`. Other
GPUs should work but were not tested, and runtimes will differ from the paper.

## Build

```sh
./build.sh            # C++ flow: ./cadd0037
./build.sh --gpu      # also creates .venv/ with PyTorch for the GPU trainer
./build.sh --all      # also the profiling binary and the C++ unit tests
```

`build.sh --gpu` installs `requirements.txt` with pip. If pip picks a PyTorch
wheel for a different CUDA version, point it at the CUDA 12.8 wheels:
`PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128 ./build.sh --gpu`.
`make` alone also builds `./cadd0037`.

## Running

```sh
./run.sh testcase0                                            # CPU flow, contest time budget
CUDA_VISIBLE_DEVICES=0 ./run.sh --mode gpu benchmark16        # GPU flow, research schedule
CUDA_VISIBLE_DEVICES=0 ./run.sh --mode gpu-contest benchmark16  # GPU flow, 600 s contest limit
OMP_NUM_THREADS=64 ./run.sh --mode cpu-research benchmark16   # research schedule on the CPU
```

`run.sh` takes one or more testcase directories. It writes
`out/<mode>/<case>.structure` and the run log `out/<mode>/<case>.log`, and prints
the exit code, wall time and score of each case.

| mode | what runs |
|---|---|
| `cpu` (default) | `./cadd0037`, the C++/OpenMP flow under the contest time budget |
| `gpu` | every optimization stage on the GPU, research schedule, no deadline |
| `gpu-contest` | the GPU flow under the 600 s contest limit |
| `cpu-research` | the `gpu` mode's research schedule, trained by the C++/OpenMP engine; the CPU baseline of the speedup study |

Research mode uses the unpruned graph, the full epoch schedule and no time
budget. The underlying commands are `./cadd0037 <case> <out>` and
`gpu/run_flow.sh <case> <out>` (with `FLOW_MODE` and `DEVICE`). Stage times are
logged as `[TIME] stage=...` lines. `run_all.sh` runs `./cadd0037` on every
testcase directory and prints score, legality and runtime.

### Main settings

All settings are environment variables.

| variable | default | effect |
|---|---|---|
| `OMP_NUM_THREADS` | 8 (cap) | OpenMP team size; `1` gives the serial reference |
| `TIME_LIMIT_SEC` | 570 | finish target for the CPU binary (contest limit 600 s including I/O) |
| `TOPOLOGY_EPOCHS`, `SIZING_EPOCHS`, `SIZING_INTERP_EPOCHS` | schedule | epoch counts; `TOPOLOGY_EPOCHS=0` skips topology |
| `TOPOLOGY_CONNECTION_PRUNE` | `adaptive` (`full` in `run_flow.sh`) | auxiliary-buffer slot pruning: `adaptive`, `legacy`, `full` |
| `AREA_RECOVERY` | on | `none` disables area recovery |
| `TIMING_CLEANUP` | on | `none` disables the final cleanup |
| `TIMING_CLEANUP_INSERT` | 1 | `0` allows retype moves only |
| `TIMING_CLEANUP_MAX_MOVES` | 200 | accepted cleanup moves |
| `TIMING_CLEANUP_MAX_SINKS` | 2000 | subtree size searched first (0 = no limit) |
| `GPU_TRAINER_ARGS` | | extra `gpu/train.py` options, e.g. `--nondeterministic` |

**Time budget (CPU binary).** Each stage gets a share of the time actually
left, capped by its own limit (`TOPOLOGY_TIME_LIMIT_SEC`, `SIZING_TIME_LIMIT_SEC`,
`AREA_RECOVERY_TIME_LIMIT_SEC`, `TIMING_CLEANUP_TIME_LIMIT_SEC`). The reserve
for the final build, validation and write is measured at start-up (pin it with
`FINALIZE_RESERVE_SEC`), and the optimizer stops before an epoch it predicts
will not fit.

**Timing cleanup.** It repeatedly takes the worst remaining setup or hold path
and tries, on the branches below the launch/capture common ancestor, to retype
a buffer or insert one buffer above a capture-side cell. A move is accepted
only if it improves worst slack, then total negative slack, then area.

**Parallelism and determinism.** Forward, backward and Adam use OpenMP on
large graphs and stay serial on small ones. In our runs, CPU results were
identical for 1 to 64 threads. The GPU trainer runs in PyTorch's deterministic
mode unless `--nondeterministic` is passed.

## Tests

```sh
make test-lse test-timing-cleanup test-schedule test-connection-pruning
# export a timing snapshot (default point topology_interp:0; list more with TIMING_EXPORT_AT=<stage>:<epoch>,...)
TIMING_EXPORT_DIR=snap TIMING_EXPORT_EXIT=1 ./cadd0037 testcase4 /tmp/out.structure
.venv/bin/python gpu/test_golden.py snap/topology_interp_e0   # GPU model vs the C++ engine, one epoch
```

## Results

| file | contents |
|---|---|
| `gpu/RESULTS.md` | GPU flow under the 600 s contest limit vs the leaderboard's best results |
| `gpu/ABLATION.md` | ablation study of the GPU flow (`gpu/ablation.sh`) |
| `paper_experiments/README.md` | CPU-vs-GPU speedup study: thread scaling, throughput, full flow, determinism, per-level profiles |
| `speedup_out/`, `speedup_rerun/` | per-run metadata and summary tables from `gpu/speedup.sh` |

Raw run logs are not included. The tables, CSV files and figures are.

## Repository layout

```
src/                 C++ flow (structure I/O, differentiable timing, legality, heuristics)
gpu/                 PyTorch trainer, run scripts, speedup and ablation harnesses, plots
tests/               C++ unit tests
tools/               testcase generators, PyTorch check
paper_experiments/   speedup-study scripts, tables, figures; cpu_profile/ is src/ with per-level timers
speedup_out/         speedup harness output (metadata, CSV, figures)
speedup_rerun/       reruns of runs that overlapped background load
```

## License

MIT, see `LICENSE`. The license covers this repository's code only, not the
contest data.
