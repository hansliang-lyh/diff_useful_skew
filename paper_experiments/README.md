# CPU vs GPU speedup study

This directory has the measurements behind the paper's CPU-vs-GPU comparison:
the C++/OpenMP trainer against the PyTorch fp64 GPU trainer, on the same
schedule and the same timing graph. Every number here was computed from run
logs by `make_summary.py` and `make_level_tables.py`. The raw logs are not
included.

**Reference.** Speedups are relative to the CPU with **64 threads** (one per
physical core) unless labelled otherwise.

**Setup.** One AMD EPYC 9575F (64 cores, 128 SMT threads, 1 NUMA node), one
NVIDIA RTX 5090, g++ 13.3 `-Ofast -fopenmp`, PyTorch 2.11 in fp64. The GPU
trainer ran in deterministic mode except in the determinism study. Details are
in `ENVIRONMENT.md`.

**Schedules.**
- *Short*: 300 topology and 600 sizing iterations (300 interp + 300 prob),
  used for timing.
- *Full*: the research-mode schedule of `gpu/run_flow.sh`, used for end-to-end
  time and final quality.

## Files

| file | contents |
|---|---|
| `table_threads.csv`, `fig_thread_scaling.pdf` | thread sweep, 1–64 threads (GPU shown loop-only) |
| `table_throughput.csv`, `fig_time_vs_paths.pdf` | short schedule, 13 cases × 3 runs, ms/iteration |
| `table_full.csv`, `fig_full_breakdown.pdf` | full schedule, 13 cases, per-stage time and score |
| `table_determinism.csv`, `determinism/` | GPU deterministic vs nondeterministic, hashes of every stage result |
| `level_profile/*.csv`, `fig_per_level.pdf` | per-level and per-section time inside one training epoch |
| `contamination.csv`, `contamination_rerun.csv` | background CPU load sampled during each run |
| `ENVIRONMENT.md` | machine and software versions |

In `table_throughput.csv`, the `all_original` rows are all original runs and
the `clean` rows replace runs that overlapped background load with reruns.
In `table_full.csv`, `original` and `rerun` are separate rows.

## Results

1. **Throughput** (short schedule, median ms/iteration, clean rows). The GPU
   is slower than 64 threads on the eight smallest cases, up to benchmark7:
   topology speedup 0.03×–0.28× with start-up, 0.04×–0.35× loop only. From
   benchmark16 on, the GPU is faster:
   - topology 1.25×–2.00× with start-up (1.51×–2.34× loop only)
   - sizing 1.84×–3.04× with start-up (2.45×–3.79× loop only)

   For both stages the crossover lies between benchmark7 (272,637 timing paths)
   and benchmark16 (1,239,906).
2. **Full schedule, end to end** (64-thread CPU / GPU, reruns used for
   benchmark16–19):

   | case | CPU (s) | GPU (s) |
   |---|---:|---:|
   | benchmark16 | 454.9 | 243.2 |
   | benchmark17 | 1158.0 | 422.0 |
   | benchmark18 | 1113.1 | 406.5 |
   | benchmark19 | 1429.6 | 507.6 |
   | benchmark20 | 1356.5 | 487.8 |

   Only the CPU runs of benchmark17–20 exceed 600 s. On the smallest cases the
   CPU is much faster (testcase1: 5.4 s vs 90.5 s). Optimization-only time
   (topology + sizing) is in the same table.
3. **Final quality** (full schedule). CPU and GPU scores differ by at most
   0.0017 per case. Totals over 13 cases: 23.2826 (CPU) and 23.2801 (GPU).
   - For testcase4 and benchmark16, trajectory comparisons place the divergence
     at zero-slack ties in the log-sum-exp gate. One GPU epoch started from a
     CPU state matches it to 2e-11 when the ties are pinned. The first tie is at
     epoch 10 (testcase4 topology) and epoch 0 (benchmark16 topology).
   - For the other cases, the cause of the score difference was not traced.
4. **Determinism** (GPU, benchmark16 and benchmark19, 3 runs per setting). In
   every setting all 3 runs gave identical hashes for every stage's result and
   for the final output. Deterministic and nondeterministic results differ on
   benchmark16 and are identical on benchmark19.

   Loop ms/iteration, deterministic vs nondeterministic:

   | case | topology | sizing interp | sizing prob |
   |---|---|---|---|
   | benchmark16 | 48.8 vs 38.1 | 21.0 vs 16.9 | 26.4 vs 19.9 |
   | benchmark19 | 98.0 vs 83.9 | 41.1 vs 35.3 | 53.6 vs 44.7 |

   Two cases with three runs each show repeatability; they do not prove it in
   general.
5. **Why the CPU stops scaling** (benchmark19 topology, 64 threads,
   232 ms/iteration). Three serial sections (the TNS/WNS slack scan and two
   serial log-sum-exp passes) take 36.1 of 232.1 ms (15.5%). The share is
   34.2 of 147.5 ms (23%) on sizing and 0.82 of 3.93 ms (21%) on testcase4
   topology. These sections are slower per call with 64 threads than with 1
   (9.7/7.1/6.8 ms rise to 12.8/11.3/12.0 ms), so they do not shrink as threads
   are added.

   The parallel sections scale between 5× (zero_grad, 99 → 20 ms) and about
   22× (top-down level sweep), with Adam at 12×. The level sweeps are not the
   limit. Limited memory bandwidth would explain the weak scaling of the
   memory-heavy sections, but no hardware counters were measured, so this is a
   hypothesis.
6. **Why the GPU is slow on small cases.** One topology epoch issues 8,383
   device operations on testcase4 and 10,832 on benchmark19 (40 vs 48 levels),
   although benchmark19 has 28× more paths. The cost is therefore mostly fixed
   per level: a level takes about 0.11 ms on the GPU at every width up to about
   10^4 nodes, against about 0.003 ms for the narrowest levels on 64 CPU threads.

   Summed kernel time is 15.3 of 31.7 ms on testcase4 (48%) and 80.8 of
   95.6 ms on benchmark19 (84%). The backward pass is 61% (testcase4) and 64%
   (benchmark19) of the GPU epoch, measured as a whole.
7. **Profiling overhead.** The CPU timers changed epoch time by −2.7% to
   +2.4%, with 14 of 18 rows within 2%. The GPU per-level synchronization added
   0.3–3.2 ms per epoch, at most 16% (benchmark16 sizing interp, 20.3 → 23.5 ms).
   Both sets of totals are in `level_profile/`.

## Limitations

- **Background load.** The machine was shared. A sampler logged other
  processes above 50% CPU every ~28 s (short bursts can be missed). Runs that
  overlapped heavy background load were rerun into `../speedup_rerun/`, and all
  14 reruns reproduced the original scores. The worst case, GPU benchmark17
  throughput run 1 (topology interp stage 45.5 s, 29.4 s on rerun), is replaced
  in the `clean` rows. The benchmark18 and benchmark19 full reruns and the CPU
  benchmark17 full rerun still overlapped a single-core background job. Its
  effect was not isolated. Each run is listed in `contamination*.csv`.
- **128 SMT threads are excluded.** A 128-thread run (2 threads per core, all
  logical CPUs pinned) took 315.5 / 515.0 / 660.2 s on testcase4 / benchmark16
  / benchmark19, against 5.2 / 96.1 / 282.8 s at 64 threads. It ran under
  background load, so contention and the SMT setting cannot be separated. The
  `cpu128` rows of `table_threads.csv` are marked not usable.
- **CPU scores depend on the thread count beyond 64.** benchmark19 scored
  1.77701 at 128 threads and 1.77739 at 1–64 threads. benchmark16 and testcase4
  match exactly. The cause was not traced.
- **Thread-sweep GPU column.** In the thread sweep the GPU runs were pinned to
  32 CPUs. The testcase4 GPU topology value with start-up (70.5 ms/iteration)
  includes 11 s of extra start-up, so use the loop-only value (32.0 ms) or the
  throughput table.
- **Profile scope.** The CPU per-level profile times the backward pass as a
  whole. The schedule constants are held at epoch 0. The GPU profile runs on
  the CPU run's exported graph. `fig_per_level.pdf` shows topology forward
  sweeps only, and its GPU values include synchronization.

## Reproducing

Run on an idle machine, one experiment at a time, with the testcases in the
repository root. `gpu/speedup.sh` refuses to time when the load average is
above `LOAD_MAX=8`.

```sh
# Thread sweep, throughput and full schedule (outputs in speedup_out/)
CUDA_VISIBLE_DEVICES=0 gpu/speedup.sh speedup_out threads
CUDA_VISIBLE_DEVICES=0 CPU_THREADS=64 gpu/speedup.sh speedup_out throughput
CUDA_VISIBLE_DEVICES=0 CPU_THREADS=64 gpu/speedup.sh speedup_out full
.venv/bin/python gpu/speedup_table.py speedup_out

# Reruns of single runs (CASES and REPEATS select them)
CASES="benchmark17 benchmark18" REPEATS=1 CUDA_VISIBLE_DEVICES=0 CPU_THREADS=64 \
  gpu/speedup.sh speedup_rerun throughput

# 128 SMT threads
SWEEP_THREADS=128 CUDA_VISIBLE_DEVICES=0 gpu/speedup.sh speedup_out threads

# Determinism (GPU only; writes determinism/)
paper_experiments/run_determinism.sh

# Per-level profile, CPU side: build the instrumented copy, then per case and mode
make -C paper_experiments/cpu_profile
paper_experiments/run_cpu_profile.sh <threads> <0|2> <case> <log>   # PROF_MODE 0 = epoch total, 2 = every section and level

# Per-level profile, GPU side: export the CPU state at epoch 0 of each stage,
# then time one GPU epoch on it
TIMING_EXPORT_DIR=exports/<case> TIMING_EXPORT_AT=topology_interp:0,sizing_interp:0,sizing_prob:0 \
  TIMING_EXPORT_EXIT=1 DEVICE=cpu TOPOLOGY_EPOCHS=300 SIZING_EPOCHS=600 SIZING_INTERP_EPOCHS=300 \
  OMP_NUM_THREADS=64 gpu/run_flow.sh <case> /tmp/out.structure
.venv/bin/python paper_experiments/gpu_level_profile.py exports/<case>/<stage>_e0 <case> <stage> \
  paper_experiments/level_profile/gpu_levels.csv

# Tables and figures (need the run logs)
cd paper_experiments && ../.venv/bin/python make_level_tables.py && ../.venv/bin/python make_summary.py
```

The 64-thread runs were pinned with `taskset -c 0-63` and
`OMP_PROC_BIND=close OMP_PLACES=cores`; `gpu/speedup.sh` does this itself.
