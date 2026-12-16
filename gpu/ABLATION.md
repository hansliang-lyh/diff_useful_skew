# Ablation study of the GPU flow

Run 2026-11-19/20 with `CUDA_VISIBLE_DEVICES=0 gpu/ablation.sh <out> 3`, tabulated
with `python gpu/ablation_table.py <out>`. Research mode: full epoch schedule and
no deadline, so every run is deterministic and independent of machine load
(testcase2 reproduces the contest-mode score exactly). Each configuration turns
one component off; everything else is the reference `full` flow.

| configuration | what is removed | how |
|---|---|---|
| full | nothing (reference) | |
| no_cleanup | the final timing cleanup | derived from the full logs (cleanup is the last stage and logs its exact change) |
| retype_only | buffer insertion in the cleanup (retype moves only) | `TIMING_CLEANUP_INSERT=0` |
| no_area_recovery | chain-greedy area recovery | `AREA_RECOVERY=none` |
| no_sizing_prob | the sizing restart: interp run only, no prob run | `SIZING_EPOCHS=2500` |
| prob_only | the interp runs: one prob run per stage, no restart | `TYPE_MODEL=prob` |
| no_topology | the topology stage (sizing only) | `TOPOLOGY_EPOCHS=0` |
| pruned | the unpruned graph (adaptive connection pruning instead) | `TOPOLOGY_CONNECTION_PRUNE=adaptive` |
| cpu_epochs | the full schedule on b17-b20 (CPU large-case schedule 400 / 1000+1000 instead) | `EPOCH_MODE=adaptive` |

## Summary (13 cases)

| configuration | total score | Δ vs full | vs rank1 (23.2176) | cases with WNS < 0 | mean area ratio |
|---|---:|---:|---:|---:|---:|
| **full** | **23.2801** | | **+0.0625** | 0 | 0.3948 |
| no_cleanup | 23.1475 | −0.1326 | −0.0701 | 13 | 0.3945 |
| no_topology | 23.1605 | −0.1196 | −0.0571 | 5 | 0.4390 |
| prob_only | 23.1815 | −0.0986 | −0.0361 | 3 | 0.4351 |
| no_sizing_prob | 23.1890 | −0.0911 | −0.0286 | 0 | 0.4416 |
| retype_only | 23.2375 | −0.0426 | +0.0199 | 9 | 0.3947 |
| cpu_epochs | 23.2510 | −0.0291 | +0.0334 | 0 | 0.4098 |
| no_area_recovery | 23.2657 | −0.0144 | +0.0481 | 1 | 0.4021 |
| pruned | 23.2797 | −0.0004 | +0.0621 | 1 | 0.3924 |

(The full research-mode total, 23.2801, is 0.0027 above the contest-mode run in
`RESULTS.md`; the difference is b19/b20, whose topology schedule is compressed
there to meet the deadline.)

## Findings

1. **Timing cleanup is required to beat rank1** (−0.133). Without it every case
   keeps a small setup WNS (−0.0001 to −0.055 ns), and WNS is weighted 0.7 on a
   ratio, so a few ps cost more than the whole area advantage. Buffer insertion
   is most of it on b20 (retype only: −0.032 there) and on the cases whose last
   violation needs one more buffer (testcase0, benchmark13).
2. **The topology stage is the largest optimization component** (−0.120). Sizing
   alone ends with 11% more area on average and leaves WNS on 5 cases;
   benchmark7 and benchmark20 lose the most.
3. **The sizing restart matters, not the interp model by itself.** Removing the
   prob run after interp (no_sizing_prob, −0.091) costs as much as removing the
   interp run (prob_only, −0.099). Both lose on area (0.44 vs 0.39 mean ratio):
   one run, interp or prob, does not reach the area of interp → restart → prob.
   This matches the earlier convergence study: the restart (fresh Adam, reset
   logit margins) is what unfreezes the type choices.
4. **Full epochs matter only on the largest cases.** The CPU large-case schedule
   costs −0.015 each on b19/b20 (area ratio 0.515 vs 0.415), is neutral on b17
   and slightly better on b18 (+0.001).
5. **Area recovery is a small, consistent gain** (−0.0144 without it,
   about −0.001 on every case, ~0.7% area).
6. **Pruning is neutral overall** (−0.0004): adaptive pruning gives slightly
   smaller area on most cases (+0.0006 to +0.0022) but leaves a WNS on b20
   (−0.0060). The unpruned graph is kept for simplicity and robustness, not score.

Runtime (sum over 13 cases, 3 jobs sharing one RTX 5090): full 9498 s,
prob_only 10198 s, no_sizing_prob 6167 s, no_topology 5027 s.

## Per case: Δ score vs full (full column is the absolute score)

| case | full | no_cleanup | retype_only | no_area_recovery | no_sizing_prob | prob_only | no_topology | pruned | cpu_epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| testcase0 | 1.7926 | −0.0026 | −0.0026 | −0.0010 | −0.0062 | −0.0048 | −0.0071 | −0.0006 | |
| testcase1 | 1.7920 | −0.0033 | +0.0001 | −0.0012 | −0.0001 | −0.0022 | −0.0034 | +0.0009 | |
| testcase2 | 1.7973 | −0.0031 | −0.0004 | −0.0004 | −0.0019 | −0.0083 | −0.0066 | +0.0022 | |
| testcase3 | 1.7921 | −0.0070 | +0.0001 | −0.0007 | −0.0030 | −0.0031 | −0.0059 | −0.0010 | |
| testcase4 | 1.7907 | −0.0050 | −0.0005 | −0.0010 | −0.0064 | −0.0052 | −0.0064 | +0.0002 | |
| benchmark3 | 1.7936 | −0.0001 | +0.0000 | −0.0011 | −0.0034 | −0.0037 | −0.0040 | +0.0018 | |
| benchmark7 | 1.7890 | −0.0004 | −0.0002 | −0.0010 | −0.0082 | −0.0066 | −0.0216 | +0.0007 | |
| benchmark13 | 1.7955 | −0.0027 | −0.0027 | −0.0008 | −0.0022 | −0.0057 | −0.0057 | +0.0006 | |
| benchmark16 | 1.7876 | −0.0088 | −0.0000 | −0.0012 | −0.0117 | −0.0069 | −0.0051 | +0.0004 | |
| benchmark17 | 1.7875 | −0.0107 | −0.0006 | −0.0013 | −0.0126 | −0.0080 | −0.0056 | +0.0010 | +0.0001 |
| benchmark18 | 1.7864 | −0.0246 | −0.0017 | −0.0015 | −0.0109 | −0.0148 | −0.0154 | +0.0001 | +0.0011 |
| benchmark19 | 1.7878 | −0.0121 | −0.0017 | −0.0014 | −0.0126 | −0.0169 | −0.0064 | −0.0006 | −0.0151 |
| benchmark20 | 1.7879 | −0.0522 | −0.0323 | −0.0018 | −0.0120 | −0.0125 | −0.0264 | −0.0060 | −0.0152 |

cpu_epochs only changes b17-b20 (smaller cases already run the full schedule).

## Per case: setup WNS (ns) / area ratio

| case | full | no_cleanup | retype_only | no_area_recovery | no_sizing_prob | prob_only | no_topology | pruned | cpu_epochs |
|---|---|---|---|---|---|---|---|---|---|
| testcase0 | 0 / 0.3829 | −0.0020 / 0.3828 | −0.0020 / 0.3828 | 0 / 0.3895 | 0 / 0.4246 | 0 / 0.4148 | 0 / 0.4300 | 0 / 0.3867 | |
| testcase1 | 0 / 0.3865 | −0.0020 / 0.3854 | 0 / 0.3857 | 0 / 0.3947 | 0 / 0.3872 | 0 / 0.4009 | 0 / 0.4094 | 0 / 0.3804 | |
| testcase2 | 0 / 0.3515 | −0.0014 / 0.3501 | −0.0002 / 0.3513 | 0 / 0.3543 | 0 / 0.3640 | 0 / 0.4067 | 0 / 0.3955 | 0 / 0.3371 | |
| testcase3 | 0 / 0.3863 | −0.0047 / 0.3853 | 0 / 0.3858 | 0 / 0.3908 | 0 / 0.4061 | 0 / 0.4070 | 0 / 0.4258 | 0 / 0.3930 | |
| testcase4 | 0 / 0.3952 | −0.0042 / 0.3952 | −0.0004 / 0.3952 | 0 / 0.4021 | 0 / 0.4378 | 0 / 0.4298 | 0 / 0.4379 | 0 / 0.3940 | |
| benchmark3 | 0 / 0.3762 | −0.0001 / 0.3762 | 0 / 0.3762 | 0 / 0.3837 | 0 / 0.3989 | 0 / 0.4007 | 0 / 0.4029 | 0 / 0.3644 | |
| benchmark7 | 0 / 0.4064 | −0.0003 / 0.4063 | −0.0002 / 0.4064 | 0 / 0.4133 | 0 / 0.4610 | 0 / 0.4503 | −0.0037 / 0.4905 | 0 / 0.4015 | |
| benchmark13 | 0 / 0.3631 | −0.0016 / 0.3630 | −0.0016 / 0.3630 | 0 / 0.3686 | 0 / 0.3777 | 0 / 0.4010 | 0 / 0.4007 | 0 / 0.3591 | |
| benchmark16 | 0 / 0.4160 | −0.0079 / 0.4160 | 0 / 0.4160 | 0 / 0.4239 | 0 / 0.4939 | 0 / 0.4620 | −0.0018 / 0.4367 | 0 / 0.4130 | |
| benchmark17 | 0 / 0.4164 | −0.0116 / 0.4164 | −0.0007 / 0.4164 | 0 / 0.4251 | 0 / 0.5004 | 0 / 0.4694 | −0.0014 / 0.4450 | 0 / 0.4095 | 0 / 0.4157 |
| benchmark18 | 0 / 0.4239 | −0.0108 / 0.4239 | −0.0018 / 0.4239 | 0 / 0.4336 | 0 / 0.4966 | −0.0058 / 0.4606 | 0 / 0.5263 | 0 / 0.4235 | 0 / 0.4169 |
| benchmark19 | 0 / 0.4147 | −0.0123 / 0.4147 | −0.0017 / 0.4147 | 0 / 0.4239 | 0 / 0.4987 | −0.0048 / 0.4726 | −0.0011 / 0.4502 | 0 / 0.4189 | 0 / 0.5154 |
| benchmark20 | 0 / 0.4137 | −0.0552 / 0.4135 | −0.0342 / 0.4135 | −0.0002 / 0.4243 | 0 / 0.4934 | −0.0025 / 0.4810 | −0.0186 / 0.4560 | −0.0053 / 0.4206 | 0 / 0.5149 |

Hold WNS/TNS is 0 in every run except no_topology/benchmark7 (hold WNS
−0.0037) and prob_only/benchmark18, benchmark19 (−0.0058, −0.0048); those are
included in the scores above. Numbers are from our timing engine, which
matched the official checker exactly on every output checked so far
(see `RESULTS.md`).
