# Results vs leaderboard rank1 (contest time limit)

"rank1" is the first-ranked entry of the ICCAD 2026 Problem D leaderboard; its numbers
are taken from the contest's results sheet, which is not redistributed here.

Run 2026-11-19, `FLOW_MODE=contest gpu/run_flow.sh <case> <out>` on one RTX 5090
(shared 128-core machine, load 10-200 from other users). Every case finishes
inside the 600 s limit including I/O.

Score = 0.7 [(1-TNS/TNS0) + (1-WNS/WNS0)]_setup + 0.15 [same]_hold + 0.15 (1-Area/Area0),
computed against the original tree (ratio = Area/Area0).

| case | Area0 | rank1 area | rank1 ratio | rank1 score | rank1 time | our area | our ratio | our score | our time | Δ score | source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| testcase0 | 6997.0 | 2872.5 | 0.4105 | 1.7884 | 535 s | 2679.3 | 0.3829 | 1.7926 | 129 s | +0.0041 | checker |
| testcase1 | 1653.2 | 667.5 | 0.4038 | 1.7894 | 535 s | 638.9 | 0.3865 | 1.7920 | 109 s | +0.0026 | checker |
| testcase2 | 980.4 | 376.8 | 0.3844 | 1.7923 | 535 s | 344.6 | 0.3515 | 1.7973 | 96 s | +0.0049 | checker |
| testcase3 | 2784.2 | 1144.9 | 0.4112 | 1.7883 | 535 s | 1075.4 | 0.3863 | 1.7921 | 117 s | +0.0037 | checker |
| testcase4 | 10539.5 | 4569.5 | 0.4336 | 1.7850 | 535 s | 4164.9 | 0.3952 | 1.7907 | 137 s | +0.0058 | checker |
| benchmark3 | 4175.9 | 1656.4 | 0.3967 | 1.7905 | 535 s | 1570.8 | 0.3762 | 1.7936 | 116 s | +0.0031 | checker |
| benchmark7 | 24081.2 | 10865.3 | 0.4512 | 1.7823 | 535 s | 9785.8 | 0.4064 | 1.7890 | 160 s | +0.0067 | checker |
| benchmark13 | 1399.4 | 545.8 | 0.3900 | 1.7915 | 535 s | 508.1 | 0.3631 | 1.7955 | 101 s | +0.0040 | checker |
| benchmark16 | 109301.1 | 48581.9 | 0.4445 | 1.7833 | 538 s | 45468.2 | 0.4160 | 1.7876 | 280 s | +0.0043 | checker |
| benchmark17 | 241746.3 | 109228.4 | 0.4518 | 1.7822 | 542 s | 100666.0 | 0.4164 | 1.7875 | 452 s | +0.0053 | engine |
| benchmark18 | 231084.6 | 105423.5 | 0.4562 | 1.7816 | 541 s | 97961.4 | 0.4239 | 1.7864 | 437 s | +0.0048 | engine |
| benchmark19 | 301702.2 | 137354.5 | 0.4553 | 1.7817 | 542 s | 126738.0 | 0.4201 | 1.7870 | 513 s | +0.0053 | engine |
| benchmark20 | 291684.9 | 134284.2 | 0.4604 | 1.7809 | 543 s | 124449.0 | 0.4267 | 1.7860 | 508 s | +0.0051 | engine |
| **total** | | | | **23.2176** | | | | **23.2774** | | **+0.0598** | |

Both rank1 and we reach setup and hold WNS = TNS = 0 on every case, so the whole
difference is area. "checker" rows were verified with the official `checker`
(0 in every illegal count, SS/FF WNS = TNS = 0); "engine" rows are our own
timer, whose numbers matched the checker exactly on every case checked so far.

Notes:

- Times need a GPU. A CPU-only grading machine would not reach these numbers.
- benchmark19/20 hit the deadline in topology training: 1769 and 1850 real
  epochs for a 2000-epoch schedule (train.py compresses the schedule rather than
  truncating it). All other stages and cases ran their full epochs.
- The timing cleanup (retype + buffer insertion) is what removes the residual
  WNS; without it our flow loses to rank1 on setup WNS despite the smaller area.
