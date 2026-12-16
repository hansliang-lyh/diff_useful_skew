# Environment (recorded 2026-11-30, before the speedup study)

| | |
|---|---|
| Host | lab-server, Ubuntu 24.04.2 LTS, kernel 6.8.0-142-generic, booted 2026-11-30 15:29 |
| CPU | AMD EPYC 9575F: 1 socket, 64 physical cores, 2 threads/core = 128 logical CPUs |
| CPU clock | 1.5-5.0 GHz, governor `schedutil`, boost on |
| NUMA | 1 node (CPUs 0-127). SMT siblings are n and n+64 (cpu0 = 0,64) |
| Cache | L2 64 MiB (64 instances); L3 256 MiB (8 instances) |
| Memory | 329508844 kB |
| GPU | 3x NVIDIA GeForce RTX 5090, driver 575.57.08, power limit 575 W; GPU 0 used |
| PyTorch | 2.11.0+cu128, CUDA 12.8 (nvidia-smi reports 12.9 as driver CUDA version) |
| Compiler | g++ 13.3.0, `-std=c++17 -pthread -Ofast -fopenmp`; no `-march` flag |
| Git | 790566a in the development repository (the `git=` field of every `.meta` file). `src/`, `makefile` and the GPU trainer and run scripts are unchanged in this release |
| cadd0037 | sha256 8fe6de05...fa76e, built 2026-11-26 21:01 |

Idle check before the first run: load 0.05, no GPU compute processes.
