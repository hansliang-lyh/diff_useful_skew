# CPU vs GPU speedup

`*` = run started with load average above 8: timing not trustworthy.

## Thread sweep (short schedule): training ms/epoch, topology / sizing

| case | cpu1 | cpu8 | cpu16 | cpu32 | cpu64 | cpu128 | gpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| testcase4 | 64.7 / 34.6 | 13.8 / 9.6 | 9.1 / 6.3 | 5.7 / 3.8 | 4.3 / 3.5 | 472.1 / 285.1 | 70.5 / 19.3 |
| benchmark16 | 790.9 / 393.9 | 184.3 / 133.4 | 118.2 / 91.3 | 83.2 / 70.9 | 73.1 / 58.0 | 737.6 / 417.1 | 59.1 / 31.7 |
| benchmark19 | 2,339.3 / 1,080.9 | 566.8 / 370.4 | 361.1 / 248.2 | 256.6 / 193.9 | 227.5 / 175.3 | 838.6 / 493.8 | 114.5 / 58.4 |

Fastest CPU configuration over these cases (summed total time): **cpu64** -> use `CPU_THREADS=64` for the throughput and full phases.

Machine: AMD EPYC 9575F 64-Core Processor, GPU NVIDIA GeForce RTX 5090, host lab-server, git 790566a.

## Training throughput (short schedule, median of repeats): cpu64 vs GPU

| case | datapaths | topo G | CPU topo ms/ep | GPU topo ms/ep (loop) | topo speedup | CPU sizing ms/ep | GPU sizing ms/ep (loop) | sizing speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| testcase0 | 79,536 | 54,681 | 2.7 ±1% | 32.3 ±1% (25.0) | 0.08x | 2.3 ±0% | 18.7 ±1% (12.2) | 0.13x |
| testcase1 | 18,720 | 12,902 | 0.9 ±1% | 26.4 ±0% (20.0) | 0.03x | 0.7 ±0% | 16.5 ±0% (10.3) | 0.04x |
| testcase2 | 11,022 | 7,601 | 0.6 ±1% | 23.5 ±0% (17.0) | 0.03x | 0.5 ±1% | 15.3 ±0% (9.0) | 0.03x |
| testcase3 | 32,145 | 22,092 | 1.3 ±0% | 29.2 ±0% (22.3) | 0.05x | 1.1 ±0% | 16.9 ±1% (10.5) | 0.06x |
| testcase4 | 120,693 | 82,935 | 3.8 ±0% | 35.1 ±0% (28.3) | 0.11x | 3.3 ±0% | 19.1 ±0% (12.7) | 0.17x |
| benchmark3 | 46,773 | 32,136 | 1.8 ±2% | 28.9 ±2% (22.3) | 0.06x | 1.4 ±5% | 17.5 ±0% (11.2) | 0.08x |
| benchmark7 | 272,637 | 187,531 | 10.6 ±1% | 38.1 ±0% (30.3) | 0.28x | 7.9 ±1% | 21.3 ±1% (14.7) | 0.37x |
| benchmark13 | 15,942 | 10,950 | 0.8 ±1% | 25.0 ±0% (18.3) | 0.03x | 0.6 ±1% | 15.4 ±1% (9.2) | 0.04x |
| benchmark16 | 1,239,906 | 852,827 | 73.4 ±0% | 58.9 ±0% (48.7) | 1.25x | 58.0 ±0% | 31.6 ±0% (23.7) | 1.84x |
| benchmark17 | 2,749,623 | 1,890,603 | 176.5 ±0% | 97.5 ±28% (83.0) | 1.81x | 149.5 ±2% | 49.3 ±8% (39.0) | 3.03x |
| benchmark18 | 2,629,875 | 1,808,358 | 167.8 ±1% | 94.1 ±6% (79.7) | 1.78x | 143.2 ±1% | 47.8 ±11% (37.8) | 2.99x |
| benchmark19 | 3,428,031 | 2,357,405 | 228.8 ±2% | 114.5 ±0% (98.0) | 2.00x | 177.8 ±1% | 58.5 ±0% (47.3) | 3.04x |
| benchmark20 | 3,305,454 | 2,272,738 | 217.2 ±0% | 112.3 ±0% (96.0) | 1.93x | 171.9 ±2% | 56.9 ±0% (45.8) | 3.02x |

Geometric-mean speedup: topology 0.22x, sizing 0.32x. ± is half the min-max range over repeats.

Machine: AMD EPYC 9575F 64-Core Processor, GPU NVIDIA GeForce RTX 5090, host lab-server, git 790566a.

## End to end (full schedule, research mode): cpu64 vs GPU

| case | CPU total s | GPU total s | speedup | CPU score | GPU score | Δ score | CPU setup WNS | GPU setup WNS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| testcase0 | 18 | 118 | 0.15x | 1.7924 | 1.7926 | 0.0002 | 0.0 | 0.0 |
| testcase1 | 5 | 91 | 0.06x | 1.7937 | 1.7920 | -0.0017 | 0.0 | 0.0 |
| testcase2 | 4 | 81 | 0.05x | 1.7979 | 1.7973 | -0.0006 | 0.0 | 0.0 |
| testcase3 | 8 | 103 | 0.08x | 1.7917 | 1.7921 | 0.0004 | 0.0 | 0.0 |
| testcase4 | 25 | 126 | 0.19x | 1.7906 | 1.7907 | 0.0001 | 0.0 | 0.0 |
| benchmark3 | 11 | 104 | 0.11x | 1.7948 | 1.7936 | -0.0012 | 0.0 | 0.0 |
| benchmark7 | 63 | 139 | 0.46x | 1.7889 | 1.7890 | 0.0001 | 0.0 | 0.0 |
| benchmark13 | 5 | 91 | 0.05x | 1.7960 | 1.7955 | -0.0004 | 0.0 | 0.0 |
| benchmark16 | 463 | 243 | 1.91x | 1.7879 | 1.7876 | -0.0003 | 0.0 | 0.0 |
| benchmark17 | 1,178 | 421 | 2.80x | 1.7869 | 1.7875 | 0.0007 | -0.001 | 0.0 |
| benchmark18 | 1,115 | 406 | 2.75x | 1.7872 | 1.7864 | -0.0008 | 0.0 | 0.0 |
| benchmark19 | 1,459 | 506 | 2.88x | 1.7873 | 1.7878 | 0.0005 | 0.0 | 0.0 |
| benchmark20 | 1,357 | 488 | 2.78x | 1.7874 | 1.7879 | 0.0005 | 0.0 | 0.0 |
| **total** | **5,710** | **2,916** | **1.96x** | **23.2826** | **23.2801** | **-0.0025** | | |

CPU and GPU run the same schedule on the same graph. Score differences are not explained here; see paper_experiments/README.md for the cases where they were traced.

### Runtime breakdown (s, summed over cases)

| | load + build | topology | sizing | area recovery + cleanup | write | other |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 37 | 1,821 | 3,748 | 89 | 8 | 7 |
| GPU | 36 | 1,231 | 1,545 | 88 | 9 | 7 |
Machine: AMD EPYC 9575F 64-Core Processor, GPU NVIDIA GeForce RTX 5090, host lab-server, git 790566a.

