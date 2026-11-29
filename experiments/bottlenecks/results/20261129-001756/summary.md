Results in /Users/alzhang/Projects/mac-streaming-agent/experiments/bottlenecks/results/20261129-001756
Memory used at start 19.52 GB, swap 7.26 of 8.0 GB, pressure 1.
Quiet canaries: CPU 0.76 ms, memory copy 3.49 ms.
Hold phase: skipped.
Thermal before: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded
Thermal after: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded

phase | host cpu | our cpu | mem canary median (max) | cpu canary | footprint MB
baseline | 10.7% | —% | 1.00x (3.04x) | 0.95x | 30
cpu-1 | 18.0% | —% | 0.43x (0.53x) | 0.49x | 30
recover | 11.5% | —% | 0.67x (2.79x) | 0.82x | 30
cpu-2 | 13.4% | —% | 1.42x (1.53x) | 1.04x | 30
recover 2 | 12.4% | —% | 0.82x (2.68x) | 0.95x | 30
cpu-4 | 13.6% | —% | 0.79x (2.33x) | 0.79x | 30
recover 3 | 11.8% | —% | 1.68x (2.80x) | 0.98x | 30
copy-32mb | 16.0% | —% | 0.87x (2.25x) | 0.89x | 97
recover 4 | 15.1% | —% | 0.89x (2.49x) | 0.92x | 97
copy-64mb | 11.5% | —% | 1.21x (1.84x) | 0.80x | 231
recover 5 | 12.7% | —% | 0.66x (2.63x) | 0.71x | 231

Stopped during copy-64mb: compressing 509 MB/s
Event hold-32mb: not started: used 19.4 GB, swap 91%
Event copy-64mb: compressing 509 MB/s