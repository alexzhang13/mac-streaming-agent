Results in /Users/alzhang/Projects/mac-streaming-agent/experiments/bottlenecks/results/20261129-001535
Memory used at start 19.62 GB, swap 7.26 of 8.0 GB, pressure 1.
Quiet canaries: CPU 0.59 ms, memory copy 2.52 ms.
Hold phase: skipped.
Thermal before: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded
Thermal after: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded

phase | cpu | mem canary | cpu canary | compress MB/s | footprint MB
baseline | 13.0% | 1.02x | 1.04x | 0.0 | 30
cpu-1 | 15.3% | 0.81x | 0.71x | 51.0 | 30
recover | 9.3% | 1.07x | 0.97x | 10.9 | 30

Stopped during cpu-1: compressing 102 MB/s
Event hold-32mb: not started: used 19.6 GB, swap 91%
Event cpu-1: compressing 102 MB/s