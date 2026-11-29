Results in /Users/alzhang/Projects/mac-streaming-agent/experiments/bottlenecks/results/20261129-001612
Memory used at start 19.66 GB, swap 7.26 of 8.0 GB, pressure 1.
Quiet canaries: CPU 0.59 ms, memory copy 2.68 ms.
Hold phase: skipped.
Thermal before: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded
Thermal after: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded

phase | cpu | mem canary | cpu canary | compress MB/s | footprint MB
baseline | 11.1% | 1.46x | 1.09x | 0.0 | 31
cpu-1 | 17.5% | 0.56x | 0.59x | 0.0 | 31
recover | 11.9% | 1.36x | 1.19x | 0.0 | 90
cpu-2 | 11.3% | 1.50x | 1.21x | 0.0 | 31
cpu-4 | 12.0% | 1.93x | 1.46x | 0.0 | 31
copy-32mb | 14.8% | 1.06x | 1.08x | 0.0 | 98
copy-64mb | 11.5% | 2.02x | 1.16x | 0.0 | 233
Event hold-32mb: not started: used 19.6 GB, swap 91%