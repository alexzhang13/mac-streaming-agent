Results in /Users/alzhang/Projects/mac-streaming-agent/experiments/bottlenecks/results/20261129-001508
Memory used at start 19.57 GB, swap 7.26 of 8.0 GB, pressure 1.
Quiet canaries: CPU 0.03 ms, memory copy 0.20 ms.
Hold phase: skipped.
Thermal before: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded
Thermal after: Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | Note: No CPU power status has been recorded

phase | cpu | mem canary | cpu canary | compress MB/s | footprint MB
baseline | 10.5% | 1.73x | 1.30x | 0.0 | 30
cpu-1 | 18.2% | 0.76x | 0.59x | 0.0 | 31
recover | 12.9% | 1.10x | 0.93x | 0.0 | 30
cpu-2 | 11.6% | 0.94x | 0.96x | 0.0 | 31

Stopped during recover: memory canary 3.2x
Event hold-32mb: not started: used 19.5 GB, swap 91%
Event recover: memory canary 3.2x