---
title: Swap signals in the recorded runs
type: experiment
status: draft
updated: 2026-11-29
---

# Swap signals in the recorded runs

The user asked whether the swap file matters to the agent and whether it belongs in the policy. (user, 2026-11-29) This page is what the data already on disk can say, plus read-only readings of the machine. Nothing was loaded or allocated for it.

## Setup

- Machine: Apple M4 Pro, 24 GB, macOS 26.5.2, up 146 days.
- Recorded data: the seven `samples.csv` files under `experiments/study/results/`, 1,735 samples at about 0.3 s, from the [M4 Pro study](m4-pro-adaptive-llm-study.md). Model there: `Qwen3.5-4B-MLX-4bit`, loaded. Memory used ranged from 16.6 to 21.9 GiB.
- Live readings: 2026-11-29, 14:35 to 14:37. `sysctl vm.swapusage`, `ls -la /System/Volumes/VM`, `df -h /System/Volumes/VM`, `vm_stat`, `top -l 1 -o cmprs -n 14 -stats pid,command,mem,cmprs,rsize`, and four `top -l 1 -pid 98131 -stats pid,mem,cmprs,rsize,cpu,state` readings 7 s apart.
- What else was running: ordinary desktop use, and a benchmark from another session with a model loaded (`experiments/benchmarks/eval_real_benchmarks.py`, pid 98131, started 14:33:59).
- The analysis scripts were throwaway files in `/tmp/msa/` and are not in the repo. They counted samples per column, summed rate × interval, and printed the rows around the two swap events.

## Results

**How full the swap file is.** Eight readings over four days:

| When | Used | Total | Full |
| --- | --- | --- | --- |
| 2026-11-26, quiet | 12.8 GB | 14.0 GB | 91% |
| 2026-11-26, later | 13.08 GB | 14.34 GB | 91% |
| 2026-11-26, working | 9.0 GB | 10.0 GB | 90% |
| 2026-11-26, 22:12 | 9.17 GB | 10.24 GB | 90% |
| 2026-11-29, 00:18 | 7.26 GB | 8.0 GB | 91% |
| 2026-11-29, 00:25 | 7.25 GiB | 8.00 GiB | 91% |
| 2026-11-29, study | 7.96 to 8.11 GiB | 9.00 GiB | 88 to 90% |
| 2026-11-29, 14:35 | 11.13 GiB | 12.00 GiB | 91% |

- The total moved between 8 and 14 GB. The fraction stayed between 88% and 91%.
- The swap file is twelve 1 GiB files in `/System/Volumes/VM`. Four of them were last written today.
- That volume had 165 GiB available.

**Swap-out, the signal the policy uses.** One sample of 1,735 was above zero.

- It was in `exp4_memory_mitigations`, across a 12.4 s gap between samples while the context was being filled. The agent's footprint went from 2,886 MB to 4,739 MB, and memory used from 19.5 to 21.1 GiB.
- The rate over the gap was 13.0 MB/s, which is 161 MB. The swap file grew by 153.6 MiB, which is also 161 MB. The counter and the file agree.
- 13.0 MB/s is under the policy's 20 MB/s line. Compression over the same gap averaged 179 MB/s, under its 250 MB/s line.

**Swap-in.** Nine samples of 1,735 were above 1 MB/s. Seven of them are one event.

- In `exp2_interference`, phase `qos_util_fg_gpu`, 88 MB came back from swap in 2 s, at up to 92 MB/s. The swap file shrank by 80 MiB.
- The foreground metric in that phase is the frame time of a GPU loop. It read 10.90 to 11.04 ms in the five samples before the event and 10.84 to 11.07 ms during it.

**Decompression.** Above 0.5 MB/s in 1,349 of 1,735 samples, 78%.

- The median per run was between 1 and 10 MB/s. The largest sample in each run was between 0.36 and 2.65 GB/s.
- It reached 2.65 GB/s in a phase where the simulated user was idle.

**Who holds the compressed memory** (`top`, 14:35). `CMPRS` is the original size of a process's pages that are in the compressor or in swap.

- `ControlCenter`: 18 GB of an 18 GB footprint.
- The running benchmark: 2.40 to 2.44 GB of a 3.3 to 3.7 GB footprint, in four readings over 21 s, about two minutes after it started.
- `coreaudiod` 1.8 GB, a Cursor helper 1.0 GB, then Safari, WebKit, 1Password, and WindowServer between 0.4 and 0.8 GB each.
- System-wide, 5,456,975 pages were stored in the compressor, 83 GiB at their original size, occupying 5.8 GiB of RAM.

## What this says

- **The fraction of swap in use carries no information on this Mac.** It read about 90% whether the file was 8 GB or 14 GB. macOS appears to add and remove 1 GiB files to keep it there. That mechanism was not checked; the eight readings were. The guard in `experiments/bottlenecks/run.py` refuses a hold at 90% full, and it refused at 91%.
- **Swap is not close to a ceiling.** The files can grow into 165 GiB of disk.
- **The swap-out trigger would not have fired on any recorded sample.** The one time the agent pushed memory to swap, the rate read 13 MB/s because the samples were 12.4 s apart. The live loop samples every 0.5 s, so it may have caught the burst. That was not tested.
- **Growth of the swap file is the same quantity as the swap-out counter, summed.** A growth figure over a window does not depend on the sampling gap.
- **The level of swap is mostly old memory.** The largest holder has 18 GB compressed and nothing suggests it is being touched.
- **Decompression is always on.** A threshold on it would fire while nothing is wrong.
- **The benchmark's 2.4 GB reading does not show what was compressed.** This page first said it showed macOS compressing a process with a model loaded. The [cold-resume probe](cold-resume-probe.md) found that `top`'s column kept reading 2.5 GB for a model process after its weights were back in RAM. The probe did find a paused agent's weights in the compressor, from the size of the compressor itself. (corrected 2026-11-29)
- **The swap-out trigger can fire.** In the probe, four samples were above 20 MB/s, up to 414 MB/s. Compression had crossed its line 35 s earlier.

## What this does not show

- Whether swap-in or decompression that the agent causes is something the user would notice. Every foreground workload in the recorded runs is a tight loop over memory that is already resident. None of them touches memory that has gone cold, which is where swap costs time.
- Any run where the amount in swap differed. It was 8.0 GiB in all seven.
- Whether today's growth of the swap file, from 9 to 12 GiB, came in bursts above 20 MB/s or slowly.
- What the benchmark's compressed 2.4 GB is.
