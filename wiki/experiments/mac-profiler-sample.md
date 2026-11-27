---
title: Mac profiler sample
type: experiment
status: draft
updated: 2026-11-26
---

# Mac profiler sample

A quiet snapshot from the profiler in `profiling/`, to check that the signals can be read without root. No sustained CPU, memory, or GPU load was added. The process did compile two Metal shaders, submit one 1 MB probe, and copy 128 MB once.

## Setup

- Machine: Apple M4 Pro, 24.0 GB, 14 cores (10 performance + 4 efficiency), page size 16384. `machdep.cpu.brand_string`, `hw.memsize`, `hw.ncpu`, `hw.perflevel0.logicalcpu`, `hw.perflevel1.logicalcpu`.
- macOS: Version 26.5.2 (Build 25F84).
- Command: `.build/debug/MacProfiler --once`, built with `swift build --product MacProfiler` from `profiling/`.
- What else was running: the machine was in daily use. This snapshot's frontmost app was `loginwindow`, and the idle timer was about 11 minutes, so the reading is not a busy-desktop sample. An earlier snapshot the same evening, about a minute before, reported memory pressure level 2.

## Results

Host sample over a 0.4 s interval:

- CPU: 8.2% total, 11.4% on the first 10 cores, 0.0% on the last 4. Per-core, in order: 29, 22, 17, 10, 11, 12, 7, 5, 2, 0, 0, 0, 0, 0.
- Memory pressure sysctl: 1, which the profiler labels Normal. The dispatch source was not watched in this command. A snapshot a minute earlier, before this one, read level 2.
- Free list 359 MB, inactive 5.7 GB, wired 3.7 GB, compressor 7.8 GB.
- Swap file 12.8 GB of 14.0 GB (`vm.swapusage`). This matched `sysctl vm.swapusage` taken separately the same evening (used 13081.31M of 14336.00M).
- Rates over the 0.4 s: compression 0, decompression 1.2 MB/s, swap in 0, swap out 0, page in 0, page out 0.
- This process's physical footprint: 2.6 MB.
- Thermal: Nominal. Low Power Mode: off. Power source: Battery Power 90%.
- Frontmost: loginwindow (`com.apple.loginwindow`). Idle: 647.54 s.
- GPU device: Apple M4 Pro. Counter sets exposed: `timestamp` with counter `GPUTimestamp`. A sample buffer for that set allocated. Sampling point supported: stage boundary. No counter name referred to bandwidth or DRAM.
- GPU probe, 1 MB copy: wait 2.931 ms (commit to `GPUStartTime`), run 0.052 ms (`GPUStartTime` to `GPUEndTime`). The two host timestamps share a base. Submit 8427203.025440, GPU start 8427203.028371, GPU end 8427203.028423.
- One 128 MB private-memory copy, counting the read and the write: 55.7 GB/s over 4.819 ms.

## What this does not show

- That the performance cores are the first ten. The quiet sample is consistent with that order and does not test it. A Background-QoS burn in the window is the check.
- A system-wide GPU utilization. These GPU numbers are from command buffers this process submitted.
- The machine's peak memory bandwidth. 55.7 GB/s is what this one kernel achieved on this one copy.
- Which signals predict interference. Nothing here was a controlled foreground workload.

## A wrong reading that was dropped

The first version multiplied `vm_statistics64.swapped_count` by the page size and showed about 43 GB of "swap" while `vm.swapusage` said the swap file was about 13 GB. Compressor occupancy from the same struct did match `vm_stat` ("Pages occupied by compressor"). The window now shows the swap file from `vm.swapusage`, not `swapped_count`.
