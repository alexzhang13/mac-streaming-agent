---
title: Resource monitoring
type: design
status: draft
updated: 2026-11-26
---

# Resource monitoring

This area is responsible for knowing what the Mac is doing: which processes are running, how loaded the machine is, and how much is spare. Its output feeds the [adaptive compute](adaptive-compute.md) controller.

The instrument for poking at that is `profiling/`. It is a small SwiftUI window, not a decision about the agent's language. Run it with `swift run MacProfiler` from that directory. The signals below were checked with `MacProfiler --once` on this machine; the numbers are in [Mac profiler sample](../experiments/mac-profiler-sample.md).

## What we know

- The agent should be tracking the Mac's processes. (user, 2026-11-26)
- There is no single system-wide responsiveness metric. The signals below are complementary. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) plans to study the effect of concurrent applications on inference, and to profile foreground contention.
- The proposal cites Sereno (OSDI 2026) for local inference competing with everyday applications. Its title names memory bandwidth contention as the mechanism. We have not read it; it is on the [reading list](../sources/reading-list.md).
- On Apple Silicon, memory is unified, so model weights and the KV cache come out of the same pool as every other app. The proposal cites the MLX unified memory documentation.
- The development machine measured here is an Apple M4 Pro with 24 GB of memory and 14 cores, 10 performance and 4 efficiency. macOS 26.5.2. See the [sample](../experiments/mac-profiler-sample.md).

These reads succeeded with no elevated permissions. (sample, 2026-11-26)

| Signal | How the profiler reads it | Scope |
| --- | --- | --- |
| CPU, per core | `host_processor_info` with `PROCESSOR_CPU_LOAD_INFO`, as tick deltas | System-wide |
| Memory pressure | `kern.memorystatus_vm_pressure_level`, and `DispatchSource.makeMemoryPressureSource` for changes | System-wide |
| Compression, swap, and paging rates | `host_statistics64` with `HOST_VM_INFO64`. Same counters `vm_stat` prints | System-wide |
| Compressor size | `compressor_page_count` from that struct. It matched `vm_stat`'s "Pages occupied by compressor" | System-wide |
| Swap file size | `vm.swapusage`. This matched `sysctl vm.swapusage` | System-wide |
| GPU wait and GPU run | `GPUStartTime` and `GPUEndTime` on a 1 MB copy this process submits. Same time base as `CACurrentMediaTime` | Our probe, not the whole GPU |
| GPU bandwidth | Achieved GB/s of a private-memory copy, counting the read and the write | Our copy, not a device counter |
| Metal counters | `MTLDevice.counterSets`. This GPU exposed `timestamp` / `GPUTimestamp` only, and a sample buffer for it allocated | This process |
| Thermal state | `ProcessInfo.thermalState` | System-wide |
| Low Power Mode | `ProcessInfo.isLowPowerModeEnabled` | System-wide |
| Power source | `IOPSCopyPowerSourcesList` | System-wide |
| Frontmost app | `NSWorkspace.frontmostApplication` | System-wide |
| Time since input | `CGEventSource.secondsSinceLastEventType` for mouse, keyboard, and scroll, HID system state | System-wide |
| This process's memory | `task_info` `TASK_VM_INFO` `phys_footprint` | This process |

The pressure sysctl uses the same values as the dispatch flags in `<dispatch/source.h>`: 1 normal, 2 warning, 4 urgent. The profiler also labels 8 as critical, which is the extra XNU level and was not observed. The level moved from 2 to 1 between two quiet snapshots a minute apart, so it is live. The dispatch source only fires on a change. `--once` does not wait for one.

The free-page count stays small while inactive memory is still reclaimable. On the sample, the free list was 359 MB and inactive was 5.7 GB, with pressure at normal. `memory_pressure -Q`, run separately the same evening, reported a free percentage in the 30s and then the 40s. That percentage is not the free-page count.

`swapped_count` times the page size is not the swap file size. It read about 43 GB while the swap file was about 13 GB. The profiler does not display it.

Public Metal on this Mac did not expose a bandwidth counter. Instruments is still the tool that shows device memory traffic, and `powermetrics` still needs root. Both are unused here.

A working rank, not a result: memory pressure, compression and swap, GPU wait, then GPU bandwidth, then thermal state, then CPU use. Frontmost app, idle time, and Low Power Mode are context rather than load. CPU percent is the easy number to overrate. The window says this, and the [sample](../experiments/mac-profiler-sample.md) does not test it. (hypothesis, carried into the profiler from the open question below)

## Unverified

- Whether `host_processor_info` lists performance cores first. `hw.perflevel0` and `hw.perflevel1` give the counts, 10 and 4. The quiet sample had the first 10 cores busier than the last 4, which fits that order and does not prove it.
- Whether a Background QoS thread is scheduled onto the efficiency cores. The window's CPU task is there to try this.
- `powermetrics` and IOReport. `powermetrics` needs root, which is a problem for a user-level agent.
- Per-process CPU, memory, and energy, other than this process's own footprint. `proc_pid_rusage` is still a candidate.
- System-wide GPU utilization. The probe's wait was about 3 ms and its run about 50 µs while the machine was quiet. That is a floor for this probe, not a utilization percentage.
- That the one-copy bandwidth number means anything under contention. It was 56 GB/s on a single 128 MB copy. The M4 Pro's peak is higher than that, and this was not an attempt to reach it.
- That the frontmost-app and idle readings from a command-line process match what the window sees while someone is using the Mac. The snapshot reported `loginwindow` and about 11 minutes idle.

## Open questions

- Which signals actually predict interference the user would notice? The rank above is the hypothesis. Memory pressure and memory bandwidth may matter more than CPU percentage. The window's dummy tasks are for watching them move. They are not a measurement of interference yet.
- How much does monitoring itself cost, and how often do we sample? The window samples twice a second and, when the probe is on, copies 1 MB each sample. That cost has not been measured against a foreground app.
- Do we classify what the user is doing, such as a video call, a compile, or idle, or only measure load?

## Related

- [Adaptive compute](adaptive-compute.md)
- [Evaluation](evaluation.md)
- [Activity sensing](activity-sensing.md), which overlaps on frontmost app and idle time
- [Mac profiler sample](../experiments/mac-profiler-sample.md)
