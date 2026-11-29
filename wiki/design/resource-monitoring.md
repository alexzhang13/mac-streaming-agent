---
title: Resource monitoring
type: design
status: draft
updated: 2026-11-29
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
| Load average | `getloadavg`, 1 / 5 / 15 minutes, compared with the core count | System-wide |
| Memory used | App + wired + compressed from `host_statistics64`. App is `internal_page_count` minus `purgeable_count`. Cached files are `external_page_count` plus purgeable, and are not part of the total. This is the Activity Monitor split. | System-wide |
| Busiest processes | `proc_pidinfo` CPU-time deltas, and `proc_pid_rusage` `ri_phys_footprint` for the Memory column | Those processes |
| Battery drain | `IOPSCopyPowerSourcesInfo`: current capacity over max, `Is Charging`, and `Time to Empty`. The window also keeps the percentage and computes the change. | System-wide |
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

The Python side reads its own footprint the same way: `core/monitor/memory.py` calls `proc_pid_rusage` through `ctypes` and returns `ri_phys_footprint`. It includes the memory MLX allocates on the GPU, which is how the buffer-cache growth in [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md) was seen.

The pressure sysctl uses the same values as the dispatch flags in `<dispatch/source.h>`: 1 normal, 2 warning, 4 urgent. The profiler also labels 8 as critical, which is the extra XNU level and was not observed. The level moved from 2 to 1 between two quiet snapshots a minute apart, so it is live. The dispatch source only fires on a change. `--once` does not wait for one.

The free-page count stays small while inactive memory is still reclaimable. On the sample, the free list was 359 MB and inactive was 5.7 GB, with pressure at normal. `memory_pressure -Q`, run separately the same evening, reported a free percentage in the 30s and then the 40s. That percentage is not the free-page count.

`swapped_count` times the page size is not the swap file size. It read about 43 GB while the swap file was about 13 GB. The profiler does not display it.

Public Metal on this Mac did not expose a bandwidth counter, and `powermetrics` needs root. However, **die temperature, fan RPM, total system power, per-subsystem Watts (GPU, CPU, DRAM, memory controller/fabric, ANE), and GPU / E-core / P-core active residency & P-states are all readable WITHOUT root** on Apple Silicon (`experiments/study/telemetry.py`, verified in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md)):

| Zero-root Apple Silicon signal | Private/IOKit API (no sudo) | Verified output on M4 Pro |
| --- | --- | --- |
| On-die SoC temperatures & battery temp | `IOHIDEventSystemClient` (`PrimaryUsagePage=0xFF00, PrimaryUsage=5`, event type 15) | 14 SoC die sensors (`PMU tdie1`–`PMU tdie14`, °C) + `gas gauge battery` |
| Fan speed & total system power | `AppleSMC` IOKit user client (`IOConnectCallStructMethod`, selector 2) | `F0Ac`, `F1Ac` (1,350–5,777 RPM), `PSTR` (total system power, W) |
| Per-subsystem power (W) | `libIOReport.dylib` (`Energy Model`) | `CPU Energy`, `GPU`, `DRAM`, `AMCC+DCS` (memory controller/fabric), `ANE` |
| System-wide GPU occupancy & P-states | `libIOReport.dylib` (`GPU Stats / GPUPH`) | Active % (`0–100%`) and weighted active P-state (`0–15`) |
| E-core vs. P-core occupancy | `libIOReport.dylib` (`CPU Stats`) | Per-core active residency for `ECPU000..030`, `PCPU000..040`, `PCPU100..140` |

`ProcessInfo.thermalState` and `pmset -g therm` both stayed at `"No thermal warning level has been recorded"` even during sustained 93.7 W load at **`80.7 °C` peak die temp and `3,554 RPM` fans** ([Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md)). They are unusable as early control signals; zero-root `IOHID` die temperatures, `AppleSMC` fan RPM / `PSTR`, and `IOReport` subsystem power replace them.

A later sample the same evening, command `.build/debug/MacProfiler --once` on this M4 Pro, caught the machine working: CPU 37.5% across all cores, load 3.08 / 3.63 / 12.29, memory used 18.8 GB of 24.0 GB (app 7.6, wired 4.9, compressed 6.3, cached files 4.5), swap file 9.0 GB of 10.0 GB, compressing at 4.6 GB/s, pressure still Normal, thermal still Nominal. One Python process was at 102% of a single core and 5.4 GB of footprint. It had exited by the time it was looked up again. An earlier `top -l 1` the same hour reported `PhysMem: 19G used`, which folds cached files into used and is not the Activity Monitor total.

A working rank, not a result: memory pressure, compression and swap, GPU wait, then GPU bandwidth, then thermal state, then CPU use. Frontmost app, idle time, and Low Power Mode are context rather than load. CPU percent is the easy number to overrate. The window says this, and the [sample](../experiments/mac-profiler-sample.md) does not test it. (hypothesis, carried into the profiler from the open question below)

The header no longer treats a quiet profiler as a quiet Mac. It follows 15-minute load, CPU percent, memory used, swap, and the compression rate, because thermal state stayed Nominal during the hot sample above.

The same split showed up under a deliberate load. In [Bottleneck probes](../experiments/bottleneck-probes.md), a 64 MB copy produced one sample of 509 MB/s compressing while pressure stayed Normal and `pmset -g therm` still reported no warning. The copy was stopped on that sample. A few-millisecond memory canary was too noisy to use as the stop: at rest it already reached 3× its median.

The kernel remembers a process by the executable filename, at most 16 characters (`MAXCOMLEN` in `<sys/param.h>`). `python script.py` is named Python. The script is in the arguments, read here with `KERN_PROCARGS2`, and the working directory is `PROC_PIDVNODEPATHINFO`. If the executable, the script, or that directory sits inside `mac-streaming-agent`, the profiler shows it as McJarvis plus the script name. The profiler binary (`MacProfiler`) is shown as Mac Profiler. A script copied outside the repo, with a working directory outside it, still shows up as the script's filename. This labeling is in our window. It does not change the name Activity Monitor reads, which is fixed when the process is executed. (header, checked 2026-11-26)

At 22:07 the same evening, `pmset -g batt` reported 62% discharging with 2:34 remaining. That estimate is the system's, not a measured delta. The window starts its own delta once it has watched the percentage.

## Unverified

- Whether `host_processor_info` lists performance cores first. (`libIOReport.dylib` `CPU Stats` now gives explicit labeled `ECPU` and `PCPU` per-core active residency without guessing order.)
- Whether a Background QoS thread is scheduled onto the efficiency cores.
- Per-process energy. CPU share and physical footprint are read. Footprint was not compared side by side with Activity Monitor's window in this session; the field is the one Activity Monitor labels Memory.
- That the frontmost-app and idle readings from a command-line process match what the window sees while someone is using the Mac. The snapshot reported `loginwindow` and about 11 minutes idle.

## Open questions

- Which signals actually predict interference the user would notice? The rank above is the hypothesis. Memory pressure and memory bandwidth may matter more than CPU percentage. The window's dummy tasks are for watching them move. They are not a measurement of interference yet.
- How much does monitoring itself cost, and how often do we sample? The window samples twice a second and, when the probe is on, copies 1 MB each sample. That cost has not been measured against a foreground app.
- Do we classify what the user is doing, such as a video call, a compile, or idle, or only measure load?

- **Full macOS telemetry internals:** For where each signal physically comes from in Apple Silicon / XNU / IOKit, exact struct layouts, FourCC keys, Activity Monitor formulas, and sandbox/TCC rules, see [macOS telemetry and hardware sensor internals](../concepts/macos-telemetry.md).

## Related

- [macOS telemetry and hardware sensor internals](../concepts/macos-telemetry.md)
- [Adaptive compute](adaptive-compute.md)
- [Evaluation](evaluation.md)
- [Activity sensing](activity-sensing.md), which overlaps on frontmost app and idle time
- [Mac profiler sample](../experiments/mac-profiler-sample.md)
