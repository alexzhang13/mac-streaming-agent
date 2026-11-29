# Mac Profiler

A small window onto the signals this project may use to decide when the Mac is busy. It reads them without root, and it can add CPU, memory, and GPU load so you can see which signals actually move.

```sh
cd profiling
swift run MacProfiler
```

The first launch compiles two Metal shaders and can take a few seconds. `Stop all` is ⌘.

A text snapshot, with no window and no sustained load:

```sh
swift run MacProfiler -- --once
```

That prints one 0.4 s sample, one 1 MB GPU probe, and one 128 MB copy.

## What is on screen

The left side is the live reading. The header says Quiet, Busy, or Under load from the whole Mac: 15-minute load against the core count, CPU percent, memory used, swap, and whether memory is compressing. It does not turn green just because the dummy tasks are off. Thermal state stays Nominal until macOS throttles, so a hot Mac with the fans on can still say Nominal.

Memory used is App + wired + compressed, the Activity Monitor total. Cached files are listed beside it and are not included. Process memory is physical footprint, the same column Activity Monitor calls Memory. Helpers inside one `.app` are summed. A Python process whose program path, script, or working directory is inside this repo is labeled McJarvis, with the script name. This window's own process is labeled Mac Profiler. Activity Monitor itself still shows the executable name, which for a script is `Python`.

The battery figure is the pack's own percentage. The rate is how that percentage changed while the window was open. macOS's time-remaining estimate is shown beside it. The percentage moves in whole steps, so a rate needs about a minute.

| Signal | Where it comes from | System-wide? |
| --- | --- | --- |
| CPU | `host_processor_info` tick deltas | Yes |
| Load | `getloadavg`, 1 / 5 / 15 minutes | Yes |
| Memory used | App + wired + compressed from `host_statistics64` | Yes |
| Per-process CPU and memory | `proc_pidinfo` and `proc_pid_rusage` footprint | Those processes |
| Battery drain | `IOPSCopyPowerSourcesInfo` percentage over time, plus the system's time-to-empty | Yes |
| Memory pressure | `DispatchSource.makeMemoryPressureSource`, plus `kern.memorystatus_vm_pressure_level` | Yes |
| Swap and compression | `host_statistics64` (the same counters as `vm_stat`). Swap file size is `vm.swapusage` | Yes |
| GPU wait and run | `GPUStartTime` / `GPUEndTime` on a 1 MB copy this app submits twice a second | No. It is our probe |
| GPU bandwidth | Achieved GB/s of a private-memory copy, counting the read and the write. Decimal GB/s | No. It is our copy |
| Metal counter sets | `MTLDevice.counterSets` | Whatever the device exposes |
| Thermal | `ProcessInfo.thermalState` | Yes |
| Frontmost app | `NSWorkspace.frontmostApplication` | Yes |
| Idle | `CGEventSource.secondsSinceLastEventType` for any HID event | Yes |
| Power | `ProcessInfo.isLowPowerModeEnabled`, plus the current power source | Yes |

The dispatch source only fires when the level changes, so at rest it says "no change yet." The sysctl is the current level. Its names follow the dispatch flags: 1 normal, 2 warning, 4 urgent, 8 critical.

The free-page count stays small even when inactive memory can still be reclaimed. Compressor size is "pages occupied by compressor" from `vm_stat`. The swap file size is `vm.swapusage`. `swapped_count` times the page size is a different number and is not shown.

There is no public system-wide GPU utilization without root (`powermetrics`) or Instruments. The GPU numbers are from work this process submits. Compare them with the idle baseline. Memory sizes are 1024-based. Bandwidth is decimal GB/s.

The P/E split assumes `hw.perflevel0` cores come first and `hw.perflevel1` cores after. A Background CPU burn should light the E bars if that order is right.

## What to try

1. Watch a few seconds with everything off. That is the baseline, including the 1 MB probe.
2. Start CPU at Background, then switch to User interactive. See which cores move.
3. Hold a few GB. Watch compressor size, pressure, and the profiler footprint.
4. Churn while holding. Watch the compression rate. Churn also spends a core.
5. Start GPU compute. Wait should move before thermal state does.
6. Measure a copy, then run it continuously, then add compute and see if GB/s drops.

The tasks run on this machine. They can make it hot. The memory slider stops at 8 GB, or lower on a smaller Mac, and Hold plus Churn can both be on.
