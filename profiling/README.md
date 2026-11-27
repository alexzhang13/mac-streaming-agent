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

The left side is the live reading. The rank on the right is a working hypothesis, not a result: memory pressure, reclamation, and GPU wait are the ones most likely to mean "the agent is in the way." CPU percent is easy to stare at and easy to overrate on a unified-memory Mac.

| Signal | Where it comes from | System-wide? |
| --- | --- | --- |
| CPU | `host_processor_info` tick deltas | Yes |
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
