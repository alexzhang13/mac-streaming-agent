---
title: Pressure axes
type: experiment
status: draft
updated: 2026-11-29
---

# Pressure axes

What we can read, and which immediate actions move it, while a 9B or 14B model is the case under study and is not loaded. The framing is [Pressure response](../design/pressure-response.md).

## Setup

- Machine: Apple M4 Pro, 14 cores, 24 GB, macOS 26.5.2 (25F84). Same machine as the [bottleneck probes](bottleneck-probes.md).
- Time: 2026-11-29, about 00:26. Ordinary desktop use. No model loaded. Cursor was in use.
- Command: `uv run python experiments/pressure/run.py`
- Directory: `experiments/pressure/results/20261129-002546/` (`samples.csv`, `summary.md`, `axes.svg`, `followups.md`).
- At the first sample: memory used 19.4 GiB, compressor occupancy 8.0 GiB, swap file 7.25 of 8.00 GiB, pressure Normal, load 2.25 / 2.21 / 2.48.

The run stops itself above 200 MB/s of compression, 64 MB of swap growth, 400 MB of footprint, pressure leaving Normal, or 40 s. A 32 MB copy later tripped a tighter line, 150 MB/s, on purpose.

## Sensors, nothing else running in this process

Four seconds of counters, then four seconds that also ran a 1 MB memcpy canary and a short hash.

Compression and swap out stayed at 0. Pressure stayed Normal. `pmset -g therm` reported no warning before and after the whole run, including the copy below. Host CPU sat near 12%.

The memory canary's quiet median was 0.13 ms. Its slowest quiet sample was 3.8× that. Compression did not move while the canary ran, so this smaller canary is not itself a compressor load. It is still too noisy to be the thing that decides to stop.

The "Our CPU" column in `summary.md` is not this process's CPU. A one-core Python loop charged 0.99 cores in `getrusage` and 8 ms in the `proc_pid_rusage` field that column uses. Ignore the column.

## Stopping a transfer

An 8 MB copy, 4,063 times in about a third of a second, did not compress a page. The working set fits in cache. Joining the thread after the stop flag took 0.1 ms. Footprint rose and stayed. See the next section.

A 32 MB copy is the one that left cache. It is in `followups.md`, not in the plot.

- 100 copies in 59 ms, 57 GB/s of payload, utility QoS.
- The first sample read **1453 MB/s compressing**. Pressure was still Normal. Swap out was 0.
- The thread was joined **0.11 ms** after the flag.
- Both mappings were `munmap`ed. Footprint went from 78 MB to 11 MB.
- 0.4 s later compression was 0, swap was still 7.25 of 8.00 GiB, and `pmset` still reported no warning.

So a bandwidth stall shows up as a compression rate within one sample, and the copy can be cut before the next sample. The pressure level and the thermal warning do not participate. The 8 MB canary would not have called this a stall either: it was not running during this copy, and at rest it already swings by several times.

## Giving memory back

8 MB, dirty, three ways. Footprint of this process:

| Action | While held | After, including 1.2 s later |
| --- | --- | --- |
| Drop the `bytearray`, then `gc` | 25 MB | 25 MB |
| The same, plus `malloc_zone_pressure_relief` | 25 MB | 25 MB |
| `munmap` an anonymous mapping | 33 MB | 25 MB on the next sample, 0.3 ms later |

`munmap` returned its own 8 MB. The `bytearray` from the first row was still charged at the end of the run, and the 8 MB copy's buffers were still charged after `free` and pressure relief (33 MB). A second `bytearray` did not grow the footprint further. The allocator reused the arena it had kept.

The release that returns MLX's buffer cache is still the one measured on the 4B model, `mx.clear_cache()`, not a Python `del`. See [StreamingLLM harness on Qwen3.5-4B](streaming-harness-qwen35-4b.md).

## QoS

Two threads hashing for a second did not separate background, utility, and user-interactive in host CPU. That hash does not load a core, so the phase does not test QoS.

An integer spin does. One thread, 0.6 s, repeated with interactive both first and last:

| QoS | Adds in 0.6 s |
| --- | --- |
| user interactive | 17.1 M, then 16.6 M |
| utility | 16.6 M |
| background | 2.8 M, then 3.3 M |

Background finished about six times less work. Charged CPU time stayed near one core (0.93 to 0.98 over a separate 0.8 s), and host CPU stayed in the teens to low twenties of percent. The percentage does not show the slowdown. The work rate does. This was CPU. It says nothing about an MLX dispatch already on the GPU.

## MLX cache, KV eviction, unload

No weights. Command: `uv run python experiments/pressure/mlx_knobs.py`. Directory: `experiments/pressure/results/20261129-003120-mlx/`. The figure of every timed action, including the ones above, is `experiments/pressure/results/actions.svg`.

The process limit MLX starts with was 24.5×10⁹ bytes, about 22.8 GiB. The wired limit came back as 0. For this run the memory limit was set to 128 MB, then to 8 MB.

| What | Time | What came back |
| --- | --- | --- |
| `del` of a 16 MB array | 13 ms | MLX active fell to 0 and the 16.8 MB moved into the cache. Footprint stayed 174 MB. |
| `mx.clear_cache()` | 0.12 ms | Cache counter fell to 0. Footprint fell to 157 MB within 0.2 s, about the size of that one array. |
| `mx.set_cache_limit(0)`, then the same alloc and free | | Cache stayed 0. |
| 16 MB allocation with the limit set to 8 MB | | It succeeded. The limit did not refuse it. |
| `SinkCache.evict_for_space` of 256 tokens on a 16.8 MB window, five times | 37 ms, then 2.9, 3.7, 2.2, 2.5 ms | The first call pays for compilation. The steady calls are a few milliseconds. |
| `del` the cache, `gc`, `clear_cache` | 9.2 ms | MLX active and cache both 0. Footprint stayed 233 MB. |

After the process exited, a fresh sample read memory used 19.0 GiB, compression 0, swap still 7.25 of 8.00 GiB, pressure Normal. The footprint that `clear_cache` had not returned was gone with the process.

## macOS 27.2.1: IOReport energy counters frozen (found 2026-12-05)

- **What happened:** after the 27.2.1 update, the raw `Energy Model` counters stay constant while the GPU is 100% busy. Measured: `GPU` stayed at 7666934 mJ for 16 s of 1 Hz samples during a benchmark cell. The channel names and units (`mJ`) have not changed.
- **Effect:** `SensorMonitor` now reports `cpu_power_w`, `gpu_power_w` and `mem_bw_power_w` as 0.0. Before the update, `paper2/sysmon/ext_v3.jsonl` read about 28 W on the GPU under load.
- **Still working:** `GPU Stats` residency (GPU active %, P-state), CPU residency, AppleSMC `PSTR` system power, die temperature, fans and memory.
- **Who is affected:** in `core/`, only the HUD payload reads these watts (`core/agent/loop.py`); the adaptive policy does not (grep, 2026-12-05). The HUD now shows 0 W.
- **Open:** the cause is unknown; it may be a privilege change, since `powermetrics` needs root. Not investigated further.

## What this does not cover

The 9B and 14B weights were not loaded. Memory used was 19.4 GiB and the swap file was 7.25 of 8.00 GiB, and MLX's own default limit is already 22.8 GiB, so a limit would not have saved a real load. GPU occupancy was not read. `pmset -g therm` is the only temperature signal available without root, and it reported no warning after the 1453 MB/s sample.
