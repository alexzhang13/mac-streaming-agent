# Bottleneck probes

What slows this Mac, which of the signals we can already read move first, and how fast a load can be dropped. The runs stay small on purpose. This machine was already using most of its 24 GB, with the swap file nearly full, and a previous load of Qwen3.5-4B reached about 14 GB.

```sh
uv run python experiments/bottlenecks/run.py
```

Each run writes `results/<timestamp>/` with `samples.csv`, `summary.md`, `timeline.svg`, and `slowdown.svg`.

## What is measured

The host counters are the ones in `profiling/`: CPU tick deltas, `getloadavg`, Activity Monitor's memory used (app + wired + compressed), `kern.memorystatus_vm_pressure_level`, compression and swap-out rates, swap file size, and this process's physical footprint.

Temperature is `pmset -g therm`. On this Mac that stays at "no warning" until macOS throttles, so it is recorded and not used as a tripwire. Die temperature and fan speed are not available here without root.

Slowness is two canaries, run from the main thread while the load runs at utility QoS:

- CPU: one SHA-256 of a 24 KB buffer.
- Memory: an 8 MB `memcpy`.

Both are reported as a multiple of their quiet median. The memory canary is the stand-in for "a transfer is contending with everything else."

## Tripwires

A phase stops, its threads exit, and its buffers are freed, on any of:

| Signal | Stop when |
| --- | --- |
| Memory pressure | level 2 or higher (Warning) |
| Compression | over 400 MB/s at once, or over 80 MB/s on two samples in a row |
| Swap out | over 20 MB/s |
| This process | footprint over 700 MB |
| Either canary | over 3× its quiet median on two samples in a row |
| Wall clock | 45 s |

The thresholds are early. A previous evening on this machine reached 4.6 GB/s of compression while pressure was still Normal, so pressure alone is not the stop.

## Phases

1. Quiet baseline, about 3 s. This sets the canary medians.
2. One, two, then four utility-QoS threads hashing 64 KB. CPU, almost no extra memory.
3. One thread copying 32 MB, then 64 MB. Memory traffic. The copy loop checks a stop flag between copies, so cutting it off is the "stop sending" action.
4. Hold 32 MB of dirty pages, then free them. This is the "clean out" action. It is skipped when memory used is already over 21.5 GB or the swap file is at least 90% full.

Recovery samples follow every load. If a tripwire fires, later phases do not run.

## Not in this run

Serving Qwen, cutting the KV cache, and `mx.clear_cache()` are the real knobs, measured separately on this machine: the KV window at 8,192 tokens was 0.30 GB against 2.20 GB of weights, and clearing the MLX cache returned several gigabytes at once. Loading that model again is a separate decision. The probes above are the controller's sensors and the abort path, exercised without the model.
