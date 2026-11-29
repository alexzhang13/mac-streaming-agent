---
title: Bottleneck probes
type: experiment
status: draft
updated: 2026-11-29
---

# Bottleneck probes

Short loads on this Mac, with a guard that stops them. The question was which signals show a bottleneck before the machine is hot or frozen, and whether a load can be cut off immediately. The code and the plots are in `experiments/bottlenecks/`. The model was not loaded.

## Setup

- Machine: Apple M4 Pro, 24 GB, macOS 26.5.2. The same machine as the [memory headroom sample](memory-headroom-sample.md).
- Time: 2026-11-29, about 00:18. On the same swap file that has been nearly full since the earlier samples.
- Command: `uv run python experiments/bottlenecks/run.py`
- Result directory: `experiments/bottlenecks/results/20261129-001756/` (`samples.csv`, `timeline.svg`, `slowdown.svg`).
- What the loads were: utility-QoS threads hashing 64 KB (1, then 2, then 4 threads, 1.4 s each), then one thread copying 32 MB and then 64 MB. A 32 MB dirty hold was refused before it started.
- What else was running: ordinary desktop use. No agent model. Cursor was in use.

At the start of the recorded run: memory used 19.5 GB, swap file 7.26 GB of 8.0 GB, pressure level 1. `pmset -g therm` reported no thermal warning, no performance warning, and no CPU power status, both before and after.

Two earlier runs the same night aborted on the guard and are not the table below. A canary of one hash (0.03 ms) tripped at 3.2× during a quiet recovery, which is a timer hiccup. The canary was lengthened to a few milliseconds, and a canary trip now has to happen twice in a row. A single compression reading of 102 MB/s also stopped a run while this process's footprint stayed at 30 MB, so a one-sample reading under 400 MB/s no longer aborts.

## The guard

Stop the threads, drop the buffers, and do not start the next phase, if any of these is true:

| Signal | Stop |
| --- | --- |
| Memory pressure | level 2 or higher |
| Compression | over 400 MB/s on one sample, or over 80 MB/s on two samples |
| Swap out | over 20 MB/s |
| This process | footprint over 700 MB |
| Either canary | over 3× its quiet median, twice in a row |
| Wall clock | 45 s |

Rates are not computed over intervals shorter than 50 ms. A resample a few milliseconds after a stop was turning one burst into a second, fake, rate.

The 32 MB hold was skipped because used memory was already 19.5 GB and the swap file was 91% full. That refusal is part of the guard. (The copy phases still allocate their buffers. They are freed when the phase ends.)

## Results

Quiet medians: CPU canary 0.76 ms (forty SHA-256s of 24 KB), memory canary 3.49 ms (twelve 8 MB copies). Medians below are multiples of those. The max is in parentheses. Host CPU is the fraction of all cores.

| Phase | Host CPU | Memory canary | CPU canary | Footprint |
| --- | --- | --- | --- | --- |
| baseline | 11% | 1.00× (3.04×) | 0.95× | 30 MB |
| 1 hash thread | 18% | 0.43× (0.53×) | 0.49× | 30 MB |
| 2 hash threads | 13% | 1.42× (1.53×) | 1.04× | 30 MB |
| 4 hash threads | 14% | 0.79× (2.33×) | 0.79× | 30 MB |
| copy 32 MB | 16% | 0.87× (2.25×) | 0.89× | 97 MB |
| copy 64 MB | 12% | 1.21× (1.84×) | 0.80× | 231 MB |

Compression and swap out stayed at 0 through the hash phases and the 32 MB copy. Pressure stayed at 1 the entire run.

During the 64 MB copy, one 0.21 s sample read **509 MB/s compressing**. Swap out was still 0, pressure was still 1, and the memory canary on that sample was 1.8×. The guard stopped the copy on that sample. The next full interval, after the threads were gone, was 70 MB/s and then 0. Memory used did not jump. It stayed near 19.6 GB.

The footprint did not come back down after the copies were released. It went 30 MB → 97 MB after the 32 MB copy (two 32 MB buffers) and 231 MB after the 64 MB copy, and it was still 231 MB at the end of the recovery samples. `gc` and `malloc_zone_pressure_relief` ran between the phases. Giving up the Python references was not enough to return the pages within the next second.

## What this says

- **Temperature and the pressure level are late.** Both stayed at their quiet values while compression hit 509 MB/s. The same split was measured on the hot evening in [Resource monitoring](../design/resource-monitoring.md): fans and a 4.6 GB/s compression rate with `pmset` still reporting no warning and pressure still Normal. A controller that waits for thermal state, or for pressure to leave Normal, is waiting too long.
- **Compression rate is an early stop.** The 400 MB/s line fired, the copy stopped, and the rate was gone on the following sample. Swap out did not move in this run, so it was not tested as a trip. The 80 MB/s line is there because a single 100 MB/s blip also happens when this process is idle.
- **The few-millisecond canary is too noisy to be the only stop.** At rest it already reached 3× its median. The hash threads and the copies did not lift the median in a way that stands out from that. It is recorded, and a trip requires two samples, but compression is the signal that actually stopped this run.
- **Host CPU percent did not describe the copy.** The 64 MB copy was the phase that tripped, at 12% CPU.
- **Dropping a Python buffer is not the same as cleaning out a model.** The footprint stayed. The release that has been shown to return memory is `mx.clear_cache()` on the MLX cache, measured in [StreamingLLM harness on Qwen3.5-4B](streaming-harness-qwen35-4b.md): several gigabytes, at once. Cutting the KV window is the small knob. At 8,192 tokens the cache was 0.30 GB against 2.20 GB of weights.

## Not done

- The 4B model was not loaded, and the KV window was not resized under load. The machine was already at 19.5 GB used and 91% of its swap file. Those runs are specified in `experiments/bottlenecks/README.md` and wait on an explicit go-ahead.
- The dirty-page hold was not run, for the same reason.
- Die temperature and fan speed were not read. `pmset -g therm` has no numbers, and `powermetrics` was not used.
- This process's own CPU time was not in the table. The counter was sampled after the clock had already been advanced, so every value was empty. The host CPU column is the one above.
- No foreground app was timed. The canary is our own copy and our own hash, not Safari or a compile.
