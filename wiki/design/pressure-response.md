---
title: Pressure response
type: design
status: draft
updated: 2026-11-29
---

# Pressure response

This is the case the controller is being studied against. A StreamingLLM agent is already loaded, at a 9B or a 14B model, and the user then opens more programs. The controller has to notice which kind of pressure that created and do something on the spot. (user, 2026-11-29)

The 4B runs are the measurements we have. They are not this case. A 4-bit 4B with the buffer cache capped sits near 3.3 GB, and most of that is weights that do not have to leave. A 9B or a 14B, already resident, is a large committed piece of the 24 GB. The question is what is still changeable after that, and which signal says it has to change.

Those larger models are not being loaded for this study. On 2026-11-29, this M4 Pro was already at 19.4 GiB used of 24 GiB, with the swap file at 7.25 of 8.00 GiB, pressure Normal, and `pmset -g therm` reporting no warning. A previous load of the 4B reached about 14 GB in one process. See [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md). The sensor and response measurements are in [Pressure axes](../experiments/pressure-axes.md).

## What we know

First measured without a model in [Pressure axes](../experiments/pressure-axes.md), and then **measured end-to-end on a real loaded `Qwen3.5-4B-MLX-4bit` StreamingLLM with zero-root hardware telemetry** in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md) (6 figures in `experiments/study/figures/`).

| Axis | Best Zero-Root Early Signal | What Works Immediately | Measured Latency | Measured Effect & Limits |
| --- | --- | --- | ---: | --- |
| **Bandwidth** | `IOReport` `DRAM + AMCC+DCS` Watts (`14 W` solo decode, `15.2 W` under contention), compression rate, `tok_ms` slowdown | Pause decode or pace `<= 25%` duty cycle | **11.2 ms** pause | Restores `fg_membw` from `+26.8%` mean / `+43.6%` p99 slowdown back to 100% solo (`50.8 -> 39.9 ms`) and cuts `−43 W`. |
| **Unified memory** | Compression rate (`>= 250 MB/s`), delta host memory (`+1 GiB`), swap-out rate (pressure level is late) | 1) `mx.clear_cache()` + 64 MB cap; 2) live `SinkCache` shrink; 3) full model unload | **28.9 ms** cache clear; **14.8 ms** KV shrink; **69.1 ms** unload (`1.26 s` warm reload) | On 4B at 8K ctx: cache clear frees **`1.61 GB`** (0 ctx lost); KV shrink `8K->512` frees only **`185.6 MB`**; unload frees **`2.61–2.95 GB`** immediately. For 9B/14B on 24 GB, unload is mandatory. |
| **GPU & CPU** | `IOReport` `GPUPH` GPU active % + DVFS-aware `tok_ms > 1.4×` solo; `IOReport` `PCPU` active % | Application-level pause/pacing. **Background QoS (`0x09`) does NOT throttle MLX Metal GPU decode!** | **8.6–29.5 ms** | Restores `fg_gpu` (`10.76 -> 10.09 ms`) and cuts `fg_cpu_ui` p99 (`−17.3%`) plus `+44 W` stacked heat. |
| **Temperature / Power** | **Zero-root `IOHID` 14 SoC die sensors (`PMU tdie1–14`), `AppleSMC` fan RPM (`F0Ac/F1Ac`) & `PSTR` (W).** `pmset -g therm` stays silent even at `80.7 °C` & `3,554 RPM`! | Pause or pace `<= 25%` duty (triggers GPU DVFS down to P-state 4–8, cutting GPU power up to 97%) | **11–47 ms** | Cuts `40–44 W` when user is idle/CPU/MemBW-bound (`−6.6 °C` peak die, `−34.4%` energy in Exp 6). **Boundary:** if user runs an unbounded GPU loop (`fg_gpu`), pausing the LLM restores user speed (`10.71 -> 10.05 ms`) and cuts DRAM/MemCtrl `−27%`, but the user's own app absorbs the freed GPU watts so chassis temperature keeps rising until the user app finishes. |

`mx.set_memory_limit` is not one of these actions. The default on this machine is 22.8 GiB, and a 16 MB allocation succeeded while the limit was set to 8 MB. The wired limit came back as 0. Raising it would pin memory, which is the opposite of yielding.

The agent is one process on unified memory. CPU, GPU, and the compressor all read the same pool. A response has to name which of those is short, because the action that helps one can make another worse. Pausing decode frees the GPU and bandwidth. It does not free the weights. Clearing the MLX cache frees memory and does not stop a kernel that is already running. Unloading frees the weights and costs a reload before the agent can speak again.

### Unified memory

What "bad" is: the compressor and the swap file are taking the new demand, so foreground apps will stall on pages that are no longer resident.

What we can read, from [Resource monitoring](resource-monitoring.md): Activity Monitor's memory used (app + wired + compressed), compressor occupancy, compression and swap-out rates, the swap file, `kern.memorystatus_vm_pressure_level`, and this process's physical footprint. The pressure level stayed Normal through a 509 MB/s compression sample and through an evening at 4.6 GB/s, so it is a late signal. The rate is the early one.

What can change immediately, once a 9B or 14B is the resident model:

| Action | What it gives back | What it costs |
| --- | --- | --- |
| Stop allocating, including the next growth of the buffer cache | Stops the climb | The in-flight forward pass still allocates |
| `mx.clear_cache()` | The MLX buffer cache. On the 4B this was several GB, returned at once | About 13% decode speed while the cap stays on, from one comparison |
| Shrink the KV window | On the 4B, about 37 KB per token, 0.30 GB at 8,192 tokens | The model attends to less. The weights stay |
| Unload the weights | The dominant term. 2.20 GB on the 4B, and the whole reason to care about 9B and 14B | Reload was 1.0 s warm and 24.9 s cold on the 4B. The KV cache does not survive a model swap |

Dropping a Python `bytearray` and calling `malloc_zone_pressure_relief` did not return the footprint within a second. `munmap` of an anonymous mapping returned its 8 MB before the next sample. That is the right shape of "clean out" for memory this process mapped itself. MLX's buffer cache is not a `bytearray`. The release that has returned it is `mx.clear_cache()`.

`mx.set_memory_limit` and `mx.set_wired_limit` have not been tried. MLX does not keep a paused model's weights wired. In the [cold-resume probe](../experiments/cold-resume-probe.md) they went into the compressor within seconds of a load, at about one to one, and 2.36 GB came back on the first decode step in under 0.7 s. After a second pause they stayed resident for the 30 s watched.

### Memory bandwidth

What "bad" is: copies and the model's own reads saturate the bus, so a foreground touch of memory waits. On this Mac the compressor is itself a bandwidth consumer. A high compression rate is both a memory-pressure signal and a bandwidth signal.

What we can read: the compression and swap-out rates, and a memcpy canary. The canary is a poor sole tripwire. At a few milliseconds it already reaches 3× its quiet median while idle, and the 12×8 MB version is large enough to be its own load. A counter-only sample and a small canary have to be separated, or the observer is the traffic.

What can change immediately: stop submitting more memory traffic. A 32 MB copy at 57 GB/s was cut **0.11 ms** after the stop flag, on a sample that read 1453 MB/s compressing. Pressure was still Normal. An 8 MB copy did not leave cache and did not compress anything, so the size of the transfer matters. For the agent the same action is not starting the next token. A GPU kernel already submitted runs to completion. How long one token holds the GPU on a 9B or 14B is not measured.

### CPU and GPU

What "bad" is: the performance cores or the GPU are busy enough that foreground work waits, or CPU+GPU power stacks into fan spin-up. Decode on MLX is a memory-bandwidth-bound GPU workload (`99.97%` GPU active at P-state `15.0`, `14.3 W` GPU + `14.0 W` DRAM/MemCtrl, P-cores ~`11%`).

What we can read without root (`experiments/study/telemetry.py`): per-core `ECPU` and `PCPU` active residency and `GPUPH` GPU occupancy & weighted P-state via `libIOReport.dylib`.

What can change immediately: pause or pace the generate loop (`11–30 ms`). Setting `QOS_CLASS_BACKGROUND` (`0x09`) cuts CPU-only work ~6×, **but was empirically proven NOT to throttle MLX Metal GPU decode** (`fg_gpu` stayed at `10.80–10.99 ms`, GPU at `99.95%` / `29.6 W` across Background, Utility, and Interactive QoS). Application-level token pacing/pausing is required.

### Temperature

What "bad" is: the chassis is hot, fans spin up audibly, or sustained power eats battery.

What we can read without root (`experiments/study/telemetry.py`): all **14 on-die SoC temperature sensors (`PMU tdie1`–`PMU tdie14`)** via `IOHIDEventSystemClient`, plus **fan RPM (`F0Ac`, `F1Ac`)** and **total system power (`PSTR`, W)** via `AppleSMC` — overriding our earlier assumption that these required root. `pmset -g therm` and `ProcessInfo.thermalState` remained at `"No thermal warning"` even at `80.7 °C` peak die temp and `3,554 RPM` fans and must not be used.

What we can mitigate: pausing or low-duty pacing (`<= 25%` duty, which drops GPU P-state via DVFS and cuts GPU power up to 97%) immediately cuts `40–44 W` when the user is idle, CPU-bound, or memory-bandwidth-bound. However, when the user's own app saturates the GPU unboundedly (`fg_gpu`), pausing the agent restores foreground speed (`10.71 -> 10.05 ms`) and cuts DRAM/MemCtrl power `−27%`, while total GPU power remains pinned by the user's app until it finishes.

### The order to try

This is the policy the measurements are aimed at, not a result. When the user opens something new:

1. If compression or swap-out starts, stop submitting tokens and stop any bulk copy. Re-sample before doing anything slower.
2. If the footprint or memory-used is the problem and the rate has not fallen, clear the MLX cache, then shrink the KV window. Expect the cache clear to matter and the KV cut to matter only a little, until a larger model says otherwise.
3. If memory-used is still climbing, unload. That is the only action that returns the weights, and it is not immediate.
4. If the machine is busy on CPU but memory is quiet, drop QoS and pause. Do not unload for a CPU spike.
5. Do not wait for thermal state or for the pressure level to leave Normal.

## Unverified

- Weight sizes for a 9B and a 14B at 4-bit. Scaling the measured 2.20 GB of the 4B by parameter count gives about 5 GB and about 8 GB. Real files are not that neat, and the KV cost does not scale with the 4B's 37 KB per token.
- Whether either model can be resident at the same time as the current app mix. The headroom sample found 16.7 GB already used with no model. A 9B or 14B on top of that does not fit unless something else leaves.
- How long one decode step occupies the GPU, and whether background QoS affects it.
- `mx.set_memory_limit` as a hard ceiling that would make the runtime fail an allocation instead of compressing the machine.
- Which core background QoS actually ran on. The work rate fell about sixfold and the CPU percentage did not. An efficiency core would explain that. The core id was not read.

## Open questions

- On a 9B or 14B, is the MLX buffer cache still the large reversible knob, or do the weights dominate so completely that unload is the only memory response that matters?
- How many tokens of warning does "stop before the next token" actually give, once a forward pass is in flight?
- What should count as recovered: compression back to zero, the canary back under 1.5×, or the foreground app's own latency? The canary has not earned that role yet.
- How do we tell a bandwidth stall from a capacity stall when both show up as compression?

## Related

- [Adaptive compute](adaptive-compute.md)
- [Resource monitoring](resource-monitoring.md)
- [Inference runtime](inference-runtime.md)
- [Evaluation](evaluation.md)
- [Bottleneck probes](../experiments/bottleneck-probes.md)
