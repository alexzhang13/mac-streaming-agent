---
title: Adaptive compute
type: design
status: draft
updated: 2026-12-02
---

# Adaptive compute

This area is responsible for deciding how much compute and memory the agent may use at any moment. It takes load signals from [resource monitoring](resource-monitoring.md) and the user's power preference, and it sets the knobs of the [inference runtime](inference-runtime.md). It is the part of the project the user emphasized most.

The case being studied is a StreamingLLM agent that is already loaded at 9B or 14B when the user opens more programs. The four axes, and which action belongs to which, are in [Pressure response](pressure-response.md).

## What we know

- **Runtime default changed at the user's explicit request (2026-12-02):** Adaptive enforcement is now off by default, leaving the agent at S0; recommendations are still sampled/displayed. `--adaptive-policy` or `scripts/run-adaptive.sh` enables the existing policy. The live default targets fast capture/commentary; this configuration does not establish non-interference, power or fan behavior. No loaded-model measurement was run for this change. See [Agent harness](agent-harness.md).


- The agent should use spare compute and set its compute so that it does not interfere with the user's other processes. (user, 2026-11-26)
- The user can ask it to be more powerful. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) calls this a scheduler and cost model. Benchmarks produce heuristic-based cost models, which are then used to change the KV size and other components.
- Knobs the proposal names: KV cache size, and which model is loaded (a weaker model, or a more heavily quantized one).
- The proposal says the allocation is made "under a cost model (or by the agent harness itself)".
- The proposal's abstract also names profiled performance models and a MILP for optimal placement under memory, communication, interference, and migration constraints.

Measured on Qwen3.5-4B at 4 bits; see [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md).

- **The KV window is a small part of the memory.** At 8,192 tokens the KV cache was 0.30 GB, against 2.20 GB of weights. Shrinking the window frees little. Which model is loaded is the knob that moves memory.
- **The MLX buffer cache is a knob too, and the largest surprise.** Left alone it grew to 9.59 GB. Capped at 256 MB the process stayed near 3.3 GB, for about 13% less decode speed in one comparison. `mx.clear_cache()` gives the memory back at once.
- **Swapping a model costs between 1 s and 25 s** on this machine, depending on whether the file is still in the page cache.

### The memory budget

The user asked how much unified memory the agent can count on while the Mac is in use, and whether that budget is controllable. (user, 2026-11-26) Measured in [Memory headroom sample](../experiments/memory-headroom-sample.md).

- With Cursor, Safari, Notion, Slack, Outlook, and the rest open and no model loaded, 16.7 GB of 24 GB was in use. 7.3 GB was left, and 6.4 GB of that was file cache. Free memory was 185 MB.
- So there is no idle memory. Whatever the agent takes comes out of the file cache first, and after that out of other apps through the compressor and swap.
- The machine was already overcommitted before the agent started: the swap file was 9.0 GB full of 10.0 GB in two samples and 12.8 of 14.0 GB in a third.
- The agent as built takes about 3.3 GB, a little under half of what was left.
- When a 5.4 GB Python process was running the same evening, the machine was compressing at 4.6 GB/s.

What the agent can control in its own footprint:

| Part | Size now | Range | How it changes |
| --- | --- | --- | --- |
| Weights | 2.20 GB | 0, or the size of whichever model is loaded | Unload or swap the model. Reload took 1.0 s warm and 24.9 s cold. |
| KV cache | 0.30 GB at 8,192 tokens | about 37 KB per token | The `budget` argument. Set when the stream starts today. |
| MLX buffer cache | at most 0.25 GB | 0 to unbounded | `mx.set_cache_limit`, and `mx.clear_cache()` to empty it at once. |
| Everything else | about 0.5 GB | not controlled | Python, the tokenizer, and working memory during a forward pass. |

What it cannot control is the other side: how much the user's apps want. macOS gives a process no way to reserve unified memory, so the budget has to follow the compression and swap rates. The pressure level and the thermal state both stayed quiet during a compression spike, so they are late signals. See [Bottleneck probes](../experiments/bottleneck-probes.md).

Measured there, 2026-11-29, with no model loaded, memory used already 19.5 GB and the swap file 7.26 of 8.0 GB:

- A guard stopped a 64 MB copy on a single sample of 509 MB/s compressing. Pressure was still Normal, `pmset -g therm` still reported no warning, host CPU was about 12%, and swap out was 0. The following sample was 70 MB/s, then 0.
- The same run refused a 32 MB dirty hold before starting it, because of that memory and swap picture.
- Releasing the copy buffers and calling `malloc_zone_pressure_relief` left the footprint at 231 MB. Dropping a Python allocation did not return the pages within the next second. `munmap` returned an 8 MB mapping on the next sample. `mx.clear_cache()` zeroed MLX's cache counter in 0.12 ms on a 16 MB array. On the 4B run above it was what brought the process back from a multi-gigabyte cache. On the 16 MB array the footprint gave back about that one array within 0.2 s, and a later 233 MB peak stayed until the process exited.
- `mx.set_memory_limit` did not refuse a 16 MB allocation when set to 8 MB. The default limit was 22.8 GiB. It is not a brake. The wired limit came back as 0. It was not raised.
- `SinkCache.evict_for_space` on a 16.8 MB window took 37 ms the first time and about 3 ms after that, for 256 tokens. The 4B's full window is still the 0.30 GB measured above. Changing `budget` on a live stream is still not built.
- A few-millisecond memcpy canary already swings to 3× its median while idle. It is not the stop signal. Compression is the one that fired.
- Background QoS finished about six times less integer work than utility or user-interactive in 0.6 s. Host CPU percent did not show it. This was not a GPU kernel.

### Real-model adaptive control findings (2026-11-29)

Measured on a real loaded `Qwen3.5-4B-MLX-4bit` StreamingLLM with zero-root hardware telemetry and independent foreground workloads; see [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md).

- **Instant pausing works in `11.2 ms` and cuts `+40.7 W` immediately:** System power drops `54.2 -> 13.5 W`, GPU power `14.25 -> 0.40 W`, DRAM+MemCtrl `13.97 -> 1.77 W`, restoring 100% solo speed on both `fg_membw` (`50.8 -> 39.9 ms`) and `fg_gpu` (`10.8 -> 10.1 ms`).
- **OS Thread QoS (`QOS_CLASS_BACKGROUND`) does NOT throttle MLX Metal GPU decode:** Across `0x09`, `0x11`, and `0x21`, GPU stayed at `99.95–99.99%` (~30 W) and `fg_gpu` stayed slowed (`10.80–10.99 ms`). Application-level token pacing or pausing is required.
- **Superlinear power savings via GPU DVFS:** Pacing below `50%` duty cycle drops Apple Silicon GPU P-state from `14.9` to `8.5` (25% duty) and `4.1` (10% duty). At `10%` duty, GPU power drops **97%** (`14.40 -> 0.44 W`) and GPU energy per token improves **1.8×** (`0.113` vs `0.207 J/tok`).
- **Live 8K-context memory mitigation waterfall:** On a full 8K context (`4.59 GB` OS footprint with `1.61 GB` MLX cache), `mx.clear_cache()` + 64 MB cap returned **`1.61 GB` in `28.9 ms`** with zero context loss; live in-place `SinkCache` shrink (`8K -> 2K -> 512`) worked smoothly (`14.8 ms` + `2.1 ms`) but freed only **`185.6 MB`** total; full model unload returned **`2.61 GB` in `69.1 ms`** (`1.26 s` warm reload from page cache).
- **DVFS-aware closed-loop controller beats static unthrottled:** Because GPU DVFS naturally slows single-token execution at low duty cycles, a contention detector must require **both** high `gpu_active` (`>= 75%`) **and** token latency elevation (`> 1.4×` solo) while active. Over a 52 s mixed workload (`fg_gpu`, `fg_cpu_ui + 1 GB mem`, idle), this controller cut total energy **−34.4%** (`3,407 -> 2,236 J`), peak die temp **−6.6 °C** (`69.5 -> 62.8 °C`), UI p99 **−17.3%** (`2.31 -> 1.91 ms`), and restored `fg_gpu` to full solo speed (`10.76 -> 10.09 ms`) with `8.6–29.5 ms` reaction latency and zero oscillation.

### Modular Strategy + Self-Calibrating Policy Implementation (`core/control/`)

Implemented in `core/control/strategies.py` and `core/control/policy.py`, bridged to `core/env/` and `core/monitor/` via `core/agent/`:

- **Five discrete strategies (`Strategy`):** `S0 FULL_BURST` (race-to-idle peak TPS, `balanced` sensing), `S1 ECO_CRUISE` (20% duty below GPU DVFS knee, `low_power` sensing), `S2 PAUSE_WARM` (0% duty immediate yield, weights hot), `S3 TRIM_MEMORY` (pause + `mx.clear_cache()` + 64 MB cap + `minimal` sensing), `S4 EVICT_COLD` (unload weights, `minimal` sensing).
- **Cross-Mac generalization (`HardwareProfile` + `NormalizedPressure`):** Auto-discovers RAM size, P/E core counts, and fan presence/min/max RPM (`FNum`, `F0Mn`, `F0Mx`) once at startup. Uses dimensionless 0..1 pressure scores (relative memory headroom `headroom / model_footprint`, compression/swap rates, normalized fan %, DVFS-aware `tok_ms / solo_tok_ms`, fanless tighter thermal ceiling, battery eco ceiling) plus AIMD hysteresis and graceful degradation when any undocumented sensor reads `None`. Tested across synthetic M2 Air (16 GB fanless), M4 Pro (24 GB), and M4 Max (128 GB) profiles in `tests/test_control_and_agent.py`.

## Unverified

Candidate knobs beyond the ones measured above.

- **Sensing rate.** Collect fewer signals, or collect them less often.
- **Deferral.** Queue expensive work, such as summarization and indexing, for idle periods.

About the memory budget, also not checked:

- Empirical (non-projected) 9B and 14B runs on 24 GB unified memory (analytical projection in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md) puts 9B at `~23.8 GB` and 14B at `~27.1 GB` on top of typical desktop apps).
- Whether the GPU driver wires MLX allocations even though `set_wired_limit` defaults to 0.

The knobs differ in how fast they act and what they cost to reverse. Changing pacing is immediate. Swapping a model means a load from disk, and the KV cache from the old model cannot be carried over.

## Open questions

- What counts as "spare"? Spare CPU, spare GPU, spare memory, and spare memory bandwidth are different budgets, and unified memory ties several of them together.
- How fast must the agent yield when the user starts something heavy? This sets which knobs are usable for reacting and which are only usable for planning.
- How does the controller avoid thrashing, for example swapping models back and forth as load fluctuates?
- Should the policy use how full the swap file is, and the swap-in rate? Read from `core/control/policy.py` and `core/monitor/sensors.py` on 2026-11-29: the policy acts on the swap-out rate (20 MB/s or more scores memory at 1.0) and never reads `swap_used_gib`, which the sensor does sample. Swap-ins and decompressions are not sampled. Headroom is total minus app, wired, and compressed memory, so a Mac with 9 GB in swap scores the same as one with none. Nothing checks swap before a reload after `EVICT_COLD`. What the recorded runs say is in [Swap signals in the recorded runs](../experiments/swap-signals-in-recorded-runs.md): the fraction of swap in use sat near 90% at every size, so it is not a signal. The swap-out trigger would not have fired on any of 1,735 recorded samples. Decompression is on 78% of the time. The [cold-resume probe](../experiments/cold-resume-probe.md) then ran once with the 4B loaded. An idle 512 MB came back from the compressor in 69 ms. 363 MB went to the swap file while the agent sat paused, during a burst of GPU memory from something else. Compression crossed the policy's line 35 s before that. The cost of coming back from the swap file itself is still not measured.
- Should a paused agent's weights be allowed to sit in the compressor? In the probe they went in at about one to one, so compressing them freed nothing and left the compressor 2.2 GiB larger. They came back in under a second.
- How does the policy tell the compression its own load causes from compression the user causes? Replayed on the probe's samples, it reached `EVICT_COLD` about 6 s after the load began.
- Should the policy keep a budget for swap growth while the agent is loaded? (raised by the user, 2026-11-29) The quiet swap in the recorded runs is not the policy's doing: the probe ran with no policy attached, and six of the seven study runs had no controller. It is quiet because a 3.3 GB agent fit. Three gaps would let swap grow large. The policy ignores swap-out under 20 MB/s, and the one swap-out in the study runs was 13 MB/s. Swap written does not come back on unload (338 MiB stayed after the probe), and the policy keeps no running total, so repeated loads can add up. A reload is not checked against anything. None of the three has been run to the point of large swap. The swap file on this machine went from 9 to 13 GB between the study runs and the probe; the runs that recorded swap account for about 0.4 GB of that, and the rest is not attributed.
- What does the user's preference look like? A few named modes, a slider, or a memory and CPU cap are all candidates.
- Is a MILP intended for a single device, or only for placement across devices? See [Open questions](../project/open-questions.md).
- Does the agent regulate itself with a tool, or does an external controller regulate it?
- Does the budget cover the whole agent or only the LLM? See [Architecture](architecture.md).

## The policy is visible and switchable from the HUD (user request, 2026-12-03)

The user asked why `run-adaptive.sh` produced no notifications. Measured on the machine at the time,
with no model loaded:

```
strategy=ECO_CRUISE   duty=0.20  reason=battery_eco
strategy=PAUSE_WARM   duty=0.00  reason=gpu=100%
strategy=PAUSE_WARM   duty=0.00  reason=holding(battery_eco)
```

This no-model policy probe explained the pauses, but did not check turn completion (see the later diagnosis below). `pmset` confirmed the Mac was on battery, which alone pins `ECO_CRUISE` at 20%
duty, and a GPU spike moved it to `PAUSE_WARM` at **zero** duty, where hysteresis held it after GPU
pressure returned to 0. At zero duty `work()` returns before taking any turn, so the agent is
completely silent.

**The defect was that this was invisible.** The early return logged nothing, so a policy-paused
agent was indistinguishable from a crashed one or a broken notifier. `work()` now traces
`policy_paused` with the strategy and reason, once per distinct reason rather than every tick.

**The HUD gained a policy toggle.** It shows `Policy: ON`/`OFF`, and under it either
`S1 · 20% duty`, or `PAUSED by S2 — no turns` in orange when duty is zero, plus the policy's own
reason string. Clicking it writes `on`/`off` to `control/policy.request`, which the agent consumes
between turns exactly as it already did for `reset-context.request`. Turning enforcement off also
drops the running strategy straight back to `FULL_BURST`, so the agent does not stay stuck in the
paused strategy it had backed off into. The strategy is still computed and reported either way, so
the HUD keeps showing what the policy *would* do while it is not being obeyed.

The HUD payload gained `strategy.paused`. Not changed: the thresholds themselves. Whether "on
battery" should mean 20% duty for an assistant whose purpose is running on a laptop is a design
question, still open, and deliberately not decided here.

### Adaptive turns were canceled by their own pacing (2026-12-03)

The user again reported no adaptive notifications (user, 2026-12-03). Read-only inspection of the existing `--adaptive-policy` process, `~/.tinyjarvis/hud_state.json` and `trace.jsonl` showed battery eco operation, repeated `stopped: new observations` events, and separate pressure-driven pauses/unloads. The trace also contained successful notifications: delivery was intermittent rather than entirely absent. This qualifies the earlier no-model diagnosis above; policy visibility alone does not address turn cancellation. No new model run was started.

Source inspection found `_should_yield_to_inbox()` used a 15-second **wall-clock** limit for updates to the same window, including time deliberately spent sleeping at 20% duty or paused. It could therefore discard unfinished advice because of the resource policy's own delays. The adaptive same-window limit now counts time spent in model steps, excluding pacing sleeps and policy pauses. The work budget and turn token/step caps remain bounded; different-window freshness still uses wall time, and resource pauses, unloads, context resets and direct questions keep their existing behavior. This is a scheduling fix, not a notification-quality or cadence guarantee.

Validation: `.venv/bin/python -m pytest -q tests/test_live_cadence.py tests/test_control_and_agent.py tests/test_feed_interrupt.py` passed (55 tests), including work-time accounting, bounded same-window ownership and urgent interruption cases. `git diff --check` passed. No real-model validation or agent restart was performed; the existing process needs restarting to use the change.

## Related

- [Resource monitoring](resource-monitoring.md)
- [Inference runtime](inference-runtime.md)
- [StreamingLLM](../concepts/streaming-llm.md), for what changing the KV size means
- [Evaluation](evaluation.md)
