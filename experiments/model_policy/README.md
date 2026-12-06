# 4B model quality and matched policy experiment

## Current preparation: five-minute demo comparison

See [FIVE_MINUTE_PLAN.md](FIVE_MINUTE_PLAN.md) for the 2026-12-03 source audit and
proposed 300-second policy-on/off experiment using the original4-bit model.
**Preparation only; not run.** The existing runner needs changes before this protocol:
demo-only workload selection, all25 scenes, a synchronized start, and additional
progress/policy/capture graphs. The180-second synthetic-load protocol below is historical.

**Current selection:** `mlx-community/Qwen3.5-4B-MLX-4bit`. The user canceled the8-bit trial
and chose the original4-bit model (2026-12-03). Runtime, launcher and profiler defaults use4-bit.
No model was started by this selection change. Prior comparisons below remain archived plans;
profiling requires safe host memory conditions.

User approved model testing and profiling adaptive versus full burst on identical demo applications
and external load (2026-12-03). The user then canceled9B, requested deletion, and selected4B8-bit.
The9B cache was removed; it was never loaded. Canceled candidate: mlx-community/Qwen3.5-4B-MLX-8bit,
revision5319bbbe4f1cbe6c0b3c80f4f7de4f0338c3906d.

Two separate questions:

1. **Model quality:** cached4B4-bit and pinned4B8-bit run the same held-out15-turn/six-case notification
   replay, seed42,4K context, identical prompts/tools. Grounding/review experiments stay off so
   quantization is isolated; the archived baseline agent harness and prompts are frozen. Every output and source is independently reviewed; silence on negative
   cases and distinct static-screen benefits matter, not emission rate. Freeze prompts during comparison.
2. **Adaptive behavior:** baseline with no model, then full/adaptive/adaptive/full (ABBA)8-bit arms.
   Same180-second actual Opening Night workspace, scene advances every25seconds. Same scheduled
   30Hz foreground jobs:quiet0–40s,CPU40–75,GPU75–110,mixed110–145,recovery145–180.
   CPU phase hashes12MiB/job;GPU phase performs two2048-square FP16 matmuls/job.
   Each arm uses a fresh process, KV and memory directory. No simultaneous models.
   Notification logic is constant (`chatty`, `no_backoff=True`); only policy enforcement differs.
   Adaptive sensing and unload/reload are part of the policy treatment. Input release time is
   equal; actual capture/ingestion coverage may differ and is saved, not assumed equal.

External1Hz telemetry spans loading, inference, pauses and unload:system/subsystem power,
CPU/GPU activity, temperatures,fanRPM,VM pressure/compression/swap,process memory,MLX/KV and
agent work/strategy/capture snapshots. Unsupported channels remain null. Power is whole-system,
not model-only. Foreground service latency,lateness and completed fixed jobs measure contention.
Demo animation-frame probes additionally log visibility and frame intervals when enabled.

Safety:preflight >=6GiB available host headroom for4B8-bit and normal pressure;5.5GiB cap on process
footprint and treeRSS;stop at memory pressure warning, <1GiB headroom,0.75GiB swap growth,
>25MB/s swap-out for3samples,84C die temp or wall deadline.4B quality cap3GiB.
A stopped attempt is a result, not permission to relax guards. Recheck headroom and cool down
between arms. Record failed starts separately. These are pilot measurements, not proof of
non-interference or broad statistical superiority. ABBA limits order bias but does not remove
uncontrolled host activity. Any changing source/prompt version invalidates a causal comparison.

All generated private records are under `results/`; source fixtures and metrics contain only
local data and never call a cloud model.
