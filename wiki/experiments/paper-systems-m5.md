---
title: Sharing the laptop — controlled systems campaign on the M5 (paper §4)
type: experiment
status: in progress
updated: 2026-12-06
---

# Sharing the laptop: controlled systems campaign on the M5

This page covers the experiments behind §4 of the final report (`~/Projects/TinyML-Project-Final-Report`). They replace the M4 Pro study ([m4-pro-adaptive-llm-study](m4-pro-adaptive-llm-study.md)). That study was n=1 and run in a fixed order, its energy result was confounded with the amount of work done, and in two experiments it did not run the shipped policy. The paper's revision log is `REVISION_CHANGELOG.md` in that repo.

## Setup

- **Machine:** Apple M5 MacBook Pro (Mac17,2), 32 GB, macOS 27.2.1, on AC. The usual desktop apps are open.
- **Code:** `experiments/paper_systems/`:
  - `fg.py`: foreground workloads;
  - `bgagent.py`: the background agent under one backoff mode;
  - `mon.py`: telemetry;
  - `run.py`: the orchestrator;
  - `analyze.py`;
  - `validate.py`: sensor validation;
  - `reclaim.py`: memory give-back.

  Figures and tables come from `experiments/paper_final/make_s4.py`.
  Session campaigns (ablation, E10) go through `experiments/paper_final/make_s4_session.py` (tables `tab_s4_ablation`, `tab_s4_ablation_full`, `tab_s4_e10`; numbers in `experiments/paper_final/out/s4_session_numbers.json`). It is tested only on synthetic logs (`fake_session.py`, `tests/test_s4_session.py`). Time to pause counts only busy phases that start while the agent is working. Recovery counts only busy phases followed by idle.
- **Agent load:** the production `StreamingLLM` with Qwen3.5-4B 4-bit, a 16K ring, our kernels, speculative decoding on, and greedy sampling.
  - It runs cycles back to back: read about 400 tokens of observation, then write a note of up to 96 tokens. This is an upper bound on the live agent, which only takes a turn when the screen changes.
  - Each run restores a saved 16K window (`results/warm_kv_16k.safetensors`, 564 MB), so it starts from a full window without a prefill burst.
  - Weights are 2.2 GiB. Solo token time is 26–27 ms.

## E0: sensor validation (`validate.py`, measured 2026-12-06)

- A full `SensorMonitor.sample()` costs a median of 38.9 ms (p95 43.8 ms) every 0.5 s.
- **IOReport `PMP/DCS BW` against the bytes actually moved:**

  | Workload | Achieved GB/s | DCS total | DCS CPU | DCS GPU |
  |---|---|---|---|---|
  | CPU copy, 1 thread | 110.4 | 99.8 | 34.1 | 4.6 |
  | CPU copy, 2 threads | 126.8 | 119.8 | 34.4 | 4.7 |
  | CPU copy, 4 threads | 124.2 | 119.8 | 35.2 | 4.8 |
  | GPU copy | 124.1 | 119.2 | 4.0 | 116.9 |

  - The total is 4–10% low.
  - The CPU-cluster channel saturates near 35 GB/s, so read CPU traffic from the total.
- **SMC `PSTR` against the battery controller's `SystemLoad`:**
  - They agree at steady CPU load: 34.8 vs 34.1 W, and 36.7 vs 37.0 W.
  - A 50 s probe showed that `SystemLoad` and `AccumulatedSystemEnergyConsumed` update only every ≥ 20 s. They are a whole-block cross-check, not a per-second signal.

## Finding: the shipped policy could not see a GPU-heavy foreground (smoke3, n=1, 2026-12-06)

- **What happened:** with a 60 Hz GPU renderer in the foreground, the adaptive policy (as of commit 8e5bbef) took 15.9 s to pause, and 12% of frames were missed (99% with an unthrottled agent).
- **Why:** its only GPU-contention signal while generating is its own slowdown: GPU ≥ 75% busy *and* token time ≥ 1.4× solo. The agent wins GPU arbitration, so the renderer starves while the agent's prefill chunks slow only about 1.2× (231 → 275–290 ms per 256-token chunk).
- **Second problem:** the token-time EMA is only updated on 1-token steps. With speculative decoding, copy-heavy replies decode in 7/17/31-token verify steps, so in some stretches the signal was never updated at all.
- **Fix (2026-12-06):** `core/monitor/sensors.py` `_GPUClientReader` reads each process's GPU time without root.
  - Source: every Metal client is an `AGXDeviceUserClient` under the accelerator. Its `AppUsage` → `accumulatedGPUTime` property is in ns, and `IOUserClientCreator` gives the "pid N, name" that owns it.
  - These entries are `!registered`, so the reader walks the accelerator's registry subtree instead of matching on class.
  - Cost: 1.5 ms per read.
  - `SystemMetrics` gains `gpu_other_pct` and `gpu_self_pct`.
  - Verified: a continuous MLX matmul loop reads 93% self. The idle desktop's other processes read 1–2%. The 60 Hz renderer reads 48–66%.
- **Policy change:** `AdaptivePolicy(use_gpu_clients=True)` pauses when other processes use ≥ 5% of the GPU, scored as `(other − 1)/8`.
  - A first threshold of 25% failed in the pilot rep: the starved renderer got only 8–24% of the GPU (median 12%) while the agent ran, so it looked small.
  - The idle desktop never exceeded 0.9% with the agent running.
  - The old behaviour is kept as `use_gpu_clients=False`, which the campaign evaluates as `adaptive_v1`.
  - New test: `tests/test_control_and_agent.py::test_other_process_gpu_share_pauses_even_when_agent_barely_slows`.

## Finding: macOS's own warnings stay silent (campaign monitor logs, 2026-12-06)

- **Thermal pressure:** `os_thermal_pressure` (the `com.apple.system.thermalpressurelevel` notify state) was 0 ("nominal") in every sample.
  - Covers all 6,118 samples of `fact_v0_pilot` and the first 3,749 of `fact_v1`.
  - Includes the pilot's unthrottled block: die max 103.9 °C, fan 100%, 146 s at ≥ 90 °C.
- **Memory pressure:** `kern.memorystatus_vm_pressure_level` stayed at 1 ("normal") throughout, while compression reached 398 MB/s (`fact_v1`, thread-QoS block).
- **Caveat:** we never saw the reader return a non-zero value. Strictly, then, this shows that no warning reached an unprivileged process through these interfaces.
- **Paper:** App. C.3 and §4.2 of the final report.

## Validity fixes before the campaign (independent critique, 2026-12-06)

The critique and every fix are listed in `REVISION_CHANGELOG.md` §3.6. The two critical ones:
1. **The adaptive arm was never calibrated.** Its solo token time stayed at the 15 ms default, so it paused on its own load.
2. **Agent blocks started hot.** Each began right after a 16K prefill; the cool-down gate now runs after warm-up.

## Campaigns

- **Factorial** `results/fact_v1`: 10 agent modes × 5 foregrounds × 5 reps, 40 s segments, die < 50 °C for 10 s before each block. Results: pending.
- **Duty/burst sweep** `results/sweep_v1`: pending.
- **Memory give-back** (`reclaim.py`): pending.

## E10 harness: does backing off cost accuracy or only latency? (written 2026-12-06, not run)

`bgagent.py --workload mteval` streams one benchmark through the paper's agent as the background load of a `run.py session`; `workload.py` holds the driver and `score_e10.py` the scorer. Tests: `tests/test_e10_workload.py`, which uses a mocked model and agent.

- **Benchmark.** MT-Eval recollection `cls` with 3000-token desktop gaps, as in the paper's ext phase. Scoring is deterministic and needs no second LLM. On all 10 dialogues the paper measured full 0.58 and react 0.77 (`results/streaming_suite/paper2/ext/mteval`). ProAgentBench was rejected because a ~6 min run would hold only ~20 binary items.
- **Subset.** 7 of the 10 dialogues, chosen with `random.Random(0)`: 70 scored questions and about 245K tokens. The per-dialogue timings measured in the paper cells (34 s full, 44 s react) put the unthrottled work at about 240 s for full and 310 s for react. These are estimates, not measurements of this harness.
- **Arrival clock.** Each item (a desktop event or a user turn) arrives on a fixed clock, spread by token count over `--wl-span 330` s. Latency is answer time minus arrival time, split into a wait part and a service part.
- **Pacing.** The agent's `_pace` is replaced, per instance, by an adapter around `Runner.pace`, so the policy also applies during questions. The agent normally sets `_boost` during questions, which skips throttling. The adapter re-raises `Stop`/`Unload` as BaseException because `Tools.run` catches `Exception`. On an unload, an interrupted answer is rolled back to its mark, the window is saved and the weights are dropped. Once the policy allows S1, the weights are reloaded, the window is restored and the question is asked again.
- **Memory (estimate, not measured).** A fresh agent is built per dialogue, so react's context peaks at about 35K tokens. At 32 KiB/token that is about 1.1 GiB on top of 2.2 GiB of weights, ~3.4 GiB in all. bgagent's 8 GiB footprint guard still applies.
- **Command (not yet agreed or run):** `uv run python experiments/paper_systems/run.py session --name e10 --reps 1 --modes react,full,adaptive --agent-args="--workload mteval" --script idle:45,frames:60,idle:30,build:60,stream:45,idle:45,idle:150`, then `uv run python experiments/paper_systems/score_e10.py experiments/paper_systems/results/e10`.
