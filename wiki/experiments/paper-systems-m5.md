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
  - *Updated 2026-12-07 with all 5 reps of `fact_v1` (measured, 31,443 samples, 4.4 h):* it was 1 ("moderate") for 144 samples (72 s), all in one darwin_bg block, first at a die temperature of 95.6 °C with the fan near max (6,453 rpm). Over the same period the die was ≥90 °C for 30 min. So the OS signal does fire, but far too late to be useful.
  - Covers all 6,118 samples of `fact_v0_pilot` and the first 3,749 of `fact_v1`.
  - Includes the pilot's unthrottled block: die max 103.9 °C, fan 100%, 146 s at ≥ 90 °C.
- **Memory pressure:** `kern.memorystatus_vm_pressure_level` stayed at 1 ("normal") throughout, while compression reached 398 MB/s (`fact_v1`, thread-QoS block). With all 5 reps the compression peaks were up to 3.3 GB/s (6 samples >500 MB/s, at 20–22 GiB used), and the level was still 1.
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

## E3 duty sweep and E4 reclaim (measured 2026-12-07, M5 Mac17,2, 32 GB, macOS 27.2.1, AC; Qwen3.5-4B 4-bit MLX, StreamingLLM 16K, speculative decoding on)
Commands: `uv run python experiments/paper_systems/run.py sweep --name sweep_v1 --reps 4 --seg 60`, then `uv run python experiments/paper_systems/reclaim.py --reps 5`.
- **Per-step pacing wastes half its budget.** With a sleep after every model step (`bgagent.py` duty mode, and also the policy's S1), the median single-token step goes from 26.8 ms (full speed) to 34 ms (50% duty) and ~41 ms (≤30% duty), in every rep. Burst pacing (2 s on / 8 s off) keeps 27 ms and gives 9.7 notes/min against 5.0 for 20% per-step pacing. This is consistent with GPU DVFS during the short sleeps, but unverified: the per-step GPU clock was not read.
  - Idea, not acted on: switch S1 to bursts.
- **S4 in-process unload returns only ~0.6 GiB.** The footprint goes 3.52 → 2.9 GiB, while live MLX arrays are 0.06 GiB and the MLX cache is 0. The residual sits below MLX. Idea: host the model in a child process and exit it on S4 (reload 0.68 s).

## Policy bug found by E10, and fix (2026-12-07)
- **Measured** (`e10_v1`, MT-Eval clock workload, 1 rep): under the adaptive policy the agent answered only 9 of 70 questions. The whole-GPU fallback in `AdaptivePolicy.score` ("GPU ≥85% with no recent token timing → external") fired on the agent's own queued prefill while it waited between questions: 46 of 786 ticks, while `gpu_other_pct` read 0.2%.
- **In the note-writing runs** these branches fired on ≤0.5% of ticks (fact_v1) and 0% (sess_v1), so the E1–E7 conclusions hold.
- **Fix:** when per-process GPU accounting is available, the whole-GPU heuristics are skipped. Rerun as `e10_v2`, 3 reps.

## E8 (Safari WebGL) — first run invalid: screen locked (measured 2026-12-07)

- Calibration `e8_cal_{24,48,96}` (Safari alone, `WEBGL_ITERS`, 30 s): iters 24 → 0.1% frames over 25 ms (17 ms median interval); 48 → 49.5%; 96 → 100%. iters 24 was chosen.
- `e8_v1` rep 0 then showed ~100% missed frames **even with no agent** (`none`: 100%, median interval 33 ms, occasional 0.7 s gaps). `ioreg -n Root -d1` showed `CGSSessionScreenIsLocked = true`: with the session locked, Safari's requestAnimationFrame ran at ~30 Hz, so every 60 Hz deadline is missed regardless of load. The run was stopped and moved to `results/e8_v1_INVALID_screen_locked`; it is not used.
- Fix: `fg.py webgl` now logs `{"event":"screen","locked":...}` every 5 s, and the rerun (`e8_v2`, scratchpad `campaign5.sh`) starts only when the screen is unlocked and HID idle ≥ 120 s, after a fresh iters-24 calibration (`e8_cal2_24`).
- The synthetic renderer (`fg.py frames`) is offscreen MLX compute and does not depend on the display, so earlier session/factorial runs are unaffected.

## E9 (memory pressure) v1 — aborted by the swap guard; in-process unload does not relieve pressure (measured 2026-12-07)

Machine: M5 Mac17,2, 32 GB, macOS 27.2.1, AC. Agent: Qwen3.5-4B 4-bit, StreamingLLM(16K), mode `adaptive`. Command: `run.py session --name e9_v1 --script idle:30,launch:90,idle:45 --launch-mb 18432 --launch-hold 15 --max-swap-gib 4` (first block, rep 0, adaptive).
- Baseline memory used was 19.8 GiB including the agent (earlier campaigns started at 15–16.6 GiB), so an 18 GiB incompressible allocation exceeded RAM by ~6 GiB.
- Policy timeline from the launch start: compression 282 MB/s → S3 at 3.3 s; compression 4.7 GB/s → S4 at 6.1 s; model unloaded at 6.3 s; critical pressure from 11.7 s.
- Agent footprint: 3.60 GiB before → 3.38 GiB after the unload (−0.2 GiB), consistent with E4 (in-process unload returns little; the Metal driver keeps the rest until exit). Swap grew 0 → 4.4 GiB in 4 s (swap-out 0.6–2.3 GB/s) and the run's swap guard aborted the campaign at 15.2 s.
- Consequence: the policy reacts in time, but its S4 action is ineffective in-process. Data: `results/e9_v1` (one partial block, not used for numbers beyond this note).

Changes for E9 v2 (scratchpad `campaign6.sh`):
- `bgagent.py` mode `adaptive_exit`: S4 saves the 16K window and `execv`s the process (same pid, log, stdin), which returns all of its memory; the fresh process ticks sensors only and reloads when the policy allows work **and** headroom ≥ 1.25× the loaded footprint for 3 s.
- `run.py --launch-mb auto:<margin>`: the allocation is sized at each launch segment to (total − used + agent footprint − margin), i.e. it fits alone with 2 GiB to spare but not beside a resident agent. Each size is logged as a `launch_size` event.
- Modes: none, unthrottled, adaptive (in-process unload), adaptive_exit, adaptive_no_memory; 3 reps; preceded by a one-block smoke test of adaptive_exit.

## E10 v2 — benchmark under the policy, after the fallback fix (measured 2026-12-07 05:58–07:09)

Machine: M5 Mac17,2, 32 GB, macOS 27.2.1, AC. Model: Qwen3.5-4B 4-bit, StreamingLLM(16K) + search + code ("full") and full-context ReAct. Command: `run.py session --name e10_v2 --reps 3 --seed 7 --modes react,full,adaptive --agent-args="--workload mteval" --script idle:45,frames:60,idle:30,build:60,stream:45,idle:45,idle:150`; scored with `score_e10.py`.

| agent | accuracy (answered) | coverage | median latency | p90 |
|---|---|---|---|---|
| ReAct, unthrottled | 79% | 100% | 21.3 s | 39.2 s |
| ours, unthrottled | 54% | 100% | 5.2 s | 15.8 s |
| ours, adaptive | 41% | 38% | 245 s | 290 s |

- Paired on questions answered by both: adaptive − full: Δacc 0.0 (n=28; 0 discordant pairs). The lower accuracy under the policy comes from which questions it reached (the earliest ones), not from backing off.
- The user's programs (absolute): renderer missed 91% (ReAct) / 98% (ours unthrottled) / 0.3% (adaptive); stream 80 / 96 / 123 GB/s; build 12.6 / 10.7 / 6.8 s. The sess_v1 no-agent session gave 0%, 124 GB/s and 6.5 s. e10_v2 has no `none` block.
- Policy reasons in the adaptive block (rep 0): other-app GPU during the renderer; heat during compile and stream; the fan hold afterwards. Questions queue while it is paused.

## E9 smoke — adaptive_exit works (measured 2026-12-07 07:09)
- Auto-sized allocation: 21.5 GiB (used 12.5 GiB incl. agent, margin 2 GiB).
- Policy timeline: S3 at 10.3 s, S4 at 12.5 s; re-exec at 12.6 s; the fresh process's footprint was 0.018 GiB. It reloaded at 73.6 s (load 0.94 s), after the allocation loop ended at 67 s.
- Swap grew 0.5 GiB; peak compression 7.0 GB/s. Allocation time 18.4 s / 16.3 s for 21 GiB.

## fact_burst — burst pacing vs per-step pacing vs policy (measured 2026-12-07 07:13–08:36)
Machine: M5 Mac17,2, 32 GB, macOS 27.2.1, AC. Agent: Qwen3.5-4B 4-bit, StreamingLLM(16K), notes loop. Command: `run.py factorial --name fact_burst --reps 5 --seed 11 --modes none,burst:2:8,duty:0.2,adaptive --fgs idle,frames,stream,build`; table `make_s4_burst.py`.

| agent | renderer (pp) | bandwidth lost | build (pooled) | notes/min idle | extra W idle |
|---|---|---|---|---|---|
| per-step 20% | +9.2 [8.9, 9.6] | 7% [6, 8] | +4 [0, 8] | 6 [5, 7] | +4 |
| bursts 2 s/8 s | +10.8 [10.2, 11.4] | 7% [6, 9] | +1 [1, 2] | 8 [7, 10] | +5 |
| adaptive | +0.4 [0.1, 0.7] | 1% [−0, 2] | +1 [−1, 3] | 26 [17, 35] | +19 |

- Bursts recover throughput (consistent with E3) but not the harm: any fixed schedule runs during the user's work.
- In this run the policy's renderer interval excludes 0 (+0.4 [0.1, 0.7]; fact_v1 gave +0.4 [−0.2, 0.9]). The paper now says "under 1 point" instead of "no detectable harm".

## Which rule pauses the agent (2026-12-07, measured)
Source: policy tick `reason` fields in `experiments/paper_systems/results/{sess_v1,fact_v1}/agent_r*_adaptive.jsonl`, binned by foreground segment (script: scratchpad `reasons.py`). M5, Qwen3.5-4B 4-bit, StreamingLLM(16K).
- Renderer: GPU rule 99% (session), 98% (E1).
- Compile: CPU rule 97% (session; 92% with heat also), 96% (E1).
- Memory-bound app: CPU+heat 98% (session), CPU 99% (E1).
- Implication: the policy has no memory-bandwidth rule; bandwidth is protected only because the STREAM-like app keeps P-cores busy. A low-core bandwidth hog would go unseen.
- Label quirk: reason `battery_eco` is printed when heat alone selects S1 on AC (no reason string appended); behaviour correct, label misleading (`core/control/policy.py:240`).

## Renderer GPU share, independent check (2026-12-07, measured)
`fact_v1` no-agent frames blocks, 11,961 frames: median GPU frame time 8.35 ms of the 16.67 ms period = 50%. The I/O-registry per-process reading gives 48–66% for the same renderer alone.

## E9 v4 and the restart-resume bug (2026-12-07, measured)
`results/e9_v4`: M5 32 GB, Qwen3.5-4B 4-bit, StreamingLLM(16K); `run.py session --name e9_v4 --reps 3 --seed 16 --modes none,adaptive_exit,adaptive,unthrottled --script idle:30,launch:90,idle:45 --launch-mb 19456 --launch-hold 15 --block-swap-cap-gib 2.0`.
- Launch slowdown (rep 0/1/2): unthrottled +22/+24/+23%; in-process unload +19/+4/+4%; restart +4/+17/+6%. Swap growth only in rep 0 (unthrottled 2.3, in-process 2.6 — both stopped at the 2 GiB cap — restart 0.0) and rep 1 restart (1.5).
- Bug: restarted process's policy began at S0, skipping the 30 s unload dwell; fixed. Superseded by E9 v5.
- Unexplained: per-process GPU rule fired during the CPU-only hog phase.

## CPU-side DRAM traffic as a bandwidth signal (2026-12-07, measured from logs)
IOReport `AMCC RD+WR` (all DRAM traffic) minus `AGX RD+WR` (GPU) per policy tick, `sess_v1`/`fact_v1`: user idle ≤5.9 GB/s (p95 ≤3.5) with the agent running or paused; compile 8–21 GB/s; 4-thread memory-bound app ~115 GB/s. Can read negative while the agent runs (GPU traffic served from cache counts in AGX but not AMCC). Basis for the opt-in rule tested in E10.

## E6 Safari WebGL (2026-12-07, measured)
`results/e8_v2` (WEBGL_ITERS=24, 1 rep, 5 agents) and `results/e8b_v1` (WEBGL_ITERS=40, 3 reps, none/unthrottled/adaptive). M5, Qwen3.5-4B 4-bit, StreamingLLM(16K), screen unlocked, `caffeinate -d -i`.
- Safari unharmed by any agent: 1 dropped frame per ~3,565 in every block; median 17 ms, p95 18 ms.
- Safari GPU share ~21–22% (median of per-process reading while the agent is paused); 48 iterations collapses to ~3 fps even alone.
- Policy pauses during Safari anyway (above 5%): needless pause. Load vs. foreground-app priority not separated.

## Awake display trips the per-process GPU rule (2026-12-07, measured)
Per-process GPU reader (`core/monitor/sensors.py` `_GPUClientReader`, 3 s window): display awake via `caffeinate -d` → WindowServer 2.8% + iTerm2 1.4% ≈ 4–5% other-process GPU time (policy pauses at 5%, ramps from 1%). Display asleep (`pmset displaysleepnow`) → ~1.5%. Explains GPU-rule firing in e9_v4 and e10bw_v1. Experiments without a visible foreground app should run with the display asleep.
