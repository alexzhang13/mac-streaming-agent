---
title: Cold-resume probe
type: experiment
status: draft
updated: 2026-11-29
---

# Cold-resume probe

What loading the agent costs an app the user has left idle, and whether the swap file is part of that cost. The user chose this run after [Swap signals in the recorded runs](swap-signals-in-recorded-runs.md) could not answer it. (user, 2026-11-29) One run. The code is `experiments/swap/probe.py`.

A helper process stands in for an idle app. It fills 512 MB with counting integers and stops touching it. The agent then loads, sits paused, decodes, and pauses again. The helper then touches one byte of every page, timed in 8 MB pieces.

## Setup

- Machine: Apple M4 Pro, 24 GB, macOS 26.5.2, on power.
- Model: `mlx-community/Qwen3.5-4B-MLX-4bit`, 4-bit, through `core.runtime.load_model` and `StreamingLLM` with an 8,192 budget. MLX buffer cache capped at 256 MB.
- Command: `HF_HUB_OFFLINE=1 uv run python experiments/swap/probe.py`
- Results: `experiments/swap/results/20261129-150050/` (`samples.csv`, `summary.json`). 679 samples, median gap 0.34 s, longest 1.26 s. The run was from about 14:57 to 15:01.
- Before it started: memory used 17.0 GB, cached files 3.9 GB, free 2.7 GB, swap file 12.0 of 13.0 GB, pressure Normal.
- What else was running: the user was at the machine, with a game launcher frontmost. The GPU read 34 to 41% and the performance cores 36 to 57% for the entire run with the agent idle. Two benchmarks from another session had ended at 14:53 and 14:56. No other task from this project ran during the probe.
- The guard (`SafetyGuard` from `experiments/study/telemetry.py`, swap growth capped at 1.0 GiB, footprint at 4.5 GB) did not trip.
- "Pool" below is the RAM the compressor occupies. Rates are in MB/s of original page size.

## Results

| Phase | Length | Compressed | Swapped out | Pool, start to end | Pressure |
| --- | --- | --- | --- | --- | --- |
| 1. Helper idle, no agent | 60 s | 4,711 MB | 0 | 3.89 to 4.76 GiB | 1 |
| 2. Agent loaded, paused | 60 s | 15,460 MB | 363 MB | 4.75 to 7.95 GiB | 2 |
| 3. Agent decoding | 60 s | 0 | 0 | 7.93 to 5.14 GiB | 2, then 1 |
| 4. Agent paused again | 30 s | 0 | 0 | 5.14 to 4.99 GiB | 1 |
| 6. Agent unloaded | 20 s | 0 | 0 | 4.69 to 4.46 GiB | 1 |

**The helper was compressed before the agent existed.** By the end of phase 1, 536 MB of its memory was in the compressor and 16 MB was resident. Almost all of phase 1's compression fell in one 10 s stretch, when wired memory rose from 5.5 to 7.6 GiB and the GPU read 84%. Nothing in the probe does that.

**The load.** It took 2.6 s and left the process at 2,730 MB.

- In the first 5 s, 8,012 MB was compressed and the pool went from 4.75 to 9.14 GiB. Pressure went to 2 and stayed there for the minute.
- 38 to 41 s after the load, with the agent idle, 363 MB went to the swap file: 37, 252, 414, and 345 MB/s on four samples. Wired memory was rising from 6.5 to 8.3 GiB and the GPU read 100%. The swap file grew 338 MiB and did not shrink after the agent unloaded.

**The paused agent's weights were in the compressor, at about one to one.** On the first sample after decoding began, 2.36 GB was decompressed in 0.34 s and the pool fell from 7.92 to 5.74 GiB, which is 2.18 GiB. Tokens were flowing 0.68 s after the start, then at a median of 66.5 tok/s. After the second pause the weights stayed resident for the 30 s that was watched.

**Getting the helper back.** All 512 MB, with 537 MB compressed:

| Touch | Total | Median per 8 MB | Longest 8 MB |
| --- | --- | --- | --- |
| After the agent phases, compressed | 69.3 ms | 1.04 ms | 2.36 ms |
| Again at once | 0.31 ms | 0.005 ms | 0.013 ms |
| After 20 s idle, still resident | 0.36 ms | 0.005 ms | 0.035 ms |

Swap-in during the touch was 1.3 MB/s at most. The helper came back from the compressor. None of it was in the swap file.

**Other apps**, by `top`'s compressed column, before the load and a minute after: the Cursor extension host 280 to 1,151 MB, Docker 105 to 259 MB, a second Cursor helper 304 to 375 MB, the game launcher 54 to 120 MB, Cursor 110 to 175 MB, Safari 942 to 974 MB.

**The same column was wrong for the agent.** It read 2,589 MB after the load and 2,544 MB after decoding. By then the pool had fallen 2.8 GiB, nothing had been compressed for 90 s, and the pool fell only 0.4 GiB when the agent unloaded. So the weights were not in the compressor at the second reading.

**The policy, replayed.** The samples were fed to `AdaptivePolicy` with only the memory inputs filled in. This is open loop: the real agent did not act on it.

- It went to `TRIM_MEMORY` in phase 1, on 1,238 MB/s of compression, with no agent loaded.
- It went to `TRIM_MEMORY` 3 s after the load began and to `EVICT_COLD` 3 s after that, on compression above 2,300 MB/s. That is 35 s before the swap-out.
- Headroom over model size never fell below 1.38. The policy acts on it below 0.50.
- The swap file went from 92% to 94% full.

## What this says

- **Coming back from the compressor is cheap.** 512 MB returned in 69 ms, and no 8 MB piece took longer than 2.4 ms. The integers are easy to compress, so real app memory may be slower.
- **The swap file is where the agent's cost would be, and this run has one case of it.** A burst of wired GPU memory from something else compressed 4.6 GB and swapped nothing while the agent was absent. A similar burst with the agent resident and paused swapped out 363 MB. One of each, neither controlled.
- **A paused agent is not held hot, and compressing it frees nothing.** The weights took as much room in the compressor as outside it. That leaves the pool 2.2 GiB larger when the next demand arrives.
- **The policy does not need a swap input to notice.** Compression crossed its line 35 s before swap-out did. How full the swap file is moved two points.
- **The policy would unload a model within about 6 s of loading it.** The load's own compression burst scores as severe memory pressure. Nothing in the policy tells a burst the agent caused from one the user caused.

## What this does not show

- What it costs an app to come back from the swap file. Nothing the probe timed was in it.
- Whose memory the 363 MB was.
- What the bursts of wired memory were. They came with the user's GPU use and were not identified.
- Whether the swap-out happens without the agent in the same burst. The comparison is one event against one event.
- How much of other apps was compressed. The per-process column misread the one process that could be checked.
- The agent's own compressed size, read directly. The probe now records it per phase from `task_info`; that was added after this run.
