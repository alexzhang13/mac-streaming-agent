---
title: 4B quantization quality and matched policy profiling pilot
type: experiment
status: draft
updated: 2026-12-03
---

# 4B quantization quality and matched policy profiling pilot

The user approved a larger MLX model test and adaptive-versus-full-burst profiling over the same demo/load, then canceled the 9B model and requested its removal and Qwen3.5-4B in 8-bit instead. The approval covers these model experiments; the foreground-responsiveness and privacy constraints still apply. (user, 2026-12-03)

## Current selection

The user subsequently chose to stay with the original `mlx-community/Qwen3.5-4B-MLX-4bit` and canceled the8-bit trial (user,2026-12-03). Runtime and launcher defaults were already4-bit; the experimental profiler default is now4-bit too. The8-bit weights remain downloaded but unused; no8-bit inference was performed. The profiling setup and stopped-run evidence are retained, with further runs deferred until safe memory conditions. This supersedes the candidate selection below, which records the historical attempt.

## Five-minute demo comparison: preparation only (2026-12-03)

The user requested a five-minute policy-on versus policy-off benchmark and explicitly
instructed that nothing be run. Source/process inspection found an open native OpeningNight
app, no matching running TinyJarvis/model-policy benchmark process, and only the previous
stopped no-model baseline in this experiment's profiling results. This is a point-in-time
observation. No model, demo server, workload, sensor session or test suite was launched.

The prepared [protocol and source audit](../../experiments/model_policy/FIVE_MINUTE_PLAN.md)
propose sequential 300-second post-readiness arms with the original 4-bit 4B, 4K context,
identical prompts/notification settings, isolated fresh state and all 25 current scenes
released every 12 seconds. Only resource-policy enforcement differs; sensing differences
are measured as part of the treatment. Demo-only versus added CPU/GPU load is pending
user preference. There are no new performance results.

Existing `profile.py` always starts synthetic load, caps the demo at scene 7 and needs a
synchronized source/capture start. Its report hardcodes the old 180-second load schedule
and lacks progress/policy/capture graphs. The normal adaptive and full-blast launchers
change notification/capture behavior as well as enforcement, so comparing them directly
would confound the result. Manifest freezing, overlap detection, final counters and
stopped-run handling also need strengthening. These are implementation tasks, not fixes
already made. The 180-second schedule below remains historical evidence.

Planned figures align resource use, memory/swap, thermals, actual policy actions,
cumulative tokens/tokens per wall second, capture coverage and notification latency.
Save verbatim notifications/evidence for usefulness review. Whole-Mac power is not
model-only; frame intervals are not input latency; lower resource use alone does not
prove less foreground interference. A quiet demo can leave both arms at S0. A later
foreground-load/no-agent baseline experiment would address contention more directly.
Existing safety limits remain; no guard relaxation is proposed.

### Continuous work on quiet screens (user clarification, 2026-12-03)

The user clarified that ordinary background processing, including on quiet screens,
is itself the workload to compare. No synthetic contention is needed to observe the
policy's effect on that work. The protocol now requires a cause-labeled activity timeline
and reasoning turns/minute alongside throughput, resource use and capture coverage.
Source inspection confirms chatty `work()` revisits existing evidence at a minimum
five-second start interval, while policy S2/S3 can pause inference and S4 can unload.
Even quiet battery/fanless operation targets S1 (20% duty). Policy off pins S0 but still
has normal turn scheduling and can produce IDLE. Notification silence is not a measure
of inactivity. No runtime changes or experiments were made for this clarification.

### Readiness recheck (2026-12-03)

A later read-only readiness check found an independently started `core.agent --debug
--with-llm --launch-hud --model mlx-community/Qwen3.5-4B-MLX-4bit --full-blast --duration 380`
process (PID28597 at inspection), alongside the existing native demo. This supersedes
only the earlier point-in-time observation that no agent was running. It was not started
or stopped by this preparation task, and its command alone does not identify it as a
matched policy-comparison arm. The profiler still always starts synthetic load and caps
scene playback at index7; expanded reporting and synchronized demo-only300-second arms
remain unimplemented. Existing demo/HUD binaries are present; benchmark readiness is
not established by that fact. No extra model, workload or tests were launched.

## Machine and selected models

Apple M4 Pro, 24 GiB unified memory, macOS26.5.2. Real user applications remained open; host state changed during setup. Runs are sequential with guards and isolated output directories. No activity content is sent to a cloud model.

- Existing baseline: `mlx-community/Qwen3.5-4B-MLX-4bit`, cached locally, 4-bit MLX, group64.
- Canceled candidate: [mlx-community/Qwen3.5-4B-MLX-8bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-8bit), pinned revision `5319bbbe4f1cbe6c0b3c80f4f7de4f0338c3906d`. Downloaded configuration specifies affine8-bit/group64, hidden size2560. The weight file is5,136,696,107 bytes. Reading only safetensors headers gives4.163GiB language tensors and0.621GiB vision tensors; these are file-layout measurements, **not runtime RAM measurements**. The experiment uses text-only loading and local OCR, not a vision tower.
- Canceled candidate: `mlx-community/Qwen3.5-9B-MLX-4bit`, revision `938d8919941c6e7efd3c7150eff7fe9d12afa631`. It was downloaded but never loaded: preflight had only4.4–5.1GiB host headroom against the planned7GiB requirement. At the user's request, Hugging Face cache deletion removed5,977,068,992 bytes, and absence of its model-cache directory was verified. Its experiment records remain for provenance; weights do not.

Download authorization was explicit. Both downloads used `huggingface_hub.snapshot_download` with pinned revisions and one download worker, without loading weights. Repository source files and logs are in `experiments/model_policy/`; private/generated data stays under its ignored `results/20261203/` directory.

## Quality protocol and completed baseline

Run the same six independently prepared held-out cases/fifteen planned turns, seed42, 4096-token stream, same tools and response limits. Expected judgments are not sent to the model. Include repeated static-screen opportunities, source constraints, arithmetic, hypothetical claims, resolved/empty negatives and multiple foreground/background windows. Keep experimental grounding/review stages off to isolate quantization. Freeze the baseline's actual agent source and templates, because another task was editing the shared checkout during setup. `quality_replay.py` now accepts `--model`, `--prompts-dir` and `--harness-source` for this purpose.

The completed4-bit baseline command:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python experiments/env/quality_replay.py --out experiments/model_policy/results/20261203/quality4b_complete --model mlx-community/Qwen3.5-4B-MLX-4bit --cases experiments/env/quality_cases_holdout.json --seconds 240 --rss-gib 3
```

All six cases completed; sampled peak tree RSS1.693GiB, exit0. This does not establish the total resident requirement under a different host state. An earlier attempt failed on string fixture window IDs, which the runner now maps to numeric observation IDs; that attempt is saved separately and excluded from the completed score.

The independent evaluator saw this output as blind candidateA (without model metadata): **4/11 emitted notifications useful**. Three of five positive cases produced at least one useful message. Only the booking case produced two distinct useful static-screen messages. The dedicated resolved/empty negative produced one false alert in two turns, and an unrelated completed background task also triggered a false alert. All source passages, outputs, attempts and per-message judgments are preserved in `judge/A/`. This is a targeted development sample, not a general live-user quality estimate.

The intended8-bit counterpart uses the pinned snapshot, frozen prompts and archived4-bit agent source:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python experiments/env/quality_replay.py --out experiments/model_policy/results/20261203/quality4b8_complete --model /Users/alzhang/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-8bit/snapshots/5319bbbe4f1cbe6c0b3c80f4f7de4f0338c3906d --prompts-dir experiments/model_policy/results/20261203/frozen_prompts --harness-source experiments/model_policy/results/20261203/quality4b_complete/source-loop.py --cases experiments/env/quality_cases_holdout.json --seconds 360 --rss-gib 5.5
```

**Not loaded.** Its preflight refused4.45GiB measured headroom against a6GiB requirement. Headroom briefly reached7.4GiB after the user freed memory, then declined again before the candidate run. No8-bit generations or quality score exist. The cache download and configured command are not evidence of improved reasoning.

## Matched profiling setup

`experiments/model_policy/profile.py` supervises one arm and `load_worker.py` supplies fixed scheduled jobs. Proposed order: no-model baseline, full/adaptive/adaptive/full (ABBA), each180seconds. Every arm uses the same native Opening Night source app and frozen prompt/harness, 4K context, seed42, fresh KV and memory, same notification settings; only policy enforcement changes. Scene releases occur every25seconds. The agent is pinned to the isolated workspace window, excluding its own logs, notifications and control-room scoring data.

The30Hz foreground schedule is quiet0–40s, CPU40–75s, GPU75–110s, mixed110–145s, recovery145–180s. A CPU job hashes12MiB; a GPU job performs two2048-square FP16 matmuls. Each scheduled job records service time, lateness and completion time. First15seconds are warmup. Equal release times do not imply equal capture/ingestion: adaptive sensing is part of the treatment and its coverage must be measured.

External1Hz telemetry captures startup through unload: host/agent memory, compression, swap, CPU/GPU utilization, P-states, subsystem and whole-Mac power, die/battery temperature and fanRPM. The worker publishes actual MLX active/cache/peak memory, KV size, pending inputs, capture status, decoded work, and recommended/running strategy. Missing channels stay unavailable. Whole-system watts are not model-only watts. Browser animation-frame probes log frame intervals and visibility without appearing in the source document. The isolated native workspace was visually checked and its probes produced approximately60frames/second before the run; that alone is not a contention result.

The agent's previous hardcoded3GiB model-size policy input was replaced with the loaded parameter arrays' actual byte count, so an8-bit/9B model does not receive the4-bit size estimate. This is implementation correction, not evidence that the policy is better.

Safety: normal host pressure before load;6GiB headroom and5.5GiB treeRSS/physical-footprint cap for4B8-bit; stop at warning pressure, <1GiB headroom,0.75GiB swap growth, >25MB/s swap-out for three samples,84C die temperature or wall deadline. Known competing model tests are refused/stopped to avoid overlapping models. Safety stops are retained as results, not silently bypassed.

## Actual profiling outcome: baseline stopped

Executed the no-model baseline only:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python experiments/model_policy/profile.py --out experiments/model_policy/results/20261203/policy/baseline --mode baseline --window-id 268642 --duration 180 --prompts-dir experiments/model_policy/results/20261203/frozen_prompts
```

The host reached memory warning (pressure2) at117.3seconds, during mixed load. The supervisor stopped its foreground load; **no LLM was present**. The arm is incomplete, and no full/adaptive model arm has run. This uncontrolled pilot does not establish which process caused the host warning. The experiment's own native demo/server were closed afterward. A follow-up reading still showed warning pressure and3.74GiB headroom.

Saved raw files: `policy/baseline/telemetry.jsonl`, `foreground.jsonl`, `timeline.jsonl`, metadata and `guard.json`; common UI probes remain in `demo_server/ui-probes.jsonl`. `report.py` produced `policy/profile-timeseries.png`, `summary.json` and `report.md`, clearly marking the arm incomplete. These are partial measurements, **not a policy comparison**.

The user-requested8-bit model is downloaded and selected, but safely loading it and completing matched profiling require more stable free memory. No claim that8-bit fixes usefulness, nor that adaptive beats full burst, is supported yet.

## Verification

Relevant lightweight tests passed60 cases (Opening Night, HUD payload, live cadence, grounding, prompt boundaries and reset). Experiment scripts compile; the probe script passes `node --check`. The native source window rendered the intended workspace and posted frame samples. These checks validate setup mechanics, not model quality or policy superiority.
