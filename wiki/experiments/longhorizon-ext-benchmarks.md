---
title: External multi-turn benchmarks (OOLONG, MT-Eval, MemoryAgentBench, τ²-airline) vs full-context ReAct
updated: 2026-12-06
status: done
---

# External multi-turn benchmarks vs full-context ReAct

This extends the [long-horizon ablation](longhorizon-ablation.md) with four external benchmarks: three as the user requested on 2026-12-02, and τ²-bench airline, which the user added on 2026-12-05. Each benchmark is streamed into TinyJarvis in increments: screen observations, conversation turns, or document chunks. Each is run under the same five conditions:

1. Full-context ReAct baseline
2. +Ring-KV
3. +Memory
4. TinyJarvis
5. TinyJarvis without Ring-KV

## Setup

- **Machine:** Apple M5 (Mac17,2), 32 GiB, macOS 26.7.2 (as recorded 2026-12-02; the 2026-12-05/06 runs were on macOS 27.2.1, per `sw_vers`), mlx 0.32.5, mlx-lm 0.32.2. This is the same machine as the first ablation.
- **Model:** `mlx-community/Qwen3.5-4B-MLX-4bit`, greedy decoding.
- **Context sizes:** Ring-KV is 16K tokens with q8 cache and the custom kernels. The baseline and TinyJarvis−Ring use a growing stock bf16 KV cache.
- **Speculative decoding:** off. The harness pins `speculative=False`.
- **Process isolation:** each (condition, benchmark) cell runs in its own fresh process.
- **Memory guards:** process 12 GiB, host 28.5 GiB.
- **Command:**
  ```
  uv run --with nltk --with emoji --with langdetect python -m experiments.benchmarks.streaming_suite.paper_matrix --phase ext
  ```
  The extra packages are MT-Eval's instruction checker. They live in an ephemeral environment and are not project dependencies.
- **Code:** `experiments/benchmarks/streaming_suite/multiturn_bench.py` and `airline_bench.py` + `tau2_server.py` (τ²), with the CLI in `run_suite.py` (`--bench oolong|mteval|mab|tau2`).
- **Telemetry:** `streaming_suite/sysmon.py`, 5 s whole-machine samples over the campaign.
- **Results:** `experiments/benchmarks/results/streaming_suite/paper2/ext/<bench>/<condition>/`.
- **Report:** `paper_report --phase ext`, which writes `paper2/ext/report/{tables.md,stats.json}` and `wiki/report/figures/fig30–fig32`.

### How each benchmark is fed

All three use the same feeder (`Feeder`). It splits text into observations of at most 950 characters, because the agent puts at most 1,000 body characters of an observation into its stream. Observations are fed through the normal screen path: `ReplayScreen` → `tick` → inbox → stream. The memory folder therefore logs every observation verbatim, exactly as it would for real screen activity. Questions are asked with mark/rollback, so one question never sees another, except in MT-Eval, where replies are meant to stay in the stream.

| Benchmark | Source | What is streamed | What is asked | Scorer |
|---|---|---|---|---|
| OOLONG-synth | `oolongbench/oolong-synth` test split, windows of 32K and 64K tokens, 7 source datasets, 1 window each | one observation per data item (`Date ‖ User ‖ Instance`, labels hidden) | 6 questions per window, round-robin over the counting, user and timeline families; 84 questions | official `synth_process_response` logic: exact match, comparison wording, 0.75^\|error\| partial credit on counts |
| MT-Eval | `wckwan/MT-Eval` `recollection_multi_cls` (10 dialogues) and `recollection_multi_global-inst` (28 dialogues) | user turns as chat; the agent's own replies stay in context. Between turns, 3,000 tokens of real desktop activity (ProAgentBench event text), so the turn-1 instruction leaves a 16K window after about turn 5 | every inference turn; 370 turns | `cls`: gold label as a substring of the reply after removing punctuation. `global-inst`: MT-Eval's IFEval-derived `check_following` |
| τ²-bench airline | `sierra-research/tau2-bench` @ 65e418b, `base` split (50 tasks), cloned to `experiments/benchmarks/data/tau2-bench` with its own Python 3.12 venv | 5 sessions × 10 customers. One agent and one stream per session; conversations stay in context. The airline `policy.md` is fed once at session start as "Airline Ops Portal" observations, with 3,000 tokens of ProAgentBench desktop activity between customers. Every condition gets the 14 airline tools. The customer is simulated by the same local Qwen3.5-4B with τ²'s user-simulator prompt and the task scenario, on its own fresh stream | the customer conversation itself. It ends on ###STOP###/###TRANSFER###/###OUT-OF-SCOPE###, at τ²'s max_steps=100 (agent messages, airline tool calls and results, user messages; our memory tools not counted), or at max_errors=10 | τ²'s own code via `tau2_server.py`: DB hash against the gold replay × COMMUNICATE with the non-LLM `substring` scorer (the airline reward basis). The do-nothing floor is 23/50 |
| MemoryAgentBench | `ai-hyz/MemoryAgentBench` | the context as one document of ≤950-character observations | official long-context-agent query templates; 15 questions per context (all for DetectiveQA) | EventQA and FactConsolidation: `substring_exact_match`. ICL: `exact_match` on the label number. DetectiveQA: option letter. The last two use the flexible parsing the authors recommend. The headline is the macro average over competencies |

MemoryAgentBench subsets, chosen because they have deterministic metrics and contexts of at most about 135K tokens:

| Competency | Source | Contexts |
|---|---|---|
| Accurate retrieval | `eventqa_65536` | 5 |
| Conflict resolution | `factconsolidation_sh_64k`, `factconsolidation_mh_64k` | 1 each |
| Test-time learning | `icl_banking77_5900shot_balance`, `icl_trec_coarse_6600shot_balance` | 1 each |
| Long-range understanding | `detective_qa` (shortest) | 3 |

Not run, and why:
- **Need an LLM judge:** LongMemEval, InfBench-Sum, and MT-Eval refinement / expansion / follow-up are scored by GPT-4. A cloud judge was not used.
- **Context too long:** RULER-QA and full EventQA are 197K–3M tokens, beyond the model's 262K trained window or impractical on this machine.
- **Download too large:** OOLONG-real is a 20 GB download.

The tool guide in each question names only the tools that condition has, as in the EMem and ProAgent adapters:
- **Memory conditions:** told that the observations are logged verbatim in `log/` and that they may `search`, `read` or use `python` on them.
- **MT-Eval memory conditions:** also told that earlier turns are in `sent/`.

## Progress

> **Done 2026-12-06.** Every cell below is finished; see Results. The TODO in [ext-benchmarks-TODO.md](ext-benchmarks-TODO.md) is closed. Earlier note: **TODO (paused 2026-12-02 at the user's request):** finish the reruns, then write up the results. Remaining:
> - DetectiveQA (`mab_lru`) for no_repl, full and full_unbounded: about 1 h.
> - OOLONG ×5: about 6–8 h.
>
> The matrix resumes where it stopped, skipping cells that have a `summary.json`. Tell the kernel session (`mac-streaming-agent-e6`) before using the GPU. Command:
> ```
> uv run --with nltk --with emoji --with langdetect python -m experiments.benchmarks.streaming_suite.paper_matrix --phase ext --benches mab_lru,oolong
> ```
> Then:
> - Run `uv run --with matplotlib python -m experiments.benchmarks.streaming_suite.paper_report --phase ext`, which writes the tables, stats and fig30–32.
> - Fill in Results below, add the LaTeX section, and update the README.

| Cell | Status |
|---|---|
| pilot (6 cells: TinyJarvis + baseline × 3 benchmarks, 5 questions or 1 dialogue each) | done 2026-12-02, plumbing and timing only |
| ext: MT-Eval baseline, +Ring | done: 0.842 and 0.766 |
| ext: MT-Eval +Ring+Mem, TinyJarvis, TinyJarvis−Ring | done (v2): 0.687, 0.671, 0.811; 5–6 tool calls in 380 turns |
| ext: MAB × 5 | done; macro scores before the DetectiveQA fix: baseline 0.663, +Ring 0.476, +Ring+Mem 0.416, TinyJarvis 0.469, TinyJarvis−Ring 0.646. AR, CR and TTL stand; LRU is being rerun (fix 2) |
| ext: MAB DetectiveQA × 5 (`mab_lru`) | done 2026-12-05: 0.80 / 0.80 / 0.75 / 0.75 / 0.70 |
| ext: OOLONG × 5 | done 2026-12-06: 0.276 / 0.343 / 0.279 / 0.231 / 0.336 |
| ext: τ²-airline × 5 | done 2026-12-06: 0.44 / 0.26 / 0.44 / 0.28 / 0.40. The first baseline attempt was stopped at task 15 to add τ²'s step/error caps, then rerun |

Harness fix 1 (2026-12-02):
- **Bug:** the first MT-Eval runs of the memory conditions had no fallback when the agent spent every tool step without replying. TinyJarvis gave 10 empty replies out of 370 turns. The question probe that the other benchmarks use already had a "stop calling tools, answer now" turn.
- **Fix:** `chat_turn` now has the same fallback.
- **Superseded scores** (+Ring+Mem 0.687, TinyJarvis 0.645): moved to `paper2/ext_superseded/mteval_v1_no_fallback/` and not used in the results.
- **Unaffected:** conditions without tools use a single step, so they cannot return an empty reply.

Harness fix 2 (2026-12-02, measured):

The OOLONG baseline scored 0.036. Inspecting the samples showed this was the harness, not the model.
- **OOLONG truncation:** with a 240-token cap, 70 of the 84 replies hit the cap mid-reasoning (counting item by item) before writing the `Label:`/`User:`/`Answer:` line.
- **DetectiveQA truncation:** 9–19 of 20 replies hit the 320-token cap, depending on condition.
- **DetectiveQA scorer:** the "flexible" option parser fell back to matching any standalone capital A–D, which credited prose such as "A man ...". Rescoring the stored 300-character prefixes strictly drops baseline LRU from 0.60 to 0.25.

Fixes:
- `probe_without_polluting` takes an optional `needs_final(reply)` check and `final_hint`. If the reply lacks the requested answer format, one more no-tool turn asks for only the final answer, with the reasoning still in context and the question's format sentence repeated. The default is off, so the EMem/ProAgent paper runs are unaffected.
- OOLONG gets a 768-token cap plus that check.
- DetectiveQA gets the check, and a bare capital letter only counts in replies of 80 characters or fewer.
- The meta field `forced_final` records when the fallback fired.

Data handling:
- The v1 OOLONG runs moved to `paper2/ext_superseded/oolong_v1_240tok/`.
- MAB's other sources (EventQA, FactConsolidation, ICL) were not affected. EventQA and ICL never hit the cap, and FactConsolidation is scored by substring. Their rows stand.
- DetectiveQA is rerun as `paper2/ext/mab_lru/<cond>/`, and `paper_report` merges those rows over the old ones.
- MAB cost numbers refer to the original full-MAB runs.

Smoke check of the fix (scratchpad, 1 agnews 32K window, 3 questions):
- Baseline: 1/3; forced answers now parse.
- TinyJarvis: 0/3, about 100 s per tool-using question.

Pilot timings: TinyJarvis ingests about 1,000 tok/s. OOLONG questions that use tools take about 30 s each. The baseline MAB cell peaked at 8.15 GiB at 134K tokens.

## Results

**Final (2026-12-06).**
- **Provenance:** all numbers were measured on this machine with the setup above.
- **How generated:** `uv run --with matplotlib python -m experiments.benchmarks.streaming_suite.paper_report --phase ext` → `paper2/ext/report/{tables.md,stats.json}`, figures fig30–fig33.
- **Statistics:** CIs are 95% bootstrap; paired differences are over the same questions or tasks, with 2,000 resamples.
- **Which macOS each run used:**
  - MT-Eval and MAB AR/CR/TTL ran 2026-12-02, on the macOS version recorded in Setup.
  - DetectiveQA reruns, OOLONG and τ² ran 2026-12-05/06 on macOS 27.2.1, after the kernel fix in [m5-nax-kernels.md](m5-nax-kernels.md).

![quality](../report/figures/fig30_ext_quality.png)

### Quality

| Condition | OOLONG-synth (n=84) | MT-Eval (n=380 turns) | MAB macro AR/CR/TTL/LRU (n=155) | τ²-airline pass^1 (n=50) |
|---|---:|---:|---:|---:|
| ReAct full-context (baseline) | 0.276 [0.187, 0.370] | **0.842** [0.805, 0.876] | **0.713** [0.642, 0.782] | **0.440** [0.300, 0.580] |
| +Ring-KV 16K | **0.343** [0.248, 0.445] | 0.766 [0.724, 0.803] | 0.538 [0.462, 0.610] | 0.260 [0.140, 0.400] |
| +Ring-KV +Memory | 0.279 [0.187, 0.372] | 0.687 [0.639, 0.732] | 0.516 [0.439, 0.590] | **0.440** [0.300, 0.580] |
| TinyJarvis (Ring + Memory + REPL) | 0.231 [0.150, 0.316] | 0.671 [0.624, 0.718] | 0.544 [0.466, 0.617] | 0.280 [0.160, 0.400] |
| TinyJarvis − Ring-KV (full context) | 0.336 [0.238, 0.435] | 0.811 [0.771, 0.850] | 0.683 [0.601, 0.758] | 0.400 [0.260, 0.540] |

Notes:
- **τ² do-nothing floor:** an empty conversation scores 0.46 (23 of 50 tasks need no DB change and no required statement; measured with `tau2_server.py`).
- **τ² non-trivial tasks (n=27), pass^1:** baseline 0.185 (5/27), +Ring 0.111, +Ring+Mem **0.296** (8/27), TinyJarvis 0.074 (2/27), TinyJarvis−Ring 0.259.
- **DetectiveQA (LRU, n=20):** 0.80 / 0.80 / 0.75 / 0.75 / 0.70, in the table's condition order.

### Component ablation (paired differences, one component at a time)

| Step | OOLONG | MT-Eval | MAB | τ²-airline |
|---|---:|---:|---:|---:|
| **Ring-KV** (+Ring − ReAct) | +0.067 [−0.047, +0.176], p=0.25 | −0.076 [−0.118, −0.037], p<0.001 | −0.175 [−0.272, −0.083], p=0.001 | −0.180 [−0.320, −0.040], p=0.02 |
| **+Memory tools** (+Ring+Mem − +Ring) | −0.064 [−0.173, +0.052], p=0.25 | −0.079 [−0.126, −0.032], p=0.002 | −0.022 [−0.092, +0.047], p=0.52 | **+0.180** [+0.060, +0.300], p=0.006 |
| **+REPL** (TinyJarvis − +Ring+Mem) | −0.048 [−0.154, +0.060], p=0.40 | −0.016 [−0.045, +0.013], p=0.30 | +0.028 [−0.039, +0.094], p=0.42 | **−0.160** [−0.260, −0.060], p<0.001 |
| **Ring-KV, with tools** (TinyJarvis − TJ−Ring) | −0.105 [−0.208, −0.001], p=0.047 | −0.139 [−0.184, −0.097], p<0.001 | −0.139 [−0.238, −0.053], p=0.002 | −0.120 [−0.260, +0.020], p=0.12 |
| **Memory+REPL, full context** (TJ−Ring − ReAct) | +0.060 [−0.049, +0.173], p=0.30 | −0.032 [−0.076, +0.013], p=0.20 | −0.030 [−0.094, +0.030], p=0.34 | −0.040 [−0.200, +0.140], p=0.72 |
| **TinyJarvis vs baseline** | −0.045 [−0.158, +0.065], p=0.44 | −0.171 [−0.226, −0.116], p<0.001 | −0.169 [−0.269, −0.076], p<0.001 | −0.160 [−0.300, −0.020], p=0.03 |

### Breakdowns

![groups](../report/figures/fig31_ext_groups.png)

| OOLONG | 32K | 64K | counting | timeline | user |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.299 | 0.254 | 0.300 | 0.323 | 0.200 |
| +Ring | 0.348 | 0.337 | 0.432 | 0.264 | 0.280 |
| +Ring+Mem | 0.270 | 0.287 | 0.351 | 0.200 | 0.240 |
| TinyJarvis | 0.245 | 0.216 | 0.189 | 0.291 | 0.240 |
| TinyJarvis−Ring | 0.323 | 0.350 | 0.246 | 0.370 | 0.440 |

| MT-Eval | cls | global-inst | turns 1–4 | turns 5–9 |
|---|---:|---:|---:|---:|
| Baseline | 0.770 | 0.868 | 0.868 | 0.825 |
| +Ring | 0.520 | 0.854 | 0.888 | 0.684 |
| +Ring+Mem | 0.580 | 0.725 | 0.862 | 0.570 |
| TinyJarvis | 0.580 | 0.704 | 0.829 | 0.566 |
| TinyJarvis−Ring | 0.830 | 0.804 | 0.875 | 0.768 |

| MAB | AR | CR | TTL | LRU |
|---|---:|---:|---:|---:|
| Baseline | 0.920 | 0.300 | 0.833 | 0.800 |
| +Ring | 0.587 | 0.133 | 0.633 | 0.800 |
| +Ring+Mem | 0.547 | 0.100 | 0.667 | 0.750 |
| TinyJarvis | 0.560 | 0.133 | 0.733 | 0.750 |
| TinyJarvis−Ring | 0.933 | 0.300 | 0.800 | 0.700 |

τ²-airline:

| Condition | customers 1–3 | customers 4–10 | non-trivial | trivial | DB-only | ended by customer / 100-step cap / 10-error cap | airline / memory tool calls | Tasks with memory use |
|---|---:|---:|---:|---:|---:|---|---|---:|
| Baseline | 0.533 | 0.400 | 0.185 | 0.739 | 0.48 | 32 / 17 / 1 | 358 / 0 | — |
| +Ring | 0.267 | 0.257 | 0.111 | 0.435 | 0.28 | 37 / 12 / 1 | 424 / 0 | — |
| +Ring+Mem | 0.533 | 0.400 | 0.296 | 0.609 | 0.46 | 43 / 4 / 3 | 363 / 45 | 13 |
| TinyJarvis | 0.400 | 0.229 | 0.074 | 0.522 | 0.30 | 37 / 12 / 1 | 365 / 62 | 18 |
| TinyJarvis−Ring | 0.400 | 0.400 | 0.259 | 0.565 | 0.42 | 29 / 20 / 1 | 302 / 0 | 0 |

Paired over the 50 tasks: +Ring+Mem passes 8 tasks that TinyJarvis fails, and TinyJarvis passes none that +Ring+Mem fails. On those 8 tasks, TinyJarvis's failures split evenly:
- 4 ended with a wrong DB state. The booking was not completed, or it was completed with the wrong arguments.
- 4 hit the 100-step cap.

### Cost

| Bench | Condition | Peak footprint | Decode tok/s (all / late 25%) | Prefill tok/s | Tool calls | Wall |
|---|---|---:|---:|---:|---:|---:|
| OOLONG | Baseline | 7.70 GiB | 22.9 / 22.9 | 462 | 0 | 4,969 s |
| OOLONG | +Ring | 3.83 GiB | 40.5 / 40.5 | 951 | 0 | 1,828 s |
| OOLONG | +Ring+Mem | 3.65 GiB | 40.9 / 41.1 | 968 | 300 | 2,544 s |
| OOLONG | TinyJarvis | 3.58 GiB | 40.7 / 40.7 | 914 | 418 | 7,240 s |
| OOLONG | TinyJarvis−Ring | 7.89 GiB | 23.4 / 22.1 | 439 | 356 | 13,182 s |
| MT-Eval | Baseline | 4.94 GiB | 38.4 / 33.8 | 827 | 0 | 2,339 s |
| MT-Eval | +Ring | 3.86 GiB | 41.1 / 40.8 | 1,052 | 0 | 1,970 s |
| MT-Eval | +Ring+Mem | 3.60 GiB | 41.1 / 40.9 | 1,062 | 8 | 1,910 s |
| MT-Eval | TinyJarvis | 3.63 GiB | 41.0 / 40.9 | 1,052 | 9 | 2,126 s |
| MT-Eval | TinyJarvis−Ring | 4.93 GiB | 38.0 / 33.4 | 815 | 8 | 2,541 s |
| MAB | Baseline | 8.45 GiB | 14.6 / 14.6 | 406 | 0 | 3,662 s |
| MAB | +Ring | 3.88 GiB | 41.0 / 41.0 | 1,041 | 0 | 1,431 s |
| MAB | +Ring+Mem | 3.60 GiB | 41.0 / 41.0 | 1,043 | 25 | 1,536 s |
| MAB | TinyJarvis | 3.62 GiB | 41.1 / 41.1 | 1,041 | 60 | 1,637 s |
| MAB | TinyJarvis−Ring | 8.52 GiB | 14.5 / 14.5 | 401 | 5 | 3,864 s |
| τ² | Baseline | 7.57 GiB | 26.9 / 18.7 | 370 | 358 | 8,504 s |
| τ² | +Ring | 3.76 GiB | 40.5 / 40.4 | 962 | 424 | 5,189 s |
| τ² | +Ring+Mem | 3.77 GiB | 40.5 / 40.4 | 1,000 | 408 | 4,052 s |
| τ² | TinyJarvis | 3.76 GiB | 40.5 / 40.5 | 979 | 427 | 5,500 s |
| τ² | TinyJarvis−Ring | 7.46 GiB | 27.5 / 19.4 | 376 | 302 | 8,425 s |

The MAB cost rows are from the original full-MAB runs (2026-12-02). DetectiveQA reruns are in the telemetry table.

### Machine telemetry over the campaign

![telemetry](../report/figures/fig33_ext_telemetry.png)

**How it was measured:**
- **Logger:** `sysmon.py`, one sample every 5 s from 2026-12-05 20:23 to 2026-12-06 15:10. That is 13,375 samples, in `paper2/sysmon/ext_v4.jsonl`.
- **Power:** whole-machine, from AppleSMC `PSTR`, including the display. Energy is ∫ power dt.
- **GPU:** activity is shown as residency (% active). GPU watts are not available on macOS 27.2.1 (see [pressure-axes.md](pressure-axes.md)).

| Cell | Wall | Die °C mean / max | Fan % max | System W mean | GPU active % | Energy | Energy / unit | Mem used max | Footprint max | Swap Δ | On battery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DetQA TJ−Ring | 29 min | 84 / 96 | 100 | 36.6 | 99 | 17.6 Wh | 0.88 Wh/q | 23.4 GiB | 9.8 GiB | 0 | no |
| DetQA +Ring+Mem | 10 min | 87 / 99 | 100 | 36.3 | 99 | 5.9 Wh | 0.30 Wh/q | 16.8 GiB | 3.7 GiB | 0 | no |
| DetQA TinyJarvis | 10 min | 87 / 99 | 100 | 36.2 | 99 | 6.0 Wh | 0.30 Wh/q | 16.6 GiB | 4.3 GiB | 0 | no |
| τ² Baseline | 142 min | 78 / 89 | 44 | 25.1 | 98 | 59.2 Wh | 1.18 Wh/task | 22.5 GiB | 9.6 GiB | 0 | 70 min |
| τ² +Ring | 86 min | 80 / 92 | 40 | 27.4 | 100 | 39.4 Wh | 0.79 Wh/task | 18.5 GiB | 4.2 GiB | 0 | 4 min |
| τ² +Ring+Mem | 67 min | 80 / 91 | 36 | 27.3 | 99 | 30.7 Wh | 0.61 Wh/task | 18.5 GiB | 4.2 GiB | 0 | no |
| τ² TinyJarvis | 92 min | 80 / 92 | 33 | 27.0 | 100 | 41.2 Wh | 0.82 Wh/task | 18.2 GiB | 4.3 GiB | 0 | no |
| τ² TJ−Ring | 140 min | 75 / 91 | 40 | 23.7 | 90 | 55.5 Wh | 1.11 Wh/task | 22.7 GiB | 9.0 GiB | 0 | no |
| OOLONG Baseline | 83 min | 81 / 95 | 94 | 30.1 | 99 | 41.5 Wh | 0.49 Wh/q | 21.9 GiB | 8.2 GiB | 0 | no |
| OOLONG +Ring | 30 min | 87 / 99 | 100 | 36.4 | 100 | 18.5 Wh | 0.22 Wh/q | 17.7 GiB | 4.1 GiB | 0 | no |
| OOLONG +Ring+Mem | 42 min | 86 / 100 | 100 | 34.6 | 100 | 24.4 Wh | 0.29 Wh/q | 17.1 GiB | 3.8 GiB | 0 | no |
| OOLONG TinyJarvis | 121 min | 79 / 96 | 100 | 28.0 | 100 | 56.4 Wh | 0.67 Wh/q | 17.4 GiB | 3.8 GiB | 0 | no |
| OOLONG TJ−Ring | 220 min | 78 / 94 | 100 | 26.2 | 100 | 96.0 Wh | 1.14 Wh/q | 22.1 GiB | 10.0 GiB | 0 | 31 min |

Not in the table:
- The aborted first τ² baseline attempt (48 min, 20.2 Wh) and the two 4-task smoke cells are listed in `tables.md`.
- The τ² baseline and TJ−Ring OOLONG ran partly on battery, because the charger was unplugged for those periods. Whole-machine power and speed may differ slightly in those cells.

### What the numbers say

**Bounded context (Ring-KV):**
- **Ring-KV is the cost win, as before.** Peak footprint stays flat at 3.6–3.9 GiB on every benchmark. Full context reaches 7.5–8.5 GiB at 120–150K tokens.
- **Speed and energy:** decode holds at 40–41 tok/s, against 14.5–27 tok/s for full context. Energy per unit is 1.4–2.2× lower: τ² 0.61–0.82 Wh/task against 1.11–1.18; OOLONG 0.22–0.67 against 0.49–1.14 Wh/q.
- **No swap and no guard stop** in any cell. The whole machine peaked at 23.4 GiB of 32.
- **Ring-KV is also the main quality cost on three of four benchmarks.** MT-Eval −0.08, MAB −0.18 and τ² −0.18 when the policy or earlier facts leave the 16K window. On τ², customers 1–3 score 0.53 for the baseline against 0.27 for +Ring.
- **OOLONG is the exception:** +Ring scores +0.07 (n.s.). On aggregation over 32–64K items, a shorter context seems to help this 4B model about as much as it hurts.

**The memory tools (search/read/write):**
- **On τ² they recover all of Ring-KV's loss.** +0.18 over +Ring (p=0.006), back to the baseline's 0.44, and the best non-trivial score of any condition (8/27 against the baseline's 5/27).
- **This is the one benchmark where the agent clearly used memory:** it searched in 13 of 50 conversations. It also ended the most conversations cleanly: 43 by the customer, only 4 at the step cap.
- **On MT-Eval, memory hurts** (−0.08, p=0.002), and it gives nothing on MAB or OOLONG. There the agent rarely searches (8 calls in 380 MT-Eval turns).

**The Python REPL:**
- **On τ² the REPL is harmful** (−0.16, p<0.001; 2/27 non-trivial). Paired, it loses 8 tasks and wins 0.
- **It is neutral elsewhere** (|Δ| ≤ 0.05, n.s.).
- **On OOLONG it makes the tool cells 2.8× slower** (7,240 s against 2,544 s) with no gain.

**The full TinyJarvis stack against the baseline:**
- **Lower on three benchmarks:** MT-Eval −0.17, MAB −0.17, τ² −0.16. It ties on OOLONG.
- **Without Ring-KV, TinyJarvis ties the baseline everywhere** (all p ≥ 0.2), so the tools do not cost quality at full context. The quality cost of the shipped configuration comes from the bounded window. The memory tools offset it only where the agent actually searches (τ²).

**Machine behavior:**
- **Thermals:** Ring-KV cells run hotter (die mean 86–87 °C, peaks 99–100 °C, fans at 100%). They keep the GPU saturated at higher throughput.
- **Full-context cells** run longer at lower power (23–30 W against 34–36 W). Their memory saw-tooths up to 10 GiB per process, resetting each session.
- **The τ² cells** draw less power (24–27 W) because the user simulator and tool calls break up decoding.

## Why the memory and REPL conditions underperform (analysis)

**Measured:**
- **Low tool use where retrieval is needed:**
  - MT-Eval: 8–9 calls in 380 turns.
  - MAB: 25–60 calls in 155 questions.
  - τ²: memory used in 13 (no_repl) and 18 (full) of 50 tasks.
- **OOLONG truncation:** the final-answer fallback fired on 37–67 of 84 questions in every condition (`forced_final`). Answers still parse (≤3 empty), so the reasoning budget, not the format, limits OOLONG.
- **τ² failure modes of TinyJarvis:**
  - Unfinished or wrong bookings (DB mismatch with COMMUNICATE met).
  - Step-cap exhaustion: 12 of 50 tasks against 4 for +Ring+Mem.

**Not tested (hypotheses):**
- **Prompt and schema length.** The `python` tool's schema and guide sentence add sink tokens and invite long tool chains, which burn the 100-step budget and the window. This was not isolated. A no_repl run with a dummy schema of equal length would test it.
- **User-simulator weakness.** The 4B user simulator sometimes leaves its role, for example offering flight options to the agent (task 15). That affects every condition equally, but it adds noise to τ², so the scores are not comparable with the public leaderboard.

## Observations from the pilot (not results)

- **OOLONG, TinyJarvis:** spent its 6 tool steps writing regex and `python` over the logs, often unsuccessfully. A forced final answer then often missed the requested `Label:` / `Answer:` format.
- **MT-Eval `cls`, TinyJarvis:** after the label list fell out of the 16K window (turns 6–10), it answered with labels that are not on the list ("law", "fiction"). It did not search `sent/`, even though it was told it could.
- **Observation overhead:** 32K of OOLONG text becomes about 45K fed tokens for TinyJarvis, from observation headers plus its longer agent prompt; the baseline was fed 36K. MAB's 64K facts become about 95K.

## Unverified

- The claim that a cloud judge would change the ranking on the judged MT-Eval tasks was not tested.
