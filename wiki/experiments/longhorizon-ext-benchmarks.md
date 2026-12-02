---
title: External multi-turn benchmarks (OOLONG, MT-Eval, MemoryAgentBench) vs full-context ReAct
updated: 2026-12-02
status: paused (TODO: finish reruns)
---

# External multi-turn benchmarks vs full-context ReAct

This extends the [long-horizon ablation](longhorizon-ablation.md) with three external benchmarks, as the user requested on 2026-12-02. Each benchmark is streamed into TinyJarvis in increments: screen observations, conversation turns, or document chunks. Each is run under the same five conditions:

1. Full-context ReAct baseline
2. +Ring-KV
3. +Memory
4. TinyJarvis
5. TinyJarvis without Ring-KV

## Setup

- **Machine:** Apple M5 (Mac17,2), 32 GiB, macOS 26.7.2, mlx 0.32.5, mlx-lm 0.32.2. This is the same machine as the first ablation.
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
- **Code:** `experiments/benchmarks/streaming_suite/multiturn_bench.py`, with the CLI in `run_suite.py` (`--bench oolong|mteval|mab`).
- **Results:** `experiments/benchmarks/results/streaming_suite/paper2/ext/<bench>/<condition>/`.
- **Report:** `paper_report --phase ext`, which writes `paper2/ext/report/{tables.md,stats.json}` and `wiki/report/figures/fig30–fig32`.

### How each benchmark is fed

All three use the same feeder (`Feeder`). It splits text into observations of at most 950 characters, because the agent puts at most 1,000 body characters of an observation into its stream. Observations are fed through the normal screen path: `ReplayScreen` → `tick` → inbox → stream. The memory folder therefore logs every observation verbatim, exactly as it would for real screen activity. Questions are asked with mark/rollback, so one question never sees another, except in MT-Eval, where replies are meant to stay in the stream.

| Benchmark | Source | What is streamed | What is asked | Scorer |
|---|---|---|---|---|
| OOLONG-synth | `oolongbench/oolong-synth` test split, windows of 32K and 64K tokens, 7 source datasets, 1 window each | one observation per data item (`Date ‖ User ‖ Instance`, labels hidden) | 6 questions per window, round-robin over the counting, user and timeline families; 84 questions | official `synth_process_response` logic: exact match, comparison wording, 0.75^\|error\| partial credit on counts |
| MT-Eval | `wckwan/MT-Eval` `recollection_multi_cls` (10 dialogues) and `recollection_multi_global-inst` (28 dialogues) | user turns as chat; the agent's own replies stay in context. Between turns, 3,000 tokens of real desktop activity (ProAgentBench event text), so the turn-1 instruction leaves a 16K window after about turn 5 | every inference turn; 370 turns | `cls`: gold label as a substring of the reply after removing punctuation. `global-inst`: MT-Eval's IFEval-derived `check_following` |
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

> **TODO (paused 2026-12-02 at the user's request):** finish the reruns, then write up the results. Remaining:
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
| ext: MAB DetectiveQA × 5 (`mab_lru`) | partial: baseline 0.80 (9/20 forced final), +Ring 0.80 (8/20 forced); +Ring+Mem, TinyJarvis, TinyJarvis−Ring **TODO** |
| ext: OOLONG × 5 | **TODO**, not started; the v1 runs were invalid (fix 2) |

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

**Interim (2026-12-02, runs paused).** These are measured on this machine with the setup above. Generated with `paper_report --phase ext --no-figs` → `paper2/ext/report/{tables.md,stats.json}`, plus a one-off paired bootstrap for the MAB 3-competency macro. CIs are 95% bootstrap; differences are paired over the same questions, 2,000 resamples. OOLONG: no valid numbers yet (TODO).

### Quality

| Condition | MT-Eval (n=380 turns) | MAB AR/CR/TTL macro (n=135) | MAB DetectiveQA, v2 (n=20) |
|---|---:|---:|---:|
| Full-context ReAct (baseline) | **0.842** [0.805, 0.876] | **0.684** | 0.80 |
| +Ring-KV 16K | 0.766 [0.724, 0.803] | 0.451 | 0.80 |
| +Ring-KV +Memory | 0.687 [0.639, 0.732] | 0.438 | TODO |
| TinyJarvis | 0.671 [0.624, 0.718] | 0.476 | TODO |
| TinyJarvis − Ring-KV | 0.811 [0.771, 0.850] | 0.678 | TODO |

MAB's headline metric is the macro over all 4 competencies. It can't be compared across conditions until DetectiveQA (LRU) is rerun for the last three, so the table shows the macro over the 3 unaffected competencies instead.

### Paired differences vs the baseline

| Comparison | MT-Eval | MAB AR/CR/TTL |
|---|---:|---:|
| +Ring − baseline | −0.076 [−0.118, −0.037], p<0.001 | −0.233 [−0.326, −0.142], p<0.001 |
| +Ring+Mem − baseline | −0.155 [−0.208, −0.103], p<0.001 | −0.247 [−0.340, −0.154], p<0.001 |
| TinyJarvis − baseline | −0.171 [−0.226, −0.116], p<0.001 | −0.209 [−0.302, −0.117], p<0.001 |
| TinyJarvis−Ring − baseline | −0.032 [−0.076, +0.013], p=0.20 | −0.007 [−0.057, +0.044], p=0.83 |

### Breakdowns

MT-Eval:

| Condition | cls | global-inst | turns 1–4 | turns 5–9 |
|---|---:|---:|---:|---:|
| Baseline | 0.770 | 0.868 | 0.868 | 0.825 |
| +Ring | 0.520 | 0.854 | 0.888 | 0.684 |
| +Ring+Mem | 0.580 | 0.725 | 0.862 | 0.570 |
| TinyJarvis | 0.580 | 0.704 | 0.829 | 0.566 |
| TinyJarvis−Ring | 0.830 | 0.804 | 0.875 | 0.768 |

MAB, by competency:

| Condition | AR (EventQA) | CR (FactConsolidation) | TTL (ICL) |
|---|---:|---:|---:|
| Baseline | 0.920 | 0.300 | 0.833 |
| +Ring | 0.587 | 0.133 | 0.633 |
| +Ring+Mem | 0.547 | 0.100 | 0.667 |
| TinyJarvis | 0.560 | 0.133 | 0.733 |
| TinyJarvis−Ring | 0.933 | 0.300 | 0.800 |

### Cost

All units of each benchmark. Footprint is phys_footprint; decode is the median per-token time.

| Bench | Condition | Peak footprint | Decode tok/s (all / late 25%) | Prefill tok/s | Tool calls | Wall |
|---|---|---:|---:|---:|---:|---:|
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

### What the numbers say so far

- **The 16K window accounts for almost all of the quality loss.** TinyJarvis−Ring is statistically tied with the baseline on both benchmarks (p=0.20, p=0.83). Every Ring-KV condition is 0.08–0.25 below it.
- **On MT-Eval the loss starts when the instruction is evicted.** It appears from about turn 5, once the turn-1 instruction leaves the window: turns 5–9 score 0.57–0.68 under Ring-KV, against 0.83 for the baseline. Turns 1–4 are on par.
- **On MAB the loss is in retrieval.** It is concentrated in AR (EventQA, 0.92 → 0.56–0.59) and CR.
- **Memory and the REPL don't recover it, because the agent rarely uses them.** On MT-Eval it made 8–9 tool calls over 380 turns, although every turn says earlier turns are in `sent/`. On MAB, TinyJarvis made 60 calls over 155 questions, and its AR stayed at Ring level (0.56). Adding memory without the REPL scores slightly *below* Ring-only on MT-Eval (−0.08) and on MAB AR/CR. One possible confound is the longer agent prompt and observation headers, which leave less room in the window; this was not tested.
- **The cost side is where Ring-KV pays off.** Peak footprint is flat at about 3.6–3.9 GiB, against 4.9 GiB (35K-token MT-Eval) and 8.5 GiB (140K-token MAB) for full context. Decode stays at 41 tok/s, against 14.5 tok/s for full context at 140K tokens. Wall time is 2.2–2.4× shorter on MAB.
- **DetectiveQA: the Ring-only result is suspicious.** With the fixed scorer, +Ring ties the baseline at 0.80 with n=20. It is plausible for multiple choice whose solution comes near the end of a book, but the CI is wide and the other three conditions are TODO.


## Observations from the pilot (not results)

- **OOLONG, TinyJarvis:** spent its 6 tool steps writing regex and `python` over the logs, often unsuccessfully. A forced final answer then often missed the requested `Label:` / `Answer:` format.
- **MT-Eval `cls`, TinyJarvis:** after the label list fell out of the 16K window (turns 6–10), it answered with labels that are not on the list ("law", "fiction"). It did not search `sent/`, even though it was told it could.
- **Observation overhead:** 32K of OOLONG text becomes about 45K fed tokens for TinyJarvis, from observation headers plus its longer agent prompt; the baseline was fed 36K. MAB's 64K facts become about 95K.

## Unverified

- The claim that a cloud judge would change the ranking on the judged MT-Eval tasks was not tested.
