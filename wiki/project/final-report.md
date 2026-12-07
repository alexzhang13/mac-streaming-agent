# TinyML final report (the submitted paper)

Status as of 2026-12-06. Source: reading the repo on that date (this session), plus the user's instructions.

## Where it lives

- **Repo:** `/Users/az/Projects/TinyML-Project-Final-Report`, a separate git repo. Its remote is `alexzhang13/TinyML-Project-Final-Report`, and it started as an Overleaf import. The commits are `8351dd2` (Initial Overleaf Import) and `79de1cb` (updated drafts).
- **Paper:** `main_report/`, built with `neurips_2026.sty` (`[final,main]`). It contains `main.tex`, `sections/*.tex`, `references.bib`, `figures/` (38 PNGs) and a committed `main.pdf`.
- **Other content:** `proposal/` (the course proposal) and `REPORT_TODO.md` (a P0–P3 checklist, summarized below).
- **Build:** it is compiled from the repo root, since `\input{main_report/sections/...}` and `\graphicspath{{main_report/figures/}{figures/}}`. Figures must be referenced by bare filename. No LaTeX toolchain is installed on this Mac, so it is compiled on Overleaf.
- **Relationship to `wiki/report/`:** this is the **canonical** paper that gets submitted. `wiki/report/` is the in-repo working draft that the agents wrote. On 2026-12-06 both had the same high-level structure: a main body (Intro, Related, §3 streaming+RAG, §4 laptop harness, Conclusion) and Appendices A–F. The final report has since been hand-edited. It uses different section filenames, and most AI-drafted prose is wrapped in `\red{}` for the authors to review.

## Authors and title

The title is "TinyJarvis: Continuously running, Private Assistants on the M-Series MacBook Pro". The authors are Alex Zhang, Nuri Hong, Kendall Nakai, Zhening Li and Kevin Zhang (MIT).

## Framing and terminology (must be preserved)

From `REPORT_TODO.md` "Core Architectural Framing" and the current text:

- **§3 is the agent harness layer.** It compares **ReAct (Full context)** with a recency-bounded **StreamingLLM** harness, adding components one at a time. The research question is whether a recency-bounded harness with external memory can match or beat unbounded full-context ReAct.
- **§4 is the systems layer.** `TinyJarvis` is the name of the *adaptive policy and fixed-KV runtime over* the harness: sensing, S0–S4 backoff, and the Metal/NAX kernels. In this paper "TinyJarvis" does **not** name a harness configuration.
- **Condition names in the paper vs. the wiki and benchmark code:**

| Paper (final report) | Wiki / `paper_report.py` / `04c` |
|---|---|
| ReAct (Full context) | ReAct-FC / baseline |
| StreamingLLM (16K Ring-KV only) | +Ring |
| StreamingLLM + RAG | +Ring+Mem |
| StreamingLLM + RAG + RLM | TinyJarvis (full) |
| Full Context + RAG + RLM (w/o Streaming) | TJ−Ring / full_unbounded |

Anything ported from `wiki/report/sections/04c_ext_benchmarks.tex` or figures fig30–33 has to be renamed to the paper's names. That includes figure legends, which are drawn by `experiments/benchmarks/streaming_suite/paper_report.py`.

## What the paper currently claims

- **Abstract and §3:** a 16K Ring-KV with RAG and an RLM REPL holds 3.6–3.9 GB and about 41 tok/s. ReAct grows past 12 GB and is stopped by the memory guard. On EMemBench the harness scores 76.8% against ReAct's 67.0% (p=0.016). On ProAgentBench the F1 is 0.678 against 0.564 (all 200 checkpoints, p=0.009). Vending-Bench is better on at least 2 of 3 seeds. Table `tab:lh-main` and Fig. `fig23_longhorizon_quality_paper.png` back these numbers. The paper's overall message is that the bounded harness **"matches or surpasses"** full-context ReAct.
- **§4:** IOKit/SMC/IOReport telemetry without root; an environment layer that makes 89.3% fewer OCR calls and ingests 90.3% fewer tokens; the S0–S4 policy (Table `tab:policy-eval`: −34.4% energy, UI p99 −17.3%, fans at 0 RPM on battery); and the Metal kernels (Table `tab:metal-summary`: Ring-KV Q8, NAX prefill up to 9.7×, MacMetalLLM at 251.7 MiB).
- **Appendix A (`app:longhorizon`)** has the subsection "Interim External Multi-Turn Benchmarks…". It gives the **interim** MT-Eval and MAB numbers and still says the DetectiveQA and OOLONG reruns are "paused". It is now superseded.

## Planned: add the external benchmarks (user, 2026-12-06)

The user plans to add the τ²-bench airline, OOLONG and other external-benchmark results to this report. The source material is [External multi-turn benchmarks](../experiments/longhorizon-ext-benchmarks.md) and `wiki/report/sections/04c_ext_benchmarks.tex`, with figures `wiki/report/figures/fig30_ext_quality.png`, `fig31_ext_groups.png`, `fig32_ext_inrun_memory_decode.png` and `fig33_ext_telemetry.png`.

Final results, in the order ReAct-FC / StreamingLLM / +RAG / +RAG+RLM / FullCtx+RAG+RLM (from `LOG.md`, 2026-12-06):
- τ²-airline pass^1: 0.44 / 0.26 / 0.44 / 0.28 / 0.40
- OOLONG: 0.276 / 0.343 / 0.279 / 0.231 / 0.336
- MAB 4-competency macro: 0.713 / 0.538 / 0.516 / 0.544 / 0.683
- MT-Eval (n=380 turns): 0.842 / 0.766 / 0.687 / 0.671 / 0.811. These are the same as the paper's interim numbers.
- 95% CIs are in the Results table of the ext-benchmarks page.

Things to settle when porting:
1. **The results conflict with the headline.** On MT-Eval, MAB and τ² the bounded window costs 0.08–0.18, and the full RAG+RLM stack scores below ReAct (significant on 3 of 4). RAG recovers the loss only on τ², where the agent actually searches. The REPL costs 0.16 on τ². Without Ring-KV the tools cost nothing. The "matches or surpasses" wording in the abstract, intro and conclusion needs to be qualified honestly, for example: recency suffices for proactive and episodic tasks where the agent knows to search, but not for passive instruction or fact retention.
2. **Naming.** Rename the conditions per the table above. "TinyJarvis" in 04c and in the fig30–33 legends means the harness, not the systems layer.
3. **Placement.** The main body is near the page limit; REPORT_TODO P2 mentions both a 9-page NeurIPS layout and a 6-page course limit. The likely layout is a short paragraph or table row in §3, with the full section 04c going into Appendix A to replace the "Interim" subsection. That is for the user to decide.
4. **Figure names.** The report already has `fig30_m5_draft_model.png` and `fig31_m5_limits.png`. The filenames differ, so nothing would be overwritten, but the numbering clashes. Use bare filenames, without the `figures/` prefix that 04c has.
5. **Telemetry caveats.** The machine moved to macOS 27.2.1 partway through the campaign, which froze the IOReport energy counters, so no GPU watts are available. Ring-KV cells ran hot (die mean 86–87 °C, fans at 100%) because they were saturating the GPU continuously during the benchmark. A reviewer could read this as conflicting with §4's "fans at 0 RPM" claim. The difference is that §4's adaptive policy was not active in the benchmark runs, and the paper should say so.

## Open items in REPORT_TODO.md (summary)

- **P0:**
  - Make fig23's ProAgentBench bar heights match the all-200 F1 used for its CIs (0.564 and 0.488), and update its legend names.
  - Keep the "standalone prototype" qualifier on MacMetalLLM.
  - Add an evaluation-matrix or hardware-scope table (M4 Pro vs. M5, context, engine).
  - Make §4.3 say explicitly which policy ablations come from controlled sweeps, which from live A/B runs, and which from replay.
- **P1:** argue the S1↔S3 flapping and context-pinning trade-off (split S3a lossless relief from S3b trim), state the sensing overhead, explain why S4 never fired, make the energy accounting clear, and introduce DeltaNet non-eviction earlier.
- **P2:**
  - Review all `\red{}` text, then make it black.
  - Fix bib capitalization.
  - Decide between 9 and 6 pages.
  - Decide whether to gitignore `main.pdf`.
- **P3 (optional runs):**
  - Paired adaptive on/off fan-silence run.
  - AC acoustics run.
  - Same-trace Exp 6 ablation.
  - Two-speed trigger evaluation.
  - A second model.
  - Under AGENTS.md, each of these needs the user's go-ahead.
