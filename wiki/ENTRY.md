This is an agent-generated wiki organized and containing relevant information that we are studying for this overall project design.

## Structure

```
wiki/
  ENTRY.md      this page: index and conventions
  LOG.md        append-only record of wiki changes
  project/      what we are building, in what order, and what is undecided
  design/       one page per design area of the system
  concepts/     background on techniques and tools we depend on
  sources/      one page per external source we have ingested
  experiments/  one page per benchmark or profiling run (created with the first run)
  report/       Overleaf-style LaTeX research report (`main.tex`, `sections/`, `figures/`, `references.bib`)
```

The wiki is organized around the design areas of the system, because that is how the exploration proceeds. Each design page collects what we know, the candidate approaches, and the open questions for one area.

## Index

### Project

- [Vision](project/vision.md): what the agent does, the hard constraints, and what is out of scope.
- [Roadmap](project/roadmap.md): the exploration steps and their status, plus the proposal's three-week plan.
- [Decisions](project/decisions.md): choices that are settled, with the reason for each.
- [Open questions](project/open-questions.md): cross-cutting unknowns and places where the proposal and the current vision differ.
- [TinyML final report](project/final-report.md): the canonical submitted paper in the separate repo `~/Projects/TinyML-Project-Final-Report`. Covers its structure, the condition-name mapping (the paper uses "TinyJarvis" only for the systems layer), the REPORT_TODO summary, and the plan to port the τ²/OOLONG/MAB/MT-Eval results.

### Design

- [Architecture](design/architecture.md): how the design areas fit together.
- [Adaptive compute](design/adaptive-compute.md): the controller that decides how much compute and memory the agent may use.
- [Pressure response](design/pressure-response.md): what a controller can still do after a 9B or 14B StreamingLLM is already loaded and other programs open.
- [Resource monitoring](design/resource-monitoring.md): reading the Mac's processes and load to find spare compute.
- [Inference runtime](design/inference-runtime.md): running quantized local models, and which models.
- [Agent harness](design/agent-harness.md): the always-on loop around the model, its tools, pacing, and the KV cache file.
- [Memory and retrieval](design/memory-and-retrieval.md): the memory folder and its layout and cap, search over it, and the sandbox.
- [Activity sensing](design/activity-sensing.md): background capture, bounded observation queues, privacy, and how the agent learns what the user is doing.
- [User interaction](design/user-interaction.md): notifications, questions, movable HUD panels, system/agent resource readouts with time-window history charts, and the user's controls.
- [Evaluation](design/evaluation.md): benchmarks, baselines, and how we measure interference.
- [Opening Night demo testbed](design/demo-testbed.md): local festival-production desktop for memory, writing, proactive help and synchronized usage tracking. Built and fast-paced 2026-12-03: 25 scenes at 3 s, four superseding storylines, two derivable conclusions, a resolved incident and distractors; reference scores 6/6.
- [Distributed inference](design/distributed-inference.md): the stretch goal of using several personal devices.

### Concepts

- [StreamingLLM](concepts/streaming-llm.md): attention sinks and the fixed-size KV cache that lets a model run indefinitely.
- [macOS telemetry and hardware sensor internals](concepts/macos-telemetry.md): where every hardware, VM, thermal, power, and desktop signal comes from in Apple Silicon / XNU / IOKit, how raw readings are decoded, and privilege/sandbox/TCC constraints.

### Sources

- [TinyML project proposal](sources/tinyml-project-proposal.md): the course proposal this project started from.
- [StreamingLLM reference implementation](sources/streaming-llm-repo.md): what the authors' code does for eviction and positions.
- [Context Language Models](sources/context-language-models.md): model-managed editable context and implications for eviction without automatic note reinjection.
- [Reading list](sources/reading-list.md): works the proposal cites that we have not read yet.

### Experiments

- [4B quantization and policy profiling pilot](experiments/model-policy-precision.md): original4-bit model retained by user;9B deleted and8-bit trial canceled; blind4-bit baseline4/11 useful and stopped memory-guard profiling. Five-minute demo policy comparison protocol prepared, not run.

- [Live notification usefulness audit](experiments/notification-quality.md): verbatim notifications and independent quality review; 0/14 and 0/11 useful in live samples, 1/9 on targeted replay, and an incomplete grounding trial stopped by the swap guard. Also records the measurement that 21 of 45 evidence refusals were a source-lookup bug rather than poor model quoting.

- [Mac profiler sample](experiments/mac-profiler-sample.md): one quiet reading of the signals in `profiling/`, on this M4 Pro.
- [StreamingLLM harness on Qwen3.5-4B](experiments/streaming-harness-qwen35-4b.md): first runs of the harness, the two loaders, and the chat TUI, with memory, speed, and position checks.
- [Memory headroom sample](experiments/memory-headroom-sample.md): how much of the 24 GB was spoken for with Safari, Cursor, and other apps open and no model loaded.
- [Swap signals in the recorded runs](experiments/swap-signals-in-recorded-runs.md): what the study's samples and live readings say about swap fullness, swap-out, swap-in, and decompression as policy inputs.
- [Agent live runs with the 4B](experiments/agent-live-run.md): the first two runs of the agent loop with Qwen3.5-4B over the FakeNotion session: tool use, the memory folder, questions, restart from the KV file, and what the policy's trims and pauses did to it.
- [Agent long run over a simulated day](experiments/agent-long-run.md): a 60K pilot of a generated working day streamed through the 4B's 16K window (101K tokens with its own turns): the routine the model fell into, what it sent at the planted moments, its answers, and the KV file at a full window.
- [Cold-resume probe](experiments/cold-resume-probe.md): one run with the 4B loaded and an idle 512 MB helper: what came back from the compressor and how fast, what went to swap, and the policy replayed on the trace.
- [Bottleneck probes](experiments/bottleneck-probes.md): short CPU and memory-copy loads with a guard that stops them, and which signals moved.
- [Pressure axes](experiments/pressure-axes.md): sensors and immediate responses with no model loaded, against the case of a resident 9B or 14B.
- [Environment sensing benchmarks](experiments/env-sensing-benchmarks.md): latency, Apple Vision OCR speed-vs-recall Pareto curve, dHash/token savings, RSS reclaim, and FTS5 retrieval on this M4 Pro; plus why the streamed updates were slow (blocking 10-25 s captures on the loop thread) and the 44 ms tick / 1.01 s cadence measured after capture moved to its own thread (`experiments/env/latency_probe.py`); plus a model throughput profile showing prefill at 704 tok/s (~78% of the M4 Pro's ceiling), the ring cache costing 2%, no kernel-compile or tokenisation cost, and the 618 -> 156 token tick prompt that saved 1233 ms/turn; and two guarded 180 s `--full-blast` runs taking generations per notification from 2.4 to 1.26 by not regenerating a closing line that restates what was just sent. Section 7 pushes for a 6-10 s notification cadence on the real app: delivery is 1:1 to the HUD, a locked screen (no OCR, so no `evidence` can pass) explained the refusal storm, and cadence turns out to track screen novelty rather than model speed.
- [Comprehensive adaptive LLM study on M4 Pro](experiments/m4-pro-adaptive-llm-study.md): real loaded Qwen3.5-4B StreamingLLM study with zero-root hardware telemetry (die temp, fan RPM, Watts, GPU P-states), multi-axis foreground contention, live mitigations, thermal boundary, and closed-loop controller vs. static baseline (6 plots in `experiments/study/figures/`).
- [Custom Metal kernel profiling & prototyping (Phases 1 & 2)](experiments/metal-kernels-phase1-2.md): low-RAM single-layer hotspot profile plus three verified custom Metal kernels (`ring_sdpa` BF16/Q8/Q4, `fused_gdn` 1.71×, `fused_mlp` 1.19×) for Qwen3.5-4B-MLX-4bit on M4 Pro.
- [Standalone Zero-Allocation Native Swift+Metal Runner & 3-Way A/B (Phase 3)](experiments/metal-kernels-phase3.md): full 32-layer `MacMetalLLM` runner (`core/runtime/native_metal/`) achieving 32/32 exact token parity, `12.7×` lower dirty footprint (`251.7 MiB` via clean `mmap` + Q8 ring KV + FP16 GDN), `0.000 ms` eviction (vs `13.97 ms` MLX stall), `11.2×` faster cold load (`104.8 ms`), and `76.8` / `68.1 tok/s` decode (`<1.9 ms` yield-4 preemption).
- [M5 neural-accelerator kernels for ring-buffer chunk prefill](experiments/m5-nax-kernels.md): fused NAX ring prefill attention (`core/harness/ring_prefill.py`) on the Apple M5: up to 9.7x faster per FA layer and 5-8 MiB instead of 73-583 MiB transient; projected Qwen3.5-4B ingest 1.1-3.4x for chunks <= 256; NAX dtype peaks; rejected variants; correction to the GDN speedup claims; decode breakdown; lossless prompt-lookup speculative decoding verified by the ring kernels (up to 20.6x decode, 2.3x llama.cpp's best, on copy-heavy replies; on by default in `core/harness/speculative.py`, lossless for sampling; 0.8B draft model and int8 re-quantization measured and rejected); long-stream comparison with llama.cpp to 128K (2.7x decode, 5.3x ingest at 128K).
- [Autonomous simulated-person & feature-value benchmarks](experiments/feature-value-benchmarks.md): `FakeNotion` simulated user + ablations quantifying 2-stage dedup, FTS5 RAG, StreamingLLM + MLX cache cap, and `AdaptivePolicy` (`S0–S4`) vs. Solo and Static (2 plots in `experiments/benchmarks/figures/`).
- [Simulated computer-use demo](experiments/cu-demo.md): Jarvis research agent on a simulated Notion + offline browser + sandboxed terminal via Prime Inference; fact-check and reviewer guards, RAM/traffic per step, refinement history, video and notes.
- [Jarvis demo notes](experiments/cu-demo-notes.md): every note the agent wrote in the final 10-cycle demo run (verbatim), with the reviewer's verdicts and known weaknesses.
- [Long-horizon ablation vs full-context ReAct](experiments/longhorizon-ablation.md): paper analysis on the M5. 5 conditions (full-context ReAct baseline, +Ring-KV, +Memory, TinyJarvis, TinyJarvis without Ring-KV) on EMemBench, ProAgentBench and Vending-Bench, with paired-bootstrap statistics, plus a fair memory/decode profile (in-run and a controlled 6-config context sweep to 132K).
- [External multi-turn benchmarks](experiments/longhorizon-ext-benchmarks.md): OOLONG-synth, MT-Eval recollection, MemoryAgentBench and τ²-bench airline. They are streamed into TinyJarvis in increments under the same 5 conditions, with a component ablation and per-cell machine telemetry (thermals, fans, power, memory, swap). **Done 2026-12-06.**
- [TODO: external benchmarks](experiments/ext-benchmarks-TODO.md): closed 2026-12-06. It is kept as the record of the resume plan and the τ² adapter design.
- [Sharing the laptop: controlled systems campaign on the M5](experiments/paper-systems-m5.md): the paper §4 experiments (foreground harm × 10 agent modes × 5 reps, duty sweep, memory give-back), sensor validation (DCS BW and PSTR against ground truth), and the finding that the shipped policy could not see a GPU-heavy foreground, fixed with per-process GPU time from the IORegistry (no root).
- [Fan silence with the 4B loaded on an already-loaded Mac](experiments/fan-silence-under-load.md): a 5-minute `--with-llm` run on a memory-pressured M4 Pro on battery — fan stayed at 0 RPM, die peaked at 42.3 °C, no swap-out; and the S1<->S3 compressor oscillation that pinned the context at 3212 of 16384 tokens.

### Report

- [TinyJarvis LaTeX Report](report/README.md): self-contained Overleaf-compatible LaTeX draft (`report/main.tex`, `report/sections/`, `report/references.bib`, and synced `report/figures/`) with empty Introduction, Related Work, Designing TinyJarvis, Experiments, Discussion, Limitations/Future Work/Conclusion, and Appendices A–D (telemetry/early probes, environment architecture, local Vision OCR benchmarks, reproducibility guide).

## How to use this wiki

- **To answer a question**, find the page in the index, read it, and follow its "Related" links. Search `wiki/` for a term if the index does not point to it.
- **To ingest a source**, add a page under `sources/` that summarizes it, then update every design and concept page it bears on. Move its entry out of the reading list.
- **To record an exploration step**, update the design page for that area, add an `experiments/` page if something was measured, and update the step's status in the roadmap.
- **To record a decision**, add it to `project/decisions.md` and remove the matching open question.

## Conventions

**Front matter.** Every page except this one and the log starts with:

```yaml
---
title: Page title
type: project | design | concept | source | experiment
status: stub | draft | settled
updated: YYYY-MM-DD
---
```

`stub` means the page only frames the area. `draft` means it holds real findings that may still change. `settled` means the user has confirmed it.

**Provenance.** Each claim says where it comes from:

- A statement from the user is marked "(user, date)".
- A statement from a source links to its page under `sources/`.
- A measurement links to its page under `experiments/`.
- Anything from an agent's background knowledge that was not checked goes under a heading named "Unverified". Move an item out of that section once it has been checked, and say how.

**Design page layout.** Design pages use these sections, in order: a one-paragraph statement of what the area is responsible for, "What we know", "Unverified" (candidate approaches and background), "Open questions", and "Related". Leave out a section that would be empty.

**Links.** Use relative markdown links between pages. Every page is reachable from the index.

**Log.** Every wiki change gets an entry in [LOG.md](LOG.md), newest at the bottom, in the form `## [YYYY-MM-DD] kind | summary` where kind is `ingest`, `explore`, `decide`, or `restructure`.

**Experiments.** An experiment page records the machine, macOS version, model, quantization, exact command, and what else was running, alongside the results.
