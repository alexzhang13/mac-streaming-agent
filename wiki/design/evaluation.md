---
title: Evaluation
type: design
status: draft
updated: 2026-11-29
---

# Evaluation

This area is responsible for how we measure the system: the benchmarks that feed the cost model, the definition of interference, and the baselines the adaptive agent is compared against.

## What we know

From the [proposal](../sources/tinyml-project-proposal.md): benchmark several quantized models, study size, precision, context, and concurrent apps, and turn those runs into the cost model the [adaptive compute](adaptive-compute.md) controller uses.

A first interference probe, without the model, is written up in [Bottleneck probes](../experiments/bottleneck-probes.md). The stand-in for a foreground app is our own hash and our own 8 MB copy. At rest that copy already varies by 3×, so it did not separate the loads. Host CPU, thermal state, and the pressure level also stayed ordinary during the sample that stopped the run. The compression rate did not.

A full real-model interference and closed-loop benchmark suite is now built in `experiments/study/` and written up in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md). It replaces synthetic no-model probes with:
- **Independent foreground app proxies (`workloads.py`):** `fg_gpu` (4× 2048² FP16 Metal GEMMs, `10.11 ms` solo), `fg_membw` (144 MB NumPy triad + zlib, `40.05 ms` solo), `fg_cpu_ui` (6-core CPU + interactive UI frame probe, `1.58 ms` solo), and guarded `fg_mem_burst` (1 GB anonymous dirty mmap).
- **Agent-side metrics:** real-time `tok/s`, per-token execution latency, OS `ri_phys_footprint`, MLX active/cache MB, KV bytes, load/reload/mitigation latencies, and total system energy (Joules via `AppleSMC PSTR`).
- **Static vs. Adaptive head-to-head (Exp 6):** Over a 52 s mixed workload, our DVFS-aware adaptive controller beat the static unthrottled baseline on every user and thermal metric: `fg_gpu` mean `10.76 -> 10.09 ms` (full solo speed), `fg_ui` p99 `2.31 -> 1.91 ms` (`−17.3%`), peak SoC die temp `69.5 -> 62.8 °C` (`−6.6 °C`), total energy `3,407 -> 2,236 J` (`−34.4%`), peak compression `1,395 -> 1,034 MB/s` (`−25.9%`), while still generating `1,267` background tokens during idle windows.

## Long-horizon streaming quality suite (`experiments/benchmarks/streaming_suite/`)

To evaluate agent quality on tasks where information genuinely arrives **iteratively over time** (defeating static-context map-reduce offloading like OOLONG 256K), we built a unified 3-benchmark causal streaming suite (`experiments/benchmarks/streaming_suite/`), tested with `tests/test_streaming_benchmarks.py` (5/5 passing; 78/78 repo tests passing):

1. **Desktop Proactive Monitoring — `ProAgentBench`** (`proagent_adapter.py`)
   - *Data provenance:* Live on Hugging Face (`qv9n2xk7m1z8pt4/ProAgentBench`, real macOS/Windows bilingual ZH/EN user event streams + screenshots). Checked `collaborative-agents/OSWorld-Persona` on Hugging Face (2026-11-29): repo currently has 0 files uploaded, so `ProAgentBench` is used as the primary live desktop-monitoring dataset while our binary metrics (`compute_binary_metrics`) remain 100% schema-compatible with `NVlabs/deep-personalization` (`OSWorld-Persona`).
   - *Compact 200-task stream:* 5 compact participant JSONs (`志愿者4/8/10/11/13.json`, `16 MB` total on disk in `experiments/benchmarks/data/proagentbench/`) yielding **200 strictly causal checkpoints** (`100` pre-`is_llm_event` positives + `100` active non-LLM hard negatives) across **3,087 chronological desktop events**. Future events `> t` are never exposed.
   - *Metrics:* **When to Assist** (TP/FP/FN/TN, Precision, Recall, F1, Accuracy, False-Alarm rate, Specificity), **How to Assist** (6-class intent accuracy + bilingual EN/ZH character-aware token cosine similarity on TPs), and **horizon drift** (`early`/`mid`/`late` session buckets).
   - *Mock heuristic check (2026-11-29, zero LLM):* `F1 = 0.1709`, `P = 0.5882`, `R = 0.1000`, `FA = 0.0700` in `2.72 s`.

2. **Video-Game Visual Monitoring & Episodic Memory — `EMemBench` (Crafter)** (`emem_crafter.py`)
   - *Data provenance:* Implements the exact `InternLM/EMemBench` Crafter 2D visual-survival stream format (`logs.jsonl`, `map_seed{S}.txt`, rendered 64×64 RGB PNG frames in `frames/*.png`) and ports `InternLM/EMemBench/visual_game/eval_score.py` verbatim (`emem_eval_score`, ANLS, `Int`/`Str`/`List`/`Not answerable` matching, and Query Horizon Control). Uses pure Python + NumPy + stdlib `zlib` so no extra dependencies (`PIL`/`crafter`/`gym`) are required.
   - *Compact 200-task dataset:* 4 deterministic seeds × 500 steps (`4.9 MB` on disk in `experiments/benchmarks/data/emembench_crafter/`) with **200 questions balanced across all 7 memory axes** (`Single-Hop: 29`, `Multi-Hop: 29`, `Induction: 29`, `Spatial: 29`, `Temporal: 28`, `Logical: 28`, `Adversarial: 28`).
   - *Mock deterministic log-parser check (2026-11-29, zero LLM):* `Acc = 0.8300`, `F1 = 0.8903` across all 200 Qs (`0.42 s`), verifying full grounding in streamed `MemoryFolder` logs.

3. **Super-Long-Horizon Interactive Coherence — Local Deterministic `Vending-Bench`** (`vending_bench.py`)
   - *Data provenance:* Faithful 100% offline implementation of Andon Labs' Vending-Bench §2.2–2.4 specification (original simulator was never open-sourced and relies on GPT-4o + Perplexity cloud APIs, violating our fully-private constraint).
   - *Spec & horizon:* `$500` starting cash, `$2/day` operating fee, 10 consecutive unpaid days = bankruptcy, 4×3 small/large slot machine, 3 suppliers with MOQs/lead times/afternoon deliveries, price-elasticity + weekday + seasonal weather + variety demand model, and main + physical sub-agent tools (`send_email`, `read_inbox`, `wait_for_next_day`, `sub_agent_stock`, `sub_agent_collect_cash`, `sub_agent_set_price`, `sub_agent_inspect`, `scratchpad_write/read`).
   - *Verified heuristic baseline (2026-11-29, 5 seeds × 200 days, `20 KB` manifest):* mean final net worth `$8,492.62` (min `$8,426.50`), `~6,038` units sold/episode, `0` bankruptcies, `0%` tool error rate (`0.06 s` for 3 mock episodes).

- **Commands (CLI in `experiments/benchmarks/streaming_suite/run_suite.py`):**
  - Fetch/generate datasets: `uv run python -m experiments.benchmarks.streaming_suite.run_suite fetch --bench all`
  - Zero-LLM smoke run: `uv run python -m experiments.benchmarks.streaming_suite.run_suite eval --bench all --mode mock`
  - Real local 4B LLM run (requires user approval per `AGENTS.md`; enforces `check_memory_preflight(max_used_gib=19.5)`): `uv run python -m experiments.benchmarks.streaming_suite.run_suite eval --bench proagent --mode llm --budget 16384 --kv-mode q8` (or `--bench emem` / `--bench vending --vending-episodes 1 --vending-days 200`)

## Unverified

- **Real-LLM quality scores on the streaming suite:** Real `Qwen3.5-4B-MLX-4bit` (`Ring KV Q8`, `MemoryFolder`, `SandboxedRepl`, optional vision) runs on `ProAgentBench`, `EMemBench-Crafter`, and `Vending-Bench` have not yet been executed (pending user approval before loading a 4B model).
- **Multi-model comparison:** comparing 4B, 9B, and 14B (and multiple quantizations) on the same benchmark suite.

## Open questions

- What is the measurable definition of "not interfering"? See [Open questions](../project/open-questions.md).
- Which foreground workloads represent real use? Candidates are a compile, a video call, heavy browsing, and video export.
- How do we make runs repeatable on a machine that is also in daily use?
- How do we measure agent quality as compute goes down? The trade is only interesting if we can see both sides.
- What does "links" refer to in the profiling list? It appears in the single-device week, and may mean communication links for the distributed stretch goal.

## Related

- [Adaptive compute](adaptive-compute.md)
- [Resource monitoring](resource-monitoring.md)
- [Inference runtime](inference-runtime.md)
