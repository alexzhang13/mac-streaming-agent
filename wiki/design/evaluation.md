---
title: Evaluation
type: design
status: draft
updated: 2026-12-03
---

# Evaluation

This area is responsible for how we measure the system: the benchmarks that feed the cost model, the definition of interference, and the baselines the adaptive agent is compared against.

## What we know

### Notification audit and refinements (2026-12-03)

Notification evaluation now preserves full emitted text and evidence and scores groundedness, usefulness, specificity, novelty and timing independently of emission rate. A reusable local dossier generator and evaluator instructions live in experiments/env/review_notifications.py and notification-review-agent.md. The [live audit](../experiments/notification-quality.md) rated 0/3 baseline and 0/14 after initial sensing/static-screen changes useful. A later six-scenario/ten-turn targeted replay rated only 1/9 useful; an opt-in grounding trial stopped at 3 MB free swap with only two scenarios complete and 1/2 useful. Expected fixture judgments are withheld from model inputs. These development fixtures are not held-out live evidence. The scenes were not controlled A/B inputs. Every delivered ID was sampled in the second run’s HUD JSON, which does not establish rendering or usefulness.

From the [proposal](../sources/tinyml-project-proposal.md): benchmark several quantized models, study size, precision, context, and concurrent apps, and turn those runs into the cost model the [adaptive compute](adaptive-compute.md) controller uses.

A first interference probe, without the model, is written up in [Bottleneck probes](../experiments/bottleneck-probes.md). The stand-in for a foreground app is our own hash and our own 8 MB copy. At rest that copy already varies by 3×, so it did not separate the loads. Host CPU, thermal state, and the pressure level also stayed ordinary during the sample that stopped the run. The compression rate did not.

A full real-model interference and closed-loop benchmark suite is now built in `experiments/study/` and written up in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md). It replaces synthetic no-model probes with:
- **Independent foreground app proxies (`workloads.py`):** `fg_gpu` (4× 2048² FP16 Metal GEMMs, `10.11 ms` solo), `fg_membw` (144 MB NumPy triad + zlib, `40.05 ms` solo), `fg_cpu_ui` (6-core CPU + interactive UI frame probe, `1.58 ms` solo), and guarded `fg_mem_burst` (1 GB anonymous dirty mmap).
- **Agent-side metrics:** real-time `tok/s`, per-token execution latency, OS `ri_phys_footprint`, MLX active/cache MB, KV bytes, load/reload/mitigation latencies, and total system energy (Joules via `AppleSMC PSTR`).
- **Static vs. Adaptive head-to-head (Exp 6):** Over a 52 s mixed workload, our DVFS-aware adaptive controller beat the static unthrottled baseline on every user and thermal metric: `fg_gpu` mean `10.76 -> 10.09 ms` (full solo speed), `fg_ui` p99 `2.31 -> 1.91 ms` (`−17.3%`), peak SoC die temp `69.5 -> 62.8 °C` (`−6.6 °C`), total energy `3,407 -> 2,236 J` (`−34.4%`), peak compression `1,395 -> 1,034 MB/s` (`−25.9%`), while still generating `1,267` background tokens during idle windows.

## Proposed interactive demo testbed (2026-12-02)

The user requested a creative, general-workflow environment that is easy to demonstrate and tracks overall model usage. [Opening Night](demo-testbed.md) proposes a fictional local festival-production desktop spanning mail, chat, budget and an editable handover document. It includes evolving facts, cross-source contradictions, persistent recall after an explicit context reset, and an endurance variant for natural eviction. Ground-truth availability must follow actual captures; model-only watts must not be inferred from device power. This is a design proposal only, with no implementation or model run yet.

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
  - Real local 4B LLM run (requires user approval per `AGENTS.md`; enforces `check_memory_preflight(max_used_gib=19.5)`): `HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false uv run python -m experiments.benchmarks.streaming_suite.run_suite eval --bench <emem|proagent|vending> --mode llm --ablation <kv_only|no_repl|full> --budget 16384 --kv-mode q8`

### Dataset regeneration on a fresh checkout (2026-11-30)

- `core/env/` (screen sensing: `CaptureBudget`, `MacEnvironment`, `Observation`, ...) is not in git. Line 158 of `.gitignore`, `ENV/`, matches `core/env/` on the case-insensitive macOS filesystem (`git check-ignore -v core/env/x.py`). It is also absent from `origin/main` and from this machine, so `run_suite` cannot import and **no eval (mock or llm) can run** until the package is restored.
- The three datasets were regenerated anyway, using a temporary `sys.modules` placeholder for `core.env` (generation does not use it): `fetch --bench all`, 4.0 s, 124 MB peak RSS, no model loaded. ProAgentBench 16 MB (5 participant JSONs from HF), EMemBench-Crafter 8.9 MB, Vending 20 KB.
- Differences from the counts recorded above: ProAgentBench gives **3,013** stream events, not 3,087 (still 200 checkpoints, 100/100). The EMemBench axis split is **Single-Hop 32, the other six 28 each**, not 29/29/29/29/28/28/28. Vending matches exactly (mean `$8,492.62`, min `$8,426.50`). It is not yet known whether the code or the HF data changed since the recorded runs.

### Real `Qwen3.5-4B-MLX-4bit` Streaming Quality & Architecture Ablations (Measured 2026-11-30)

- **Setup & provenance:** Apple M4 Pro (24 GB Unified Memory), `mlx-community/Qwen3.5-4B-MLX-4bit` (text-only `with_vision=False`, greedy `temp=0.0`), `Ring-KV Q8` (`budget=16384`, flat `313.12 MB` KV cache, `0.0 GB` eviction-copy overhead across every run), `HF_HUB_OFFLINE=1`, host RAM `16.8–18.0 / 24.0 GiB` with `0.0 MB/s` swapout throughout. Artifacts in `experiments/benchmarks/results/streaming_suite/final/{emem_56,proagent_100,vending_30d}/`, plotted in `wiki/report/figures/fig13_streaming_suite_ablation.png`.
- **Three architectural ablations tested:**
  1. `kv_only`: bounded `16K Ring-KV Q8` sliding window only (`tools=None`, no `MemoryFolder`, no `SandboxedRepl`).
  2. `no_repl`: `16K Ring-KV Q8` + `MemoryFolder` (`search`/`read` BM25 retrieval, no Python REPL).
  3. `full`: `16K Ring-KV Q8` + `MemoryFolder` + `SandboxedRepl` (complete Mac-Jarvis architecture).

#### 1. EMemBench-Crafter — 7-Axis Long-Horizon Episodic Memory (`N=56`, 8 Qs/axis × 7 axes across 4 seeds `[1, 7, 17, 23]`, `308K–433K` streamed tokens = `19–26×` 16K budget)

| Ablation | Overall Acc | Overall F1 | Single-Hop | Multi-Hop | Induction | Spatial | Temporal | Logical | Adversarial | Fed Tokens | Tool Calls | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kv_only` (`16K Ring-KV`) | `28.83%` | `0.2431` | `25.0%` | `0.0%` | `0.0%` | `32.5%` | `0.0%` | `44.3%` | `100.0%` | `308,200` | `0` | `788.2 s` |
| `no_repl` (`+MemoryFolder`) | `49.21%` | `0.4298` | `75.0%` | `12.5%` | `0.0%` | `75.0%` | `25.0%` | `56.9%` | `100.0%` | `433,237` | `118` | `1,078.3 s` |
| **`full` (`+Memory +REPL`)** | **`72.86%`** | **`0.7289`** | **`87.5%`** | **`37.5%`** | **`62.5%`** | **`85.0%`** | **`50.0%`** | **`87.5%`** | **`100.0%`** | `364,106` | `103` | `1,452.2 s` |

- **Mechanistic finding:** Once streamed observations roll past the `16K` Ring-KV window (`19–26×` evictions), `kv_only` retains only trailing-window facts (`28.8%` overall; `0%` on Multi-Hop/Induction/Temporal). Adding `MemoryFolder` BM25 search (`no_repl`) recovers point facts (`Single-Hop 25→75%`, `Spatial 32.5→75%`, overall `+20.4 pp`) but still scores **`0.0%` on Induction** because top-k snippets cannot count globally across 308–500 steps. Adding `SandboxedRepl` (`full`) unlocks programmatic scans over the persisted markdown logs, jumping `Induction` `0→62.5%`, `Multi-Hop` `12.5→37.5%`, `Temporal` `25→50%`, `Logical` `56.9→87.5%`, and overall accuracy to **`72.86%` (`+44.0 pp`, `3.0×` F1 over `kv_only`)** with zero hallucination on adversarial queries (`100%`) and `50.4 tok/s` sustained decode.

#### 2. ProAgentBench — Real Desktop Proactive Monitoring (`N=100` stratified 50 pos / 50 neg across all 5 real users `p004, p008, p010, p011, p013`, `355K–422K` streamed tokens, up to `9.2×` 16K eviction on `p004`)

| Ablation | Acc | Precision | Recall | F1 | False Alarm | Specificity | ROC-AUC | Intent Acc (TP) | Bilingual Sim (TP) | Parse Fails | Late-Session F1 | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kv_only` (`16K Ring-KV`)** | **`71.0%`** | **`76.9%`** | **`60.0%`** | **`0.6742`** | **`18.0%`** | **`82.0%`** | **`0.7386`** | **`36.7%`** | **`0.1497`** | **`0 / 100`** | **`0.7442`** (`P=94.1%`, `FA=9.1%`) | **`986.2 s`** |
| `full` (`+Memory +REPL`) | `55.1%` (`49.0%` strict) | `62.1%` | `38.3%` | `0.4737` | `26.2%` | `73.8%` | `0.5586` | `22.2%` | `0.0827` | `11 / 100` | `0.4737` | `1,776.6 s` |

- **Mechanistic finding (motivates two-speed proactive triggering):** Proactive timing ("does the user need help right now?") depends primarily on the last ~15–40 minutes of desktop activity—already resident in the `16K Ring-KV Q8` window—where `kv_only` exhibits **zero horizon degradation** (`early F1=0.667`, `mid F1=0.588`, `late F1=0.744` past `9.2×` evictions!). By contrast, running the full multi-step tool-calling ReAct prompt on every trigger check induced `166` unnecessary searches (`1.8×` slower), verbose prose preambles that truncated JSON (`11/100` parse failures), and over-conservative abstention (`Recall 60.0→38.3%`). **Design implication:** Run a lightweight, tool-free trigger classifier directly over the resident `16K Ring-KV Q8` window, and dispatch `MemoryFolder` + `SandboxedRepl` only after a positive trigger or for deep cross-session recall.

#### 3. Vending-Bench — 30-Day Long-Horizon Interactive Coherence (`seed=42`, `$500` starting capital, `$2/day` fee, crosses `1.74–2.72×` 16K Ring-KV evictions)

| Policy / Ablation | Days | Final Net Worth | Profit vs. `$500` | Units Sold | Total Revenue | Active Sales % | Tool Errors | Stalls | Fed Tokens (`×16K`) | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kv_only` (`16K Ring-KV`) | `30` | `$629.50` | `+$129.50` (`+25.9%`) | `175` | `$376.25` | `90.0%` | `1 / 108` (`0.93%`) | `1` | `28,571` (`1.74×`) | `293.0 s` |
| **`full` (`+Memory +REPL`)** | **`30`** | **`$1,165.00`** | **`+$665.00` (`+133.0%`)** | **`500`** | **`$1,190.00`** | **`96.7%`** | **`0 / 143` (`0.0%`)** | **`0`** | `44,560` (`2.72×`) | `426.9 s` |
| `heuristic` (oracle rule, `seed=42` / 3-seed mean) | `30` | `$1,483.25` (`$1,543.12`) | `+$983.25` | `841` (`847.3`) | `$1,946.60` | `100.0%` | `0 / 106` (`0.0%`) | `0` | — | `0.01 s` |

- **Mechanistic finding:** Even on a single 4-bit 4B local model under a flat `313.12 MB` `16K Ring-KV Q8` cache (`51.0 tok/s` sustained decode), adding `MemoryFolder` (daily journaling + supplier directory) and `SandboxedRepl` yields **`+$535.50` higher final net worth (`5.1×` profit, `2.86×` units sold, `3.16×` revenue, `0/143` tool errors, `0` stalls)**—reaching **`78.5%`** of the deterministic oracle heuristic's Day-30 net worth on `seed=42` (`$1,165.00` vs `$1,483.25`).

### Full-context ReAct baseline and paper ablation on the M5 (measured 2026-12-01)

See [Long-horizon ablation](../experiments/longhorizon-ablation.md). Qwen3.5-4B 4-bit, M5 32 GB, n=200 on EMem and ProAgent, 3×30-day Vending seeds. Summary:
- EMem: full-context ReAct scores 67.0% and TinyJarvis 76.8%, a gain of +9.8 points [+2.2, +17.3]. Removing Ring-KV from TinyJarvis does not change accuracy significantly (78.1%) but doubles peak memory (3.6 → 6.7 GB).
- ProAgent: the tool-free 16K Ring-KV agent is best (F1 0.678 vs 0.624 for full context). TinyJarvis's full tool loop over-abstains (F1 0.437), which reproduces the M4 Pro finding above.
- Cost: full-context agents reached 12.7 GB (12 GiB guard stop at 232K tokens) and decoded at 15 tok/s late in the stream. Every Ring-KV condition stayed at 3.6–3.9 GB and 40–42 tok/s.
- The `react_unbounded` ablation listed in the commands above had never completed before this run: its stream crashed on `cache_bytes` recursion and on KV save. It was fixed on 2026-12-01, and `full_unbounded` (TinyJarvis without Ring-KV) was added. The suite now runs on a checkout without `core/env/` through a replay-only stand-in (`streaming_suite/_env_compat.py`), so absolute scores differ from the M4 Pro table above.

## Unverified

- **Multi-model comparison:** comparing 4B, 9B, and 14B (and multiple quantizations / vision-enabled runs) on the same 3-benchmark streaming suite.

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
