---
title: TODO — external benchmarks (resume after restart)
updated: 2026-12-06
status: done
---

# TODO: external benchmarks, resume after restart

> **Closed 2026-12-06.** Every item below is done. The results, ablation and telemetry are in [longhorizon-ext-benchmarks.md](longhorizon-ext-benchmarks.md), and the LaTeX section is `wiki/report/sections/04c_ext_benchmarks.tex`.
> Deviations from the plan below:
> - **τ² step limits:** τ²'s step and error limits (100 / 10) replaced the planned 30-turn cap, after one task looped through 108 tool calls.
> - **No README:** the repo has no README to update.
> - **No kernel session:** `mac-streaming-agent-e6` no longer existed, so there was no one to notify.

This is the complete list of what is left for the user's goal (2026-12-05):

> Resume the evaluations, and also add tau2-bench airline as another evaluation. Remember, we explicitly care about ablating TinyJarvis with different components (e.g., search tool, etc.) versus a basic ReAct agent for the benchmark. Remember to track the computer's properties (thermals, fans, memory usage, etc.) over time over these runs.

The original goal (2026-12-02) covered OOLONG, MT-Eval and MemoryAgentBench, fed in increments, with progress tracking and a rename to TinyJarvis. The rename is done.

The background and the interim results are in [longhorizon-ext-benchmarks.md](longhorizon-ext-benchmarks.md).

## Progress since resume (2026-12-05, from 20:20 EST)

- **Telemetry:** `sysmon.py` has run for the whole campaign, writing to `paper2/sysmon/ext_v4.jsonl`, on AC power.
- **macOS 27.2.1 (installed during the restart) caused two problems:**
  1. **Ring-KV prefill kernels failed to compile.** Fixed with `metal::remove_addrspace_t`; tests pass. See [m5-nax-kernels.md](m5-nax-kernels.md).
  2. **IOReport energy counters are frozen**, so GPU and CPU watts read 0. The report uses AppleSMC system power and GPU active % instead. See [pressure-axes.md](pressure-axes.md).
- **DetectiveQA `full_unbounded`: done, 0.70** (29 min, peak 8.15 GiB). The `no_repl` and `full` cells crashed on the kernel error and are being rerun.
- **τ²-airline adapter: built.**
  - Code: `tau2_server.py` runs in τ²'s venv; `airline_bench.py`; `run_suite --bench tau2`; `paper_matrix` bench `tau2`.
  - Checks: replaying gold actions scores 50/50; an empty conversation scores 23/50 (the do-nothing floor); 2 tests were added to `tests/test_paper_harness.py`.
  - The LLM smoke test is queued.
- **Report:** `paper_report --phase ext` now covers τ² and adds the telemetry table and `fig33_ext_telemetry.png`.

## State at stop (2026-12-05 20:04 EST, verified)

- **Nothing running.** All run_suite, paper_matrix and sysmon processes were stopped before the restart.
- **Uncommitted.** Nothing is committed, including the TinyJarvis rename across 84 files, the new benchmark code and the wiki edits. Commit only when the user asks.
- **Conditions in every matrix:**
  1. `react_unbounded`: baseline ReAct, full-context bf16 KV, no memory, no REPL.
  2. `kv_only`: +Ring-KV 16K q8.
  3. `no_repl`: +memory folder (search/read/write).
  4. `full`: +sandboxed Python REPL; this is TinyJarvis.
  5. `full_unbounded`: TinyJarvis without Ring-KV.

| Cell | State |
|---|---|
| MT-Eval × 5 | **done** (v2): 0.842 / 0.766 / 0.687 / 0.671 / 0.811 |
| MAB EventQA, FactConsolidation, ICL × 5 | **done**; their rows stand (AR/CR/TTL macro 0.684 / 0.451 / 0.438 / 0.476 / 0.678) |
| MAB DetectiveQA rerun (`mab_lru`): `react_unbounded`, `kv_only` | **done**: 0.80, 0.80 |
| MAB DetectiveQA rerun: `no_repl`, `full`, `full_unbounded` | **TODO**. The interrupted `no_repl` cell was deleted. |
| OOLONG × 5 | **TODO**, not started under the fixed harness. The v1 runs in `paper2/ext_superseded/oolong_v1_240tok/` are invalid. |
| τ²-bench airline × 5 | **TODO**. The adapter is not written yet; the design is below. |
| System telemetry | The logger is written (`experiments/benchmarks/streaming_suite/sysmon.py`) and was tested. The report figure and table are **TODO**. |

## Before resuming

1. **Plug in AC power.** At the last check the Mac was on battery (100%). Long GPU runs on battery drain it and may change speed and thermals compared with earlier runs. The telemetry records `on_battery`, so check it.
2. **Check free memory.** At the last check 22.9 of 32 GiB was in use before any run. The guards stop a cell at 12 GiB per process or 28.5 GiB for the host. Full-context cells peak at 7.7–8.5 GiB (OOLONG and MAB baselines), so close large apps first, or a cell may end with guard stops.
3. **Tell the kernel session, if it still exists.** `mac-streaming-agent-e6` agreed to hold all GPU runs, including a pending 3-bit model download, while these run. Use `ListAgents`; if it is listed, `SendMessage` before starting and again when the GPU is free. It was told the GPU is free at this stop.
4. **Ask before heavy work** (AGENTS.md). The user already authorized these runs in the goal above.

## 1. Start the telemetry logger first, for the whole campaign

Run it in the background from the repo root, and keep it running until every run below is done:

```
R=experiments/benchmarks/results/streaming_suite
uv run python -m experiments.benchmarks.streaming_suite.sysmon \
  --out $R/paper2/sysmon/ext_v4.jsonl --matrix-log $R/paper2_ext_v4.log --interval 5
```

Each sample is one JSON line. It holds `SystemMetrics` (system/CPU/GPU power, memory used, swap, compression, pressure, die temperature, fan RPM and %, P/E-CPU active %, GPU active %, battery), plus `suite_pid` and `cell` (the running `[phase] bench / cond`). Its `agent_footprint_mb` is the running run_suite process's footprint.

`paper2/sysmon/ext_v3.jsonl` has 9 samples from the aborted 2026-12-05 attempt. Keep it; it is the pre-run baseline.

## 2. Resume DetectiveQA and OOLONG (≈ 7–9 h)

```
uv run --with nltk --with emoji --with langdetect python -m experiments.benchmarks.streaming_suite.paper_matrix \
  --phase ext --benches mab_lru,oolong > experiments/benchmarks/results/streaming_suite/paper2_ext_v4.log 2>&1
```

- **Resumable.** Cells with a `summary.json` are skipped. A cell killed mid-run has only `run.log`; delete that directory before rerunning (`rm -r paper2/ext/<bench>/<cond>`).
- **Expected time:** DetectiveQA is about 10–30 min per cell (baseline 27 min, Ring 9 min). OOLONG is about 50 min per cell for the baseline, and about 2.5 h for each tool cell (about 100 s per question with tools, 84 questions).
- **Check after the first OOLONG cell:** look at `forced_final` in `probe_meta` and confirm replies are no longer truncated. The 2026-12-02 smoke test passed: the baseline scored 1/3 with answers parsed, TinyJarvis 0/3 with answers parsed.

## 3. Build the τ²-bench airline adapter (not started)

### Decisions made with the user (2026-12-05)

- **User simulator:** the local Qwen3.5-4B (the same loaded model, its own cache). No cloud, no API key. Scores are comparable across our 5 conditions, not with the public leaderboard.
- **Scope:** airline only, all 5 conditions. The user's later goal replaced the earlier "adapter + smoke test only" answer.
- **Communication scoring:** use τ²'s non-LLM `--communicate-scorer substring`, never an LLM judge.

### Facts checked (README and docs via web fetch, 2026-12-05; not yet confirmed in source)

- **Repo:** `https://github.com/sierra-research/tau2-bench`. It needs Python `>=3.12,<3.14`. **This project is 3.15** (`requires-python >=3.14`), so τ² cannot be imported in-process.
- **Data:** bundled in `data/tau2/domains/airline/` (`tasks.json`, `split_tasks.json`, `policy.md`, `db.json`). The frozen text set is `airline_50` (50 tasks).
- **Reward:** the product over `reward_basis`, default `["DB", "COMMUNICATE"]`:
  - `DB`: the final DB hash must equal the hash from replaying the task's gold actions. No LLM.
  - `COMMUNICATE`: uses an LLM judge by default, which we replace with `substring`.
- **Custom agents:** `HalfDuplexAgent` in `tau2.agent.base_agent`, with `generate_next_message(message, state)`. Registered via `registry.register_agent_factory`.
- **Gym interface:** `tau2.gym` (`uv sync --extra gym`) has `AgentGymEnv(..., solo_mode=...)`.

### Planned design

1. **Clone** into `experiments/benchmarks/data/tau2-bench` (gitignored), then `uv sync` inside it. That gives its own 3.12 `.venv` and adds no dependency to this project.
2. **Environment server.** Write a small JSON-lines stdin/stdout server that runs in τ²'s venv. It uses τ²'s own airline environment and evaluator, so scoring is faithful. Commands:
   - `reset(task_id)` → policy, tool schemas, the user scenario.
   - `tool(name, args)` → result.
   - `evaluate(trajectory)` → reward with DB and COMMUNICATE (substring) parts.

   **First, read τ²'s source** (`src/tau2/environment`, `src/tau2/evaluator`, `src/tau2/domains/airline`, `src/tau2/user`) for the exact API. None of it has been read yet.
3. **Agent side** (in this project, new `airline_bench.py` or added to `multiturn_bench.py`):
   - Add the airline tool schemas to the stream's `tools=` in all 3 `_ensure_llm_loaded` branches of `RecordingAgent` (`streaming_suite/__init__.py` ≈ l.860–905). The ReAct baseline currently gets `tools=None`; it must get the airline tools only.
   - `Toolbox.run` dispatches by `_<name>`. Route unknown names that are airline tools to the environment server.
   - TinyJarvis conditions keep search/read/write (+python) as well.
4. **Long-horizon framing** (needed so Ring-KV and memory matter; one airline conversation is far under 16K tokens):
   - 5 sessions × 10 tasks, each session a fresh agent with one persistent stream.
   - The airline `policy.md` is fed once at session start as a document observation through `Feeder`, identically in all conditions, so it is also logged to `log/`.
   - Between customers, add 3,000 tokens of desktop activity (ProAgentBench events, as `_mteval_filler`).
   - Under Ring-KV the policy gets evicted, and memory conditions can `search` it.
   - Keep each session's total under the 12 GiB guard for full-context cells (aim ≤ about 80K tokens).
5. **User simulator:**
   - Uses τ²'s user-simulator system prompt (path TBD from source, e.g. under `data/tau2/user_simulator/`) plus the task's `user_scenario`.
   - Generated by the same loaded model with a fresh prompt per turn; conversations are short.
   - Ends on `###STOP###`, `###TRANSFER###` or `###OUT-OF-SCOPE###`. Cap about 30 agent steps per task.
6. **Metrics:**
   - pass^1 reward (DB × COMMUNICATE-substring), plus DB-only.
   - Split by position in the session (tasks 1–3 vs 4–10, before and after the policy is evicted).
   - Tool calls split into domain vs memory.
   - The same cost table as the other benchmarks.
7. **Wiring:** `run_suite.py --bench tau2`, `paper_matrix.py` phase ext bench `tau2`, `paper_report` (`EXT_BENCHES`, `ext_units`, `BENCH_TITLE`, fig30–32 specs), and a scorer test in `tests/test_paper_harness.py`.
8. **Smoke test** on 2–3 tasks per condition (`react_unbounded` and `full`), then the matrix:
   ```
   uv run --with nltk --with emoji --with langdetect python -m experiments.benchmarks.streaming_suite.paper_matrix \
     --phase ext --benches tau2 >> experiments/benchmarks/results/streaming_suite/paper2_ext_v4.log 2>&1
   ```
   Expected time is unknown; measure it in the smoke test.

## 4. Telemetry in the report (not started)

Add to `paper_report.py` (`main_ext`):
- **A timeline figure** (e.g. `fig33_ext_telemetry.png`) from `paper2/sysmon/*.jsonl`: die temperature, fan %, system and GPU power, memory used plus run_suite footprint, and swap, over wall time, with cell bands from the `cell` field.
- **A per-cell table:** mean and max die temperature, max fan %, mean system power, energy (∫ power dt) per cell and per question, max memory used, swap growth, and whether it ran on battery.

## 5. Report and write-up (after all runs)

1. `uv run --with matplotlib python -m experiments.benchmarks.streaming_suite.paper_report --phase ext` → `paper2/ext/report/{tables.md,stats.json}` and `wiki/report/figures/fig30–32` (+33). The DetectiveQA rows from `mab_lru` are merged automatically, so the MAB 4-competency macro becomes comparable.
2. **Fill in** [longhorizon-ext-benchmarks.md](longhorizon-ext-benchmarks.md):
   - Replace the interim Results with final numbers for OOLONG, MT-Eval, MAB and τ²-airline.
   - Add paired differences, the component ablation (Ring vs Memory vs REPL vs ReAct), the cost table and the telemetry.
   - Update the Progress table and set the status to done.
3. **Analyze why the memory and REPL conditions underperform.** Seen so far: low tool use (8–9 calls in 380 MT-Eval turns), fragile regex code on OOLONG, and a possible prompt-length confound (untested).
4. **Add a LaTeX section** `wiki/report/sections/04c_ext_benchmarks.tex` and `\input` it in `wiki/report/main.tex`.
5. **Update** the README benchmark section, `wiki/ENTRY.md` (drop "Paused, TODO") and `wiki/LOG.md`.
6. **Tell `mac-streaming-agent-e6`** the GPU is free.
7. **Give the user a final summary** with the numbers and comparisons.
8. **Mark this TODO page done**, or delete it and log that.
