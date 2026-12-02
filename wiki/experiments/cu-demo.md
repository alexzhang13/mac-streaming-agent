---
title: Simulated computer-use demo (Jarvis research agent)
type: experiment
status: draft
updated: 2026-12-01
---

# Simulated computer-use demo (Jarvis research agent)

A demo environment, asked for by the user (2026-11-30): a computer-use agent that alternates between writing experiment notes in Notion, searching for what to do next, and running small experiments, using little RAM and little network traffic, recorded as a video along with all of its notes. The user allowed Prime Inference for this demo (user, 2026-11-30).

## Privacy scope

The demo runs a hosted model (Prime Inference) instead of a local one. This does not conflict with [D2](../project/decisions.md) because the desktop is simulated: the prompts contain only the seeded Notion pages, the offline web corpus, the project wiki, sandbox output, and a public dataset (ProAgentBench). No activity data from the user goes out. The agent runtime in `core/` is unchanged and stays local-only.

## Setup

- Code: `experiments/cu_demo/` (`desktop.py`, `agent.py`, `render.py`, `desktop.html`, `make_video.swift`, `web_corpus.json`). Tests: `tests/test_cu_demo.py` (4 offline tests). No new dependencies; stdlib + numpy, plus Swift/AVFoundation/WebKit for the video.
- **Desktop (in-process, simulated):**
  - Notion: in-memory markdown pages, seeded with a project brief (open questions from the wiki), an experiment log (E0 and E1 copied from measured results in [evaluation](../design/evaluation.md) and [inference runtime](../design/inference-runtime.md)), and an ideas backlog.
  - Browser: offline search over 24 hand-written "web" pages (`web_corpus.json`; their contents are agent background knowledge and **not verified**) plus every wiki page as an intranet. 61 documents in total, ranked by SQLite FTS5 bm25. No network.
  - Terminal: `core.sandbox.SandboxedRepl` (kernel sandbox, no network) with numpy, a 128 MB cap, a 20 s limit, and a restart every cycle. `data/desktop_events.csv` holds 3,013 real desktop events from the 5 ProAgentBench participants (app, duration, LLM-use flag; no window text).
- **Agent loop:** cycles of plan → search → execute → note, each with a step budget and an allowed tool set. Every step is a single stateless chat call: a fixed system prompt plus a state message (screen line, an index of the experiment log and backlog, and this cycle's scratch). Long-term memory is Notion only, so prompts stay at about 4–12 KB however long the run. Pacing: a base sleep between steps, multiplied by 4 or 15 when `kern.memorystatus_vm_pressure_level` reports warn or critical.
- **Honesty checks (enforced by the environment, not just asked for in the prompt):**
  1. Phase gates: search cannot finish without opening a source, execute cannot finish without a successful run (one 2-step retry), and note cannot finish without a log entry.
  2. Fact-check: every number in an entry's Result bullets must match something the cycle's `run_python` calls printed (to the claimed precision), or a ratio, difference, or percentage of printed numbers. Otherwise the append is rejected.
  3. Reviewer: one extra call per cycle sees all of the cycle's code and output plus the draft entry, and flags contradictions or setups that are circular or decided by construction. After a rejection, the agent may do up to 2 fix-up runs.
  4. One entry per cycle (one corrected replacement allowed), and backlog near-duplicates (word Jaccard ≥ 0.5) are dropped.
- **Video:** `render.py` turns `trace.jsonl` into frames (decision frame + result frame per step, title and end cards), and `make_video.swift` renders them in an offscreen WKWebView and encodes 1920×1200 H.264. Rendering runs after the agent, never alongside it.
- Machine: Apple M5 (Mac17,2), 32 GiB, macOS 26.7.2. This is not the 24 GB M4 Pro of the earlier experiments. Model: `qwen/qwen3.6-35b-a3b-fast` on Prime Inference, temperature 0.3, max 2,400 output tokens, team billing via `X-Prime-Team-ID`.

## Refinement history (measured on this machine)

"RAM" is the peak physical footprint of the agent process plus its sandbox worker (`proc_pid_rusage`). "Traffic" is HTTP request plus response body bytes (gzip responses; headers and TLS not counted).

| Run | Cycles | Steps | Wall | Peak RAM | Traffic | Cost | Parse fails | Logged entries | What changed before it / what it showed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| r1 | 2 | 24 | 43 s | 45 MB | 175 KB | $0.017 | 0 | 2 | First version. Backlog items re-appended as duplicates; a near-miss `notion_check` failed; E2 was an oracle that wins by construction. |
| r2 | 3 | 45 | 114 s | 71 MB | 432 KB | $0.057 | 5 | 4 (1 duplicate) | Phase gates, dataset, quality rules. Cycle 3's runs all failed to parse, and the note phase then **invented numbers** ("1.2 GB", "p=0.68"). |
| r3 | 4 | 52 | 144 s | 260 MB | 483 KB | $0.062 | 1 | 4 | Fact-check, no-run → "inconclusive", `strict=False` JSON, one entry per cycle. A per-second numpy grid pushed the sandbox to ~210 MB. E5 misread its own table and was circular. |
| r4 | 4 | 59 | 223 s | 71 MB | 579 KB | $0.088 | 1 | 4 | 160 MB sandbox cap + restart per cycle, reviewer call. The reviewer only saw the last 3 outputs and raised false alarms. |
| r5 | 4 | 60 | 183 s | 70 MB | 636 KB | $0.078 | 3 | 3 | The reviewer sees all of the cycle's runs; one corrected replacement allowed. Real reviewer catches; parse failures came from escaped code in JSON. |
| r6 | 5 | 70 | 171 s | 174 MB | 743 KB | $0.078 | 0 | 5 | Code in a fenced block, salvage parser, fix-up runs after a review, topic-diversity rule. Five distinct topics, but an empty-code run counted as a success. |
| r7 | 3 | 37 | 67 s | 69 MB | 337 KB | $0.031 | 0 | 3 | 128 MB cap, empty code rejected, lenient fences, near-duplicate backlog. Fact-check false positive on 8.8% vs 0.0882 (fixed after this run). |
| demo_v1 | 10 | 144 | 462 s | 94 MB | 1.48 MiB | $0.205 | 3 | 6 of 10 | ×100 percent rule; seed backlog item rewritten to avoid an oracle. 4 cycles logged nothing: the fact-check rejected unit-scaled numbers ("2.41" for 2,413,895,360) and some invented ones (0.42, 7.1, 24.3), the agent wasted note steps trying `run_python`, and the note budget ran out. IDs skipped (E2, E4, E6, E8). Topics stayed on AIMD/hysteresis/H2O. |

Examples of what the reviewer caught (r5/r6, from `summary.json`): an entry called a throughput drop to 0.000 "negligible"; one called AIMD's higher latency a "reduction"; one compared against a fixed budget whose 0 flaps follow by definition; one wrote 0.0494 where the output said 0.0444.

## Final demo run

Changes after demo_v1: the fact-check accepts k/M/B unit scaling; the note phase may use `run_python` twice for summary numbers (their output counts as results); the note phase gets 2 extra steps once if nothing is logged; experiment IDs are always max+1, so the log has no gaps; three backlog seeds point at brief questions not yet tried (notification timing on the real events, the earliest memory-pressure signal, the dHash threshold).

Command: `uv run python -m experiments.cu_demo.agent --cycles 10 --interval 1.5 --out experiments/cu_demo/runs/demo` (2026-11-30, about 23:50; another Claude session was running M5 kernel benchmarks on the same machine at the time).

| Steps | Wall | LLM time | Peak RAM | Traffic (up / down) | Tokens (prompt / completion) | Cost | Parse fails | Reviewer passes | Logged entries |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 163 | 689 s | 439 s | 153 MB | 1.84 MiB (1.70 / 0.15) | 457K / 69K | $0.234 | 0 | 10 | 9 of 10 (E2–E10) |

- RAM: the agent process sits at about 26 MB between experiments (HUD, step 82). Peaks come from the sandbox worker during a run (cap 128 MB) and drop when it restarts each cycle.
- Traffic: about 11.8 KB per step on average, about 92% of it upload (the stateless prompt). Responses are gzip-compressed.
- Topics: notification timing on the real events (E2), earliest memory-pressure warning (E3), breakpoint hysteresis (E4, E8, E10 — a repeat), AIMD (E5), causal heavy-hitter eviction (E6), int4/int8 key quantization (E7), and a compression-rate hysteresis band (E9). The dHash cycle did not get an entry past the checks.
- Quality: the reviewer flagged 6 of 10 drafts. Most were fixed before logging (E2's misattributed FA proxy, E8's onset count). E5 still claims a CSV-derived load that the reviewer said was synthetic, because only one review round is allowed so the agent cannot loop.
- All notes, verbatim, with the reviewer's verdicts: [Jarvis demo notes](cu-demo-notes.md).
- Video: `experiments/cu_demo/runs/demo/demo.mp4` (H.264, 1920×1200, 301 s at 1.6× step speed, 25 MB; gitignored). Made with `uv run python -m experiments.cu_demo.render experiments/cu_demo/runs/demo --speed 1.6`: 32 s, 408 MB peak RSS for the WebKit renderer, after the agent had exited.

### Findings for the project (from the agent's notes; toy-level, not verified here)

- E2 (real ProAgentBench events): app switches precede 82.6% of LLM-use onsets within 2 s, at about 3.9 triggers per onset; idle-gap rules catch fewer per interruption. This candidate trigger for [user interaction](../design/user-interaction.md) is worth checking against the ProAgentBench ground truth.
- E3/E9 (toy model): compression rate led swap-out and the pressure level by about 14 s, and a hysteresis band cut flapping by 74%. This agrees in direction with [bottleneck probes](bottleneck-probes.md), where the compression rate was the signal that moved.

## Open questions

- Should topic repetition be blocked in the environment (e.g. refuse an idea whose title overlaps a logged entry), as was done for numbers, instead of being asked for in the prompt?
- Should a reviewer-flagged entry get a second, final review, at the cost of about one more call per cycle?

## Unverified

- The 24 simulated web pages in `web_corpus.json` summarize papers and docs from background knowledge. They were not checked against the originals, so a claim the agent cites from an `*.example` URL is only as good as that summary.
- The agent's experiments are toy simulations. Its takeaways are hypotheses for the project, not measurements of the real system.

## Related

- [Agent harness](../design/agent-harness.md)
- [Evaluation](../design/evaluation.md)
- [Memory and retrieval](../design/memory-and-retrieval.md)
