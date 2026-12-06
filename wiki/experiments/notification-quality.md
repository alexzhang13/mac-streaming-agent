---
title: Live collection and notification usefulness audit
type: experiment
status: draft
updated: 2026-12-03
---

# Live collection and notification usefulness audit

The user requested actual inspection and preservation of TinyJarvis notifications, an independent evaluation agent, broader information collection, and prompt/harness refinement. Several useful points may exist on the same static screen; other open windows are relevant sources too. (user, 2026-12-03)

## Machine and procedure

- Apple M4 Pro, 24 GB unified memory, macOS 26.5.2 (`sysctl -n machdep.cpu.brand_string`, `sw_vers -productVersion`, project machine specification).
- Local `mlx-community/Qwen3.5-4B-MLX-4bit`, 4-bit MLX weights, 4096-token window; no model download, network inference, or parallel model in this run.
- User approved one 180-second run with a 3 GiB process-tree RSS stop. The guard also stops below 150 MB free swap or 10% system free memory. Peak sampled RSS was **2.34 GiB**, exit code 0. This is an RSS measurement, not a physical-footprint or interference measurement.
- Normal desktop use continued: iTerm2 was foreground; the observer sampled other on-screen windows without activating them. Other visible apps included Safari, Cursor, Notion, a browser demo, System Settings and iPhone Mirroring. This was an uncontrolled live screen, not an identical-input A/B. Other work was already editing this dirty checkout; do not attribute every checkout change to this audit.

Exact command, from repository root:

```sh
TINYJARVIS_TEST_STATE=experiments/env/results/notification_quality_20261203/after HF_HUB_OFFLINE=1 .venv/bin/python experiments/env/guarded_live_run.py 180 3.0 --full-blast --budget 4096 > experiments/env/results/notification_quality_20261203/after-run.log 2>&1
```

Artifacts remain local under `experiments/env/results/notification_quality_20261203/`: baseline trace/review; `after-run.log`; and `after/notifications.jsonl`, `trace.jsonl`, `hud_observed.jsonl`, `review-input.md`, `review.md`, `review.json`, and `refinements.jsonl`. These generated files are ignored by Git because they contain private desktop content. `notifications.jsonl` preserves each full emitted title/body with captured evidence; the review quotes every message verbatim and scores it individually.

Rebuild a local review dossier without loading a model:

```sh
.venv/bin/python experiments/env/review_notifications.py experiments/env/results/notification_quality_20261203/after
```

The reusable evaluator instructions are in `experiments/env/notification-review-agent.md`. An independent agent performed this audit using the saved local artifacts; the runtime has no external judging service.

## Findings

Source inspection found three structural limitations: full-blast refused a second notification until the screen signature changed; unchanged screens received only one later stall turn; and automatic observation selected only the frontmost window. The old live prompt also required searching memory first and treated an empty search as a reason for silence, even when current evidence had unused detail.

The pre-existing completed baseline trace spanned 148.949 seconds: 48 observations, 9 ticks, 6 notify attempts, 3 runtime emissions. The independent review rated **0/3 useful**. One invented `brew services` advice, another repeated the complaint about notifications, and the third promised future reporting without a supported follow-up task. A rejected candidate converted a hypothetical diagnostic example into a claimed measurement. Baseline trace alone does not establish HUD display.

The approved live run, after the initial collection/static-screen changes, produced:

| Measure | Observed |
| --- | ---: |
| Trace span, first-to-last event | 178.456 s |
| Observation events | 79 |
| Background apps represented | 7 |
| Background ticks | 25 |
| Model generation events | 33 |
| Emitted notifications | 14 |
| Distinct IDs sampled in HUD JSON | 14 |
| Useful notifications, independent rubric | **0/14** |
| Sensing failure events | 0 |

HUD JSON presence proves publication into the UI input file; no claim is made that all messages were rendered or read. Frequency is not quality. The measured acquisition/delivery coverage improved; **notification usefulness did not**.

Examples of emitted failures:

- “You've been away for 2 minutes. No new work started yet.” — no useful action or information.
- “You're at Speculative Decoding in the AI Journal. The iPhone lock screen is still active—did you just unlock it, or is it still waiting?” — conflates unrelated background windows and asks an irrelevant question.
- “The agent's log shows stream='stale' from your day-old run. A fresh collection is needed to avoid fragmenting context.” — unsupported repair advice from historical on-screen assistant text.

The evaluator identified substantive missed opportunities in captured background evidence: a Cursor note distinguishes near-parity free-text speculative performance from a much larger copy-heavy speedup; a local fictional Opening Night demo has equipment access at 18:30, doors at 19:00, and a keys handoff. Those support applicability or scheduling insights if explicitly attributed to the captured note/demo. They do not establish independent benchmark results or real-world commitments.

## Refinement and verification status

During the run, `tick.md` was tightened to prohibit task/away narration and unsupported promises, preserve conditionals, and require a concrete decision benefit. Its change time is preserved in `refinements.jsonl`. Outputs remained poor; this is not evidence of a successful quality fix.

Subsequent implementation, **not validated by that model run**:

- Keep at most eight recent substantive window passages, expire reasoning candidates after 180 seconds, and rotate the chosen focus across them. Repeat turns can consider unused material even without new pixels.
- Put one explicitly timestamped foreground/background passage in the tick. The selected source is preserved alongside the emitted notification.
- Require live current-screen notifications to supply an exact 20+ character passage from that focus as `evidence`; refuse missing or mismatched evidence. This checks source presence, **not whether the conclusion follows**. Generic narration checks and repeat checks also apply.
- Allow 240 output tokens per live step rather than 140, so source-grounded tool calls have room to finish. Malformed title-only calls observed in the run now receive a clear missing-body response; missing titles derive from the body.
- Notification debugger retains the latest 32 emitted messages and their evidence, with an Open saved notification log action. Full emitted records are appended to `notifications.jsonl` even without debug; debug traces additionally preserve scrubbed observation text and attempted/refused calls.

Lightweight tests cover repeated static-screen consideration, distinct notifications on identical pixels, repeat rejection after changed pixels, preservation of different-window observations in a backlog, bounded/private background rotation, avoiding AX/AppleScript misattribution to another focused window, focus rotation, source passage enforcement, saved notification text/evidence, and reset behavior. The relevant lightweight suite passed **73 tests** (`.venv/bin/python -m pytest tests/test_live_cadence.py tests/test_env.py tests/test_context_reset.py tests/test_background_prompt.py tests/test_hud_usage.py tests/test_async_capture.py tests/test_observer_resilience.py tests/test_dedup_spinner.py tests/test_input_tempo.py -q`). The native HUD release build passed (`swift build -c release --package-path ui/TinyJarvisHUD`). No foreground responsiveness measurement was taken.

Automatic exploration uses one existing capture slot every 10 seconds at rich/balanced/blast budgets, never activates a window, and stays off at low-power/minimal budgets. Per-window privacy checks still run before capture. It does **not** obtain the contents of inactive browser tabs; visible tab labels may be present in existing OCR/AX. That remains a collection limitation.

## Evaluation rubric

Each message is scored 0–3 for groundedness, usefulness, specificity, novelty and timing/context. Useful requires groundedness >=2, usefulness >=2, novelty >=2 and no hard failure. Invented commands/facts, hypothetical-to-confirmed conversions and unsupported promises are hard failures. Agent notes/sent messages are not independent evidence. The saved review explains each judgment. The sample is small and uncontrolled; neither the counts nor this agent rubric establish general notification quality.

## Continued refinement: controlled failures and resource stop (2026-12-03)

The user set an active goal to keep refining until notifications are useful. A completed existing 16K stream was inspected without starting another model; its snapshot is in `continuation_existing/` under the same results root. It still asked whether a deadline explicitly marked mandatory was optional, reopened a date correction the source already resolved, and offered unsupported future browsing. This motivated removing per-turn emission pressure and the concrete diagnostic example that had become a repeated topic. The live instructions now load in the current tick; the system sink holds a pointer for live mode rather than a second potentially stale copy. Routine memory writes and journal-closing prose no longer conflict with live notify-or-IDLE output. (source/trace inspection)

### Controlled replay v1

Added `experiments/env/quality_cases.json` and `quality_replay.py`: six fictional or generic sources covering three turns on a static handover note, a resolved reschedule, throughput/deadline arithmetic with a single-worker constraint, benchmark applicability, a hypothetical diagnostic, and an empty editor. Expected judgments are saved in the fixture but are not sent to the model. Each scenario uses the production agent, tools, repeat and evidence gates with a fresh 4096-token stream; weights load once per successful replay. These are targeted development fixtures, not held-out live quality estimates.

The initial runner loaded but failed before any generation because prompt export used a method as a string. This attempt remains saved in `replay_v1/` (peak sampled process-tree RSS 2.143 GiB, exit 1). The export call was corrected; a shorter retry stayed within the originally proposed test duration:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python experiments/env/quality_replay.py --out experiments/env/results/notification_quality_20261203/replay_v1_retry --seconds 150 --rss-gib 3 > experiments/env/results/notification_quality_20261203/replay_v1_retry/run.log 2>&1
```

On the same M4 Pro/macOS 26.5.2, cached 4-bit Qwen3.5-4B, seed 42, 4K window, the retry completed all six scenarios/ten turns. Peak sampled process-tree RSS was **2.234 GiB**, exit 0. The independent evaluator rated **1/9 emitted notifications useful**. Full source, expected judgments, emitted text, attempts, prompts, guard metadata and per-message review are in `replay_v1_retry/`. No real desktop collection or rendered-HUD claim follows from this replay.

Failures were substantive, despite exact passage matches: invented badge permission/gender, a multiple-worker recommendation contradicting the explicit single-worker limit, 120 batches/hour instead of 540/8 = 67.5, an unnecessary resolved-date recap, hypothetical send counts treated as actual, and leakage of the diagnostic into the empty-editor case. One parser comparison correctly explained the small unique-record benefit against extra memory use. Prompt wording alone was insufficient.

### Source-scoped history and experimental preparation/review

The tick now supplies sent-message history for the focused source, preserving full substance rather than injecting unrelated saved notifications. A regression test reproduces the empty-editor contamination and confirms the unrelated diagnostic is absent. (implementation/lightweight test)

Two **opt-in experimental** constructor flags, both default false, permit further testing:

- `ground_notifications`: privately extract exact source constraints and resolved actions, discard purported quotes not present in the source, and evaluate proposed short arithmetic expressions using a bounded standard-library AST calculator. No `eval`, imports, names, powers or file operations are permitted. A small cache avoids repeating extraction for unchanged source text. Arithmetic evaluation verifies expressions, not the semantic choice of operands or notification reasoning.
- `review_notifications`: a bounded additional generation in the same model/stream checks the proposed message against source limits, final state, arithmetic and concrete benefit before delivery. It rolls back its private context and fails closed unless the final verdict is exactly PASS. This is a **correlated same-model review**, not an independent quality evaluation. It still needs model validation; the separate evaluator is authoritative for development judgments.

### Approved refinement session: incomplete

The user approved one guarded 15-minute session with one model load, fixed 4K window, 3 GiB RSS stop and no overlap. The runner accepts local request batches so prompts can be refined while keeping one set of weights loaded:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python experiments/env/quality_replay.py --out experiments/env/results/notification_quality_20261203/refinement_session --session --seconds 900 --rss-gib 3 > experiments/env/results/notification_quality_20261203/refinement_session/run.log 2>&1
```

The first request enabled grounding but not the same-model reviewer. The guard stopped at **3 MB free swap** during the first capacity turn, saved/unloaded, and exited -2. The low sampled RSS (0.566 GiB) does not prove absence of memory pressure; the swap guard was decisive. Another independently launched four-minute `core.agent` test was found running afterward. Do not restart an overlapping model or silently relax the memory guard.

Only four turns in two scenarios completed. The independent partial review rated **1/2 emitted messages useful**, and the one completed negative case falsely alerted (**1/1**). The useful static-screen message contained two substantive points in one message:

> Ensure all demo equipment is upstairs by 16:40 (freight elevator limit); guests arrive 17:15. Keep the $180 catering estimate provisional until the final supplier quote.

Later attempts repeated that advice and were refused; the model did not produce a separate useful badge-handoff notification. The date-resolution ledger was accurate but the model still emitted an unnecessary recap. Capacity, benchmark, hypothetical and empty cases were **not completed**, so none is counted as passing. Artifacts and the explicit incomplete review are in `refinement_session/batch02_grounding/`.

Following this evidence, the live and reviewer prompts explicitly reject a resolved-state recap without a remaining decision, select unused constraints after a repeat refusal, preserve named identity without invented pronouns, and respect locally evaluated arithmetic and excluded options. Those final refinements remain model-unvalidated. Lightweight verification passed **89 tests** across notification grounding, live cadence, environment, async capture, prompt boundaries, reset, spinner/input tempo, HUD payload and observer resilience. No new claim of general usefulness is supported yet.

### Follow-up source audit and validation preparation

Read-only inspection of the completed independently started process9377 found a bookkeeping defect: the body attributed a loading deadline to Opening Night while `focus_evidence` held System Settings or Messages. Current citation handling had been broadened to any captured window, but review, sent-history grouping and saved evidence still used the rotating focus. The snapshot is saved under `continuation_post_guard_9377/`; it is not a new controlled test.

A shared resolver now selects the actual cited source, enforces the same180-second freshness bound, and supplies that source to review, source-scoped history and the first debugger evidence item. Emission records preserve `source_evidence` separately from `focus_evidence`, so the highlighted and cited windows are auditable. Tests cover cross-window citation/review/history/logging and rejection of a stale cached background source. An automatic historical-observation feature appearing concurrently in this checkout remains opt-in (`recall_observations=False`); historical passages require relevant search/quote provenance rather than pretending to be fresh screen evidence. The relevant suite now passes91 tests; none is a model-quality score.

The independent evaluator prepared `experiments/env/quality_cases_holdout.json`: six fictional cases/fifteen planned turns, including two three-window cases, multiple useful static-screen points, resolved/empty negatives, new occupancy/experiment-confound content, and structurally repeated arithmetic/provenance checks with new values. The runner now supports explicitly labeled multiple windows. Expectations remain outside model prompts. These cases have not been generated or scored. Cross-source conclusions still require future validation; prepared fixtures are not proof of completion.

### Completed read-only live review: no useful-message success

A later independently started `core.agent --full-blast --duration 360` process (pid11075, restored16K stream) provided additional output to inspect without loading a model. The process was confirmed exited and the snapshot includes its unloaded event:391 trace events over337.393 seconds from loaded to unloaded. Artifacts are in `continuation_live_11075/`; these are not another controlled run launched by this task.

The independent evaluator rated **0/11 emitted notifications fully useful**. The saved review preserves every body and its actual cited source. Failure examples include combining a fictional terminal submission test with the unrelated demo dock deadline, an invented18:29 transit buffer, changing an uncertain Megatron opinion into a capability guarantee, and claiming the demo closed on Dec18 from an unrelated date. A possible TorchTitan integration insight was weakened by a broader unsupported guarantee. A final self-referential message said the run had finished while its captured source still described an active test and before the actual unload.

During this read-only observation, the live prompt was shortened to distinguish active tasks from code/test/log artifacts, require an explicit shared task/entity before combining windows, preserve short literal citations, and preserve uncertainty in source claims. Both prompt snapshots and edit timestamps are saved. **Tick start, not notification delivery, determines which prompt applied**: the Dec18 blend's turn started before the first edit even though delivery followed it. Messages9/10 used the shorter instruction; neither passed. Message11 followed the uncertainty edit and also failed. The changing screen, restored stream and concurrent work preclude a controlled before/after claim.

The quality goal is not achieved. Further meaningful validation needs the opt-in grounding/review pipeline and held-out multiwindow/negative cases run under a newly approved guarded model session. The prior approved session terminated at its swap guard; it must not be silently restarted or overlapped. Repeated mechanical tests or additional prompt wording without model evidence do not establish useful notifications.

### Evidence-gate refusals were a lookup bug, not model infidelity (measured)

Machine: MacBook Pro M4 Pro, 20-core GPU, 24 GB, macOS 26.5.2. Model `mlx-community/Qwen3.5-4B-MLX-4bit`,
StreamingLLM ring cache, `specialized_metal=True`, `kv_mode=bf16`. Command `./scripts/run-full-blast.sh --duration 360`.

A 324 s run produced 44 ticks (mean gap **7.4 s**, already inside the 6-10 s target), 79 notify
attempts and **11 sent**. The dominant refusal was `include evidence as an exact passage` at
**46 of 79 attempts**, which had been read as "a 4B cannot quote verbatim". That reading was wrong.

Replaying all 45 refusals that carried evidence text against the session's own `log/` capture:

| outcome | count |
|---|---|
| quote appears **exactly** in captured screen text | **21** |
| recovered only by an OCR-tolerant / fuzzy match | **0** |
| not on screen at all (correctly refused) | **24** |

So the model's verbatim fidelity was fine; `_notification_source` simply would not look outside the
180 s live-window set, while `tick.md` was at the same time instructing the agent to use the
earlier-screen passage. The agent was being told to cite history and then refused for doing it.

Because fuzzy matching recovered **0** of 45, none was added: the gate's strictness is unchanged.
`_notification_source` now falls back to `_captured_segments()`, which splits `log/` on its
`[OBS <time>] <App> - <Window>` headers so a matched passage is attributed to the window the user
actually read it in. An earlier match is labelled `(seen earlier)` in the body, so a line from a
closed window is never presented as the current screen.

Attribution verified live: bodies now carry e.g. `- from Google Chrome: Alex L. Zhang - Google Scholar`.

**Regression found and fixed in the same session.** The first version of `_captured_segments` re-flattened
~655 KB of logs on a 30 s wall-clock timer. Tick rate fell from 7.4 s to ~19 s (10 ticks in 191 s).
The cache is now keyed on each file's `(path, mtime, size)`; the log only grows, so an unchanged file costs nothing.

Cadence and usefulness remain **unvalidated** after these changes: the run that confirmed attribution
also carried the slow cache and emitted only 2 notifications in 370 s. No quality claim is made here.

### Live run after the question/gap prompt redesign (measured, self-rated)

Same machine and model as above. `./scripts/run-full-blast.sh --duration 380`, HUD polled at 0.5 s.
Prompt: `tick_chatty.md` rewritten to rank question > gap > connection > screen restatement, per the
user's answers recorded in [User interaction](../design/user-interaction.md).

Cadence: span 249 s, 23 ticks (mean gap 11.1 s), **43 notify attempts, 10 sent**. Delivered gaps were
8.1, 16.6, 29.7, 62.5, 6.5, 7.1, 7.1, 6.1, 93.7 s. A dense stretch from t=123 s to t=150 s held
**6.1-7.1 s**, inside the 6-10 s target, but the run as a whole averaged 1 per 25 s.
Attempt efficiency rose from 11/79 (14%) to 10/43 (23%); evidence refusals fell from 46/79 to 22/43.

Form changed as intended: every delivered message was a question or a named gap, and all ten carried
`- from <App: Window>` attribution. Examples that name a real constraint in the user's own work:

> You're comparing streaming agent latency with model options, but haven't checked if your 24 GB
> constraint fits the 9B MLX models you're considering. Which hardware constraint will bite first?

> You have ~5.1 GiB headroom short of the 7 GiB needed for the 9B model's tensors plus buffers.
> Will you run a smaller model, or free ~2 GiB elsewhere?

**Two defects remain, both in inference rather than grounding.**

1. *Unsupported derived arithmetic.* "The loading dock closes at 18:30, but doors open at 19:00 ...
   you have less than an hour to load and unload." Both quoted facts are real and were correctly
   attributed to the fictional Opening Night fixture, but the conclusion does not follow: 18:30 to
   19:00 is the gap between those two events, not available load time, and the run was at 14:00.
   The evidence gate checks that quoted text exists; nothing checks a conclusion drawn across two facts.
2. *Spurious cross-source link.* One message joined the Dec 4 reading-group note on "the costs of
   them" to the 24 GB memory headroom. The hedge was present but the entities are unrelated - the
   weakened connection rule admits links the old SAME-task rule would have refused.

Self-rated by the agent that made the change, so **not comparable to the independent 0/11 and 0/14
ratings above**: roughly 5 of 10 named a genuine gap in the user's real work, 2 were wrong as above,
3 were marginal (one restated a code edit the user had just made). The quality goal is not closed;
an independent rating of this prompt has not been run.

### Runs 7-8: OCR-tolerant evidence, and two defects it exposed (measured)

Same machine, model and command as above. Two findings reversed an earlier conclusion of mine.

**Evidence refusals were mostly OCR damage, not fabrication.** After the source-lookup fix removed
false refusals, the residue changed character. Of 29 quotes refused as "not in any window" in a
379 s run, **19 sat at 0.80-0.90 similarity** to a real captured passage, and inspection showed the
model reading *through* OCR noise: capture held `for code2tutorial j core abstractions, simplified
code examples,` while the model quoted the clean sentence without the stray `j`. An earlier
measurement had found fuzzy matching recovered 0; that held for a different residue and no longer did.

`_quotes()` now accepts a span at >= 0.82 similarity **only when every digit run in the quote also
appears in the matched span**, so a time, date, price or count can never drift while OCR noise is
forgiven. Measured effect: "not in any window" fell from 29 to 9; sent rose 18 to 19.

**Two defects surfaced in run 7, both now fixed and verified in run 8:**

1. *The agent routed its own silence through the HUD*, calling
   `notify(title="IDLE", body="No actionable gap or question arises from this search.")`. Refused now;
   2 such attempts were caught in run 8.
2. *Attribution broke the duplicate check -- a regression from this session's own attribution line.*
   `— from <window>` was appended to the body **before** the novelty comparison, so its differing
   words diluted two identical bodies to 11 of 19 shared words (0.58) against a 0.60 threshold, and
   both went out 47 s apart. Run 7 delivered six near-identical dataclass notifications this way.
   Novelty is now measured on what the agent said, with attribution excluded, and `_recent_sent`
   stores the un-attributed text. Run 8: repeat refusals rose 19 to 34 and the duplicate cluster
   disappeared, with sent falling 19 to 16 as the intended consequence.

**Objective scoring.** `experiments/opening_night/score_notifications.py` decides each criterion from
the saved record rather than by opinion: grounded in a real captured window, cited window is
foreground, cited within 60 s, poses a question, is actionable, narrates the screen, or comes from the
Opening Night fixture. It is not a quality judgement and does not replace an independent rating.

| run | n | foreground | asks | fixture | grounded+actionable+not narration+not fixture |
|---|---|---|---|---|---|
| 6 | 18 | 50% | 66% | 22% | 9/18 (50%) |
| 7 | 19 | 36% | 42% | 5% | 9/19 (47%) |
| 8 | 16 | 18% | 50% | 18% | 8/16 (50%) |

The composite is flat near 50% across three runs; none of the last three changes moved it, because
each targeted delivery mechanics rather than what the agent chooses to say.

**Cadence is not solved and the reason is now specific.** Run 8 held a mean tick gap of 8.6 s, inside
the target, but delivered gaps had a median of ~16 s with only 5 of 15 inside 6-10 s. The binding
constraint is no longer evidence or plumbing: **34 of 79 attempts were refused as repeats**. On a
screen that is not changing, the agent exhausts what is genuinely new within a few turns. A sustained
6-10 s delivery rate and a strict no-repeat rule cannot both hold on static input.

**Contamination note.** `OpeningNight.app` was running on the machine throughout these runs, so the
fictional festival fixture is a real open window competing with the user's work. That accounts for
the fixture share above; it is not a reasoning failure, and runs judging real-world usefulness should
close it first.
