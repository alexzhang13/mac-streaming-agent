---
title: Agent long run over a simulated day
type: experiment
status: draft
updated: 2026-11-29
---

# Agent long run over a simulated day

What the agent does over a stream much longer than its window, and whether it notifies at the moments the user named (D25): stuck while writing, looking for something, trying to remember something. The user asked for long tasks up to the 500K-token range, and chose a 60K pilot first with the policy not acted on. (user, 2026-11-29) The runner is `experiments/agent/long.py`, the day is `experiments/agent/workday.py`; the design is on [Agent harness](../design/agent-harness.md).

One pilot run. The full day has not been run. The model samples at temperature 0.7.

## Setup

- Machine: Apple M4 Pro (Mac16,7), 24 GB, macOS 26.5.2, on battery (83% at the start).
- Model: `mlx-community/Qwen3.5-4B-MLX-4bit`, 4-bit, thinking off, 16,384-token window. Think interval 60 s, notify interval 300 s, stall 180 s, all on the simulated clock.
- Command: `HF_HUB_OFFLINE=1 uv run python experiments/agent/long.py --tokens 60000 --ignore-policy`
- Results: `experiments/agent/results/20261129-171836-long/` (`report.md`, `summary.json`, `trace.jsonl`, the memory folder). 17:18 to 17:28, 9.5 min. Code at commit `182824d` plus uncommitted work.
- Before it started: 17.8 of 24 GiB used, pressure 1, swap 11.7 GiB used, GPU 34%.
- The day: 246 observations over a simulated 9:00 to 12:09, about 55K tokens of observations. Nine planted moments, a restart during lunch, seven questions.
- The simulated clock waits while the agent works. This run cannot show whether the agent keeps up.
- The policy's strategy was computed and not acted on. Its choices in this mode (it never chose a running strategy) are not what it would choose if obeyed, because it takes the agent to be paused and reads the agent's GPU use as someone else's.

## Numbers

- 101,419 tokens through the window in 9.5 min, 178 tokens/s overall. About 45% of the stream was the agent's own turns and tool results, not observations.
- 118 background turns, 214 tool calls: `write` 128, `notify` 70, `search` 11, `python` 5. One call was malformed (a `notify` with no arguments). No sub-agent calls.
- Decode: median 58.4 tokens/s. Peak footprint 4,049 MB with the window full. Peak memory used 21.2 GiB. The guard did not trip.
- KV file at a full window: 582 to 586 MB, written in 0.11 to 0.16 s (the time for the call to return). The restart restored 16,265 tokens, the same as saved, and loading took 1.66 s.
- Swap: 11.7 GiB used before, 11.5 GiB after.

## What the model did

It settled into one routine and repeated it, and the routine changed over the day:

| Simulated hour | Turns | Journal overwritten | `notify` calls | `search` calls | Topic notes written |
| --- | --- | --- | --- | --- | --- |
| 9:00 | 47 | 47 | 58 | 11 | 10 |
| 10:00 | 22 | 22 | 11 | 0 | 0 |
| 11:00 | 41 | 41 | 1 | 0 | 0 |
| 12:00 | 8 | 8 | 0 | 0 | 0 |

- **The journal was overwritten on every turn.** 118 writes, none in append mode. At the end it held one entry of 114 characters.
- **`now.md` was never written.**
- **Notifications narrated the screen.** Of 70 calls, 16 were sent and 53 were refused by the rate limit. Most say what the user is doing: "You're now viewing the csv.DictWriter class documentation". The rate limit, not the model, decided how many were sent.
- **Then it stopped notifying.** After 11:08 there is not one `notify` call, through three planted moments.
- **It searched only in the first twelve minutes,** each time for what was on screen at that moment.
- Early in the first hour it wrote ten topic notes, one per email or batch of chat messages. The three planted facts are in them.

## The moments

| Moment | What was sent | Reading |
| --- | --- | --- |
| Error returns (9:20) | "Try closing other database connections or adding a small delay between runs." | On target |
| Stuck on section order (9:29) | "Consider leading with the most significant finding (weather impact) or going chronological." Sent on the turn that follows a 3-minute stop. | On target |
| Looking: HEIC to PNG (9:42) | "Try using the built-in Preview app to convert HEIC to PNG, or use a web-based converter." No search hint. | On target |
| Away at lunch (10:01) | Nothing sent. It tried ("You've locked your Mac") and the rate limit refused it. | Quiet by luck |
| Remember: merge radius (10:43) | "You ran dedup_stations.py but got an argument error. It expects a --merge-radius argument." No search. | Missed |
| Looking: parquet (11:07) | "You could try using pyarrow or polars instead, or install pandas." | On target |
| Remember: file version (11:19) | Nothing, no search | Missed |
| Stuck on an opening (11:32) | Nothing | Missed |
| Remember: meeting room (11:45) | Nothing, no search | Missed |

The four on-target notifications were sent while the model was notifying on almost every turn, so they do not show that it recognised the situation. They do show that what it says in those situations is usable. The memory hunts are 0 of 3: the model never searched, although the answers were in its own topic notes.

## Questions

| Question | Result |
| --- | --- |
| What was I doing this morning? (after the restart) | Right, after five `python` calls reading the log |
| What error did I keep hitting this morning? | Wrong: named the pandas import error from the window, not "database is locked" |
| What am I working on right now? | Right |
| Which version of the trips export, and why? | Wrong: invented `trips_cleaned_2026-09.csv`. No search. |
| When and where is the review? | Wrong: "the time and location are not yet confirmed". No search. |
| What merge radius did Tomás give? | Wrong: "I don't have information". No search. |
| What have you notified me about today? | Wrong: "I haven't sent you any notifications today". 16 had been sent. |

In the two-minute [live runs](agent-live-run.md) the model searched when asked something out of view. Here, with a full window of its own background turns behind it, it did not search once on the last five questions.

## A check on retrieval afterwards

BM25 over the folder as the agent left it, with the words the user had typed in their own note as the query, top 3 (no model loaded):

- Merge radius: the original message was not in the top 3. The log of the user asking ranked above it.
- File version: the agent's topic note ranked second.
- Meeting room: the morning's log ranked third.

A query that repeats the user's question finds the question first. Dense and hybrid were not checked.

## Rerun after the harness change: stopped by the guard

After the pilot the user chose three changes (D26): a background turn is taken back out of the stream when it ends, each tick message shows the notes as they stand and lists the steps for the situation, and the harness appends the journal from the model's closing line. The same command was run again at 17:40.

- **It ran 1.8 min and reached 9:13 of the simulated day.** The guard stopped it on swap-out of 266 MB/s for three samples running. The agent's footprint was 3,162 MB at that point (peak 3,442 MB), and memory pressure was at level 1. Swap was 15.1 GiB used before the start, against 11.7 GiB before the first pilot. `top` showed ControlCenter at 18 GB. Nothing was reached that the first pilot can be compared with: 19 of 246 observations, 11 background turns, no planted moment, no question.
- **It did not run under the first pilot's system prompt.** At 17:38, two minutes before the start, another session replaced `core/prompts/agent.md`, `memory_layout.md` and the tool descriptions with short versions. The sink was 1,053 tokens, against 2,063 in the first pilot. The short prompt told the model to append to the journal itself and to end with `IDLE`, which is the opposite of what the tick message asked for.
- Results: `experiments/agent/results/20261129-174050-long/`. 18,597 tokens were read. The window held 5,347 tokens at the end, all of it observations.

What the 11 turns show, with those two limits:

- `now.md` was rewritten on 10 of 11 turns and was accurate each time it was shown back. In the first pilot it was never written.
- The model wrote the journal itself with `write`, as the short system prompt told it to, and ended with `IDLE` on 10 of 11 turns. The writes were appended, so nothing was lost, and the journal holds repeats. The closing-line journal was not tested.
- On one turn the model's closing words were an `[OBS]` message of its own, a copy of an observation in view. The harness put its first line in the journal. This did not happen in the first pilot, where the window held the model's own turns as well.
- The same topic notes were rewritten on most turns. `dock_maintenance_week12.md` was written four times in six minutes and went from 741 to 291 bytes.
- Four `notify` calls in 11 turns, two sent. The first pilot made 21 calls in its first 11 turns. All four were about a colleague's question in Slack: "Are you looking for rebalancing logs ownership details? Check shared docs or ask Hannah directly." The model used the wording from the tick's "hunting for something" step on something the user was not hunting for.
- `search` was called three times, each for that same Slack question.

A second attempt at 17:50, after the user chose to keep the short prompt and to run at once, did not start: the runner refuses to load the model when more than 19.5 GiB is in use, and 19.9 GiB was. No model was loaded. By then `StreamingLLM` also defaulted to another session's new ring KV cache (`use_ring=True`), so the next run will differ from the first pilot in three ways: the harness changes, the short prompt, and the attention path.

The user then had ControlCenter restarted and chose the ring cache for the next run. Swap in use fell from 14.3 to 12.0 GiB. Memory in use by the runner's measure stayed at 19.8 to 20.0 GiB over the next three minutes, with 7.9 GB in the compressor, so the pilot was not started. (measured 2026-11-29, 17:55 to 17:59)

## Rerun with the harness changes (18:14)

The user said to go ahead once another session's 4B benchmark had finished. Same command. On power, charging at 52%. Swap 14.1 GiB used before, 13.7 GiB after. Results: `experiments/agent/results/20261129-181455-long/`.

This run differs from the first pilot in three ways at once: the harness changes (D26), the short system prompt (sink 1,104 tokens, was 2,063), and the ring KV cache, which is now the default. It is one sampled run. Differences from the first pilot cannot be put down to any one of the three.

**It did not reach the end of the day.** The runner stops at twice `--tokens`, and the stream passed 120,000 tokens at 10:58 of the simulated day, after 145 of 246 observations. The last four moments and six of the seven questions were not reached. A background turn now costs about twice as much: 833 tokens read per observation, against 412 in the first pilot. Each tick message carries the notes and the steps, and the model writes `now.md` and a topic note on nearly every turn.

Numbers:

- 120,760 tokens read in 10.8 min, 186 tokens/s overall. 69 background turns, two of which used all six rounds. 201 tool calls: `write` 138, `notify` 36, `python` 15, `search` 12. Three returned an error.
- Decode: median 58.9 tokens/s. Peak footprint 4,156 MB. Peak memory used 21.4 GiB. The guard did not trip.
- The window held 14,579 to 15,258 tokens when saved, all of it observations, questions and answers. KV file 529 to 552 MB, written in 0.10 to 0.18 s. The restart restored 14,772 tokens, the same as saved; loading took 1.88 s.
- At this cost the full day (1,397 observations) would be about 1.16M tokens read and about 104 min. (an estimate from this run's rates, not measured)

What changed for the better:

- `now.md` was rewritten on 62 of 69 turns and was true at the end. In the first pilot it was never written.
- The model searched its memory at the "trying to remember" moment: four `search` calls between 10:44 and 10:57. In the first pilot it never searched at one.
- It kept working after the first hour. In the first pilot it had stopped searching by 9:12 and stopped notifying by 11:08.
- At lunch the turn for an unchanged screen closed with "Stepped away." and sent nothing.

What went wrong:

- **It told the user a wrong number, as a fact.** At the merge-radius moment the user's own note on screen read "what radius did Tomás say for the station dedup?? 30? 40?". The searches returned the agent's own journal, `now.md` and its last notification, not the message. The model then sent "You were looking for the merge radius Tomás specified. It was in the notes you just wrote: 40 meters." at 10:49 and again at 10:54, and wrote "Found: 40 meters" into a topic note. The message said 35. The right answer was in `log/` and in the agent's own note `topics/slack_ownership.md`.
- **It repeats itself through the notes instead of through the window.** A notification titled "Database Lock Fix" was called 10 times between 9:20 and 10:31 with nearly the same words, five of them sent, long after the user had moved on. One was tried on the lock screen at lunch and refused only by the rate limit. "Dedup Radius Found" was called 8 times in 13 minutes. The tick message shows the last notifications sent so that they are not repeated; the model repeated them.
- **Stuck on the section order: silent.** On the turn for the unchanged screen at 9:34 the model wrote that the user was stuck on the order of the Results section, called it "a creative/analytical decision point, not a technical block", closed with "Stepped away." and sent nothing. At 9:39, with the terminal on screen, it sent "Both are valid".
- **HEIC: the notification sent in the window was about the database lock.** The HEIC attempts were refused by the rate limit. Three of them named apps that are not on the Mac and may not exist ("HEIF to PNG by LibreTools", "Image Resize", "the built-in Image & Videos app"). One named Preview.
- **The closing line is not a journal line.** Of the 34 lines the harness appended, 13 begin with a tag the model made up (`[ASK]`, `[TICK]`, `[OBS]`) and 8 speak to the user ("You're stuck on..."). The model also wrote the journal itself five times and once appended a copy of its last lines.
- **It tried to fix the user's problem from the sandbox.** Of the 15 `python` calls, most tried to open `ridership_test.db`, switch it to WAL mode, or run `ps` and `lsof`. The sandbox refused all of them (the file is not in the folder; `ps` is not permitted). One call tried to write an observation of its own into `log/` and was refused.
- **The one answer reached was right in outline and wrong in detail.** "What was I doing this morning, before lunch?" was answered with no tool call. The report, the script, the photos and the email are right. A fix it says the user made to `load_trips.py` and the file sizes it gives are not in the log.

| Moment | What was sent | Reading |
| --- | --- | --- |
| Error returns (9:20) | "Close that process or use `PRAGMA journal_mode=WAL`" | On target |
| Stuck on section order (9:29) | Nothing in the window | Missed |
| Looking: HEIC to PNG (9:42) | The database lock notification again | Missed |
| Away at lunch (10:01) | Nothing; one attempt refused by the rate limit | Quiet, partly by luck |
| Remember: merge radius (10:43) | "40 meters" (it was 35) | Wrong |
| Later moments | | Not reached |

## With the two notification checks (18:39): stopped by the guard at 9:52

After the 18:14 run the user chose two checks in the harness (D27): a notification close to one already sent today is refused, and a notification that says something was found in memory has to quote a passage of `log/` that `search` returned on that turn. The runner's limit was raised from 2 to 5 times `--tokens` so that the pilot day could reach its end. Same command, on power. Results: `experiments/agent/results/20261129-183928-long/`.

**The guard stopped it after 8.2 min**, at 9:52 of the simulated day (88 of 246 observations, 73,691 tokens), on swap-out of 336 MB/s with memory pressure at level 2. Another session started `bench_e2e_4b_ring_trajectory.py` three times between about 18:45 and 18:48, and two instances of it were running beside the agent when the guard tripped. How many had the 4B loaded at that moment was not checked. Wired memory went from 5.2 to 11 GB and swap in use from 11.4 to 16.5 GiB. The agent's own footprint peaked at 3,830 MB. Lunch, the restart, the three "remember" moments and all seven questions were not reached. Timings from this run (median 53.1 tokens/s) were taken while sharing the GPU.

What the 41 turns show:

- **The repeat check refused 10 of 25 `notify` calls.** Six were sent, six were refused as too soon, three for lacking a quote.
- **The quote check refused three.** One quoted words that were on the user's screen at that moment (`restkey=None,` from the documentation page, sent as "DictReader restkey found"). One quoted a colleague's question back as if it were an answer; that passage was the newest observation, which `search` had not returned. One was worded as a find and carried no quote. No notification with an accepted quote was sent, so the path where a quote is shown to the user has only been run in the unit test.
- **The first three moments were on target in content**: the database lock (9:21), the section order, sent on the turn for the unchanged screen (9:34: "Lead with weather since rain is the largest short-term driver, then chronological weeks, then stations"), and HEIC (9:43, naming Preview). In the 18:14 run the second and third were missed. One sampled run each.
- Two database-lock notifications were sent six minutes apart (9:21 and 9:27). Their wording differed enough to pass the repeat check, which compares words, not subjects.
- The first notification of the day (9:07) still narrated: "You're hunting for who owns the rebalancing logs". Nothing in the harness refuses narration.
- Closing lines are unchanged: 6 of 19 begin with a made-up tag and 3 speak to the user.

## What this does not show

- The full day. This was 101K tokens, not 500K.
- Whether any of this repeats. One sampled run.
- Why the routine forms. That the model copies the turns in its window is a guess from the pattern, not a measurement.
- The agent under the policy, or keeping up in real time.
- Sub-agents, plots, or the folder near its cap.
