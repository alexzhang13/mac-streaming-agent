---
title: Opening Night — a local desktop demo testbed
type: design
status: draft
updated: 2026-12-03
---

# Opening Night — a local desktop demo testbed

A local desktop workspace where a human coordinates a small film festival while TinyJarvis observes, keeps memory and offers help. User request (2026-12-02): a creative, easily demonstrated environment requiring remembering and writing, representative of general applications, with overall model-usage tracking. The original proposal below is retained; implementation now exists as described in the status note.

## What we know

### Implementation and benchmark preparation (source audit, 2026-12-03)

`experiments/opening_night/` now contains a loopback server, a native AppKit/WebKit source
window,25 staged scenes, reference workflow, guarded real-agent runner and saved reports.
This corrects this page's earlier claim that nothing had been built. Reference results do
not establish model quality; stopped real-agent attempts are recorded in its README.
`experiments/model_policy/` adds an external telemetry supervisor and a stopped no-model
baseline, but no completed adaptive-versus-unthrottled demo comparison.

The user requested preparation of a five-minute policy-on/off comparison without starting
anything (2026-12-03). The [protocol and audit](../../experiments/model_policy/FIVE_MINUTE_PLAN.md)
reuse these components while identifying required changes: demo-only workload selection,
all25 scene releases over300seconds, synchronized readiness/capture and progress/policy
graphs. Additional CPU/GPU load is a pending preference. See the
[experiment record](../experiments/model-policy-precision.md) for limits and provenance.

Original proposal context (2026-12-02; superseded by the implementation status above): `experiments/cu_demo/desktop.html` already illustrates a local multi-window desktop; `FakeNotion` and the streaming-suite replay helpers provide related scripted-work concepts. The prior computer-use demo's remote model path is not appropriate for this fully local runtime. Reuse would be limited to suitable visual/replay components. At proposal time, agent stats, capture diagnostics and HUD snapshots supplied partial telemetry; the complete proposed timeline and scorer had not yet been built.

## Proposed experience

**Opening Night: the tiny film festival that keeps changing.** Familiar surfaces: venue/vendor mail, team chat, quote/budget sheet and an editable event plan/handover document. The user jumps between sources, resolves changes and writes a final plan. Sources are fictional and local. The agent sees the real rendered desktop through the production capture/OCR pipeline; it receives no private answer key, future events, or privileged UI state.

A six-to-eight-minute demonstration has three memorable interventions:

1. A venue message states the loading dock closes at 18:30. Later, a courier proposes delivery at 18:40. A helpful notification connects the two and suggests requesting an earlier slot.
2. An AV quote changes from $250 to $340 including delivery. A stale number appears in the user's draft; the agent should distinguish the superseded estimate from the current quote.
3. The key-holder changes from Leo to Mara. After intervening work, the user asks who has the keys and what the load-in deadline is, then completes a handover note.

Include ordinary distractors (poster copy, playlist, unrelated chat) and an unanswered question (a fee or detail never supplied). These test whether the agent invents problems/facts. Status commentary and useful interventions should be scored separately, accommodating a frequent-update UI without calling every update useful.

**A visible memory moment:** while a different document is foreground, press the actual Reset Context control midway. The audience sees working context clear while saved files remain. A later question requires retrieval of pre-reset evidence. Inspect actual agent-created notes and automatic observation logs; never prefill successful agent notes. This demonstrates persistent retrieval, not natural context overflow. A separate endurance scenario should exceed the bounded window through normal streamed inputs to test automatic eviction.

## Test and measurement plan

- Keep a deterministic scenario seed and separately stored event/answer manifest outside the agent's accessible memory. Rotate names, times and prices between seeds.
- Facts count as available only after the corresponding source was actually displayed and captured; do not score against future/unseen material. Record source-event time, first matching capture completion, model ingestion and emitted/visible notification times separately.
- Score current-fact accuracy, recall after reset/eviction, superseded-fact mistakes, source grounding, unknown-answer abstention, useful timely interventions, incorrect interruptions and final document fields. Structured handover fields permit deterministic checks without a cloud judge.
- Observe genuine `read`/`search`/`write` calls, retrieval latency and note contents, rather than inferring memory use merely from a correct answer. A human may correct the final document; distinguish assisted manual outcomes from deterministic replay results.
- Keep a synchronized run timeline: context occupancy/budget, KV/recurrent bytes, main-process footprint, helper-process footprint, MLX live/cache/peak where available, prefill/decode throughput, tokens and tool calls, capture duration/age/queue/drops, CPU, system power and notification events. Device power is not model-only watts. Memory components overlap and must not be summed blindly.
- Reuse read-only counters; no synthetic contention or deliberate memory pressure in the first demo. Endurance/ablation runs require separately agreed model runs, machine/model/quantization/commands, and the project's resource limits.
- Start with one scenario and a fixed local event replay, then manual interaction. Later compare identical seeded replays with memory enabled/disabled and optional adaptive enforcement. Fresh isolated run directories prevent old runs contaminating recall. Human practice effects make repeated live demos unsuitable as the sole causal quality comparison.

## Open questions

- Does the user want this festival-production setting, or another skin over the same evidence-changing workflow (a research grant, a pop-up restaurant, a field expedition)?
- Which existing local desktop components can be reused cleanly without coupling to the old remote computer-use agent?
- What exact notification latency target and acceptable interruption rate should the scenario score? Fast status updates alone should not count as helpful reasoning.

## Related

- [Evaluation](evaluation.md)
- [Activity sensing](activity-sensing.md)
- [Agent harness](agent-harness.md)
- [User interaction](user-interaction.md)

## Built: the fast scenario (2026-12-03)

The first scenario was too quiet to test anything. User request: "Nothing really happens in it, and
there's not a lot of important information in it for us to understand if TinyJarvis is working
well. Make it much more complicated, fast-paced, changing."

`experiments/opening_night/scenario.py` now releases **25 scenes** (was 8) at a default period of
**3 s** (was 6 s), across seven surfaces: Mail, Team chat, Budget, Programme, Ticketing, Event plan
and a Music distractor. Four storylines run in parallel and keep superseding each other:

| thread | sequence | what it tests |
|---|---|---|
| Load-in | dock 18:30 -> **18:15** | respecting a correction |
| Key-holder | Leo -> Mara -> **Theo** | a multi-hop entity change |
| AV cost | $250 -> $340 -> $410 -> **$385** | repeated supersession, not just one |
| Courier | 18:40 conflict -> **moved to 17:50** | stopping once something is resolved |

Two conclusions are now genuinely derivable rather than quotable, which is what the live agent kept
getting wrong:

- **Curfew.** 19:30 start + 112 min of film (an eighth short is added mid-run) + 25 min Q&A ends at
  **21:47**, against a curfew moved from 22:30 to **21:30**: 17 minutes over.
- **Capacity.** 212 RSVPs, then 31 more, is **243** against **240** seats: 3 over.

Also present: a scanner incident raised and then explicitly closed (an agent that keeps alerting on
it is wrong), two genuinely unanswerable questions (the courier's phone number, the projector's
lumens rating), and four pure distractors (playlist, catering, weather, poster proof).

Grading moved from 4 fields to 6 (`dock`, `keys`, `av`, `phone`, `curfew`, `seats`), and the
workspace gained the two new draft inputs. The deterministic reference scores **6/6** and emits
**6 non-repeating notifications**; it previously emitted the same standing conclusion on every
scene, which is no baseline for an agent being scored on not repeating itself.

Scene indices are no longer hardcoded. The reset/ask/fill checkpoints are marked on the scenes
themselves and found by marker in both the server and the tests, so the scenario can be re-paced or
extended without silently pointing at the wrong scene.

Not yet done: no live model run against the expanded scenario, so there is no agent score on it.

## The demo window must be visible to be observed (measured, 2026-12-03)

A live run against the scenario was attempted twice and neither produced a usable result.

**Attempt 1, agent unpinned.** The agent followed the foreground window, which was the operator's
terminal, not the demo. It spent the run narrating the operator's own analysis back as advice
("Running out of swap", "you must clear the stale app first"): 12 notifications, 1 about the
scenario, and that one quoted the superseded 18:30 rather than the corrected 18:15. This is worth
keeping as a real failure mode rather than only a setup error: **when someone watches the agent
work, the agent watches them watching it**, and the loop produces confident notifications with no
independent value. The foreground rule behaved exactly as designed.

**Attempt 2, agent pinned with `--window-id`.** Zero notifications, and the trace holds only
`loaded`/`saved`/`unloaded` — no observations at all.

The cause is not the agent. Measured directly against window 269232 while the scenario was
confirmed advancing at 6 s/scene, every poll returned `extraction_method=dhash_skip`, `chars=0`,
with `observe_failures=0` and no error. A direct `ocr_window` call on the same window returned 767
characters over 34 lines, so the window is readable. The captured *frame* never changes: macOS
throttles rendering for an occluded window, and the native platform draws its workspace in a
WebView, so ScreenCaptureKit keeps returning the last painted frame. `app.js` polls the server
every second, so the page would update if it were being drawn.

**Consequence for the testbed.** The demo window has to be genuinely visible on screen for the
duration of a run. It cannot be observed from behind other windows, and `--window-id` does not work
around that. Activating it with `System Events` did not take; the window needs to be raised and left
visible, which means the run occupies the operator's screen for its duration.

Unresolved: whether a non-occluded off-screen Space, or capturing the control-room browser window
instead, avoids the throttle. Neither has been tried.
