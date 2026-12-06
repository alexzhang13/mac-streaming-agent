# Five-minute Opening Night policy comparison

Status: prepared protocol and source audit, **not executed** (2026-12-03).
The user requested preparation only. Do not launch the demo, model, probes, workload,
or benchmark from this document without a later instruction to run it.

## Continuous-work requirement (user clarification, 2026-12-03)

TinyJarvis is expected to keep processing available information even on a quiet/static
screen. The initial benchmark should observe that existing background work directly;
an absence of scene changes must not be treated as an absence of work opportunities.
Synthetic foreground load is not a prerequisite for comparing the policy's cost and
benefit. It remains an optional later contention experiment.

Source inspection: chatty `work()` revisits captured evidence on unchanged screens once
at least max(5 seconds, notify_interval_s) has elapsed since the last turn start. This
is repeated reasoning, not uninterrupted decoding, and it can return IDLE without a
notification. Policy off pins S0; policy on allows S1 (20% target duty), S2/S3 (zero-duty
pause) and S4 (unload). Even a quiet Mac targets S1 on battery or a fanless machine.
Therefore measure the actual work and pause intervals in the ordinary demo first.
A quiet, plugged-in, cool Mac may still legitimately keep both arms at S0.

Add an activity timeline separating capturing, ingesting, reasoning, policy pacing,
policy pause/unloaded, waiting for the next scheduled turn, exhausted-evidence IDLE,
locked-screen suppression and capture/model failures. Label gaps by observed cause;
policy recommendation alone is insufficient. Plot completed reasoning turns/minute,
wall-time token throughput and capture/ingestion coverage alongside resource use.
Do not equate a silent notification channel with an inactive agent, or reduced work
with efficiency. If an unchanged screen stops being reconsidered with policy off,
that is a harness behavior to expose, not a successful policy saving.

## First comparison

Two sequential arms, each with **300 seconds of active demo time after model readiness**:

| Setting | Policy on | Policy off |
|---|---|---|
| Resource policy enforcement | enabled | disabled; running strategy pinned to S0 |
| Model | cached Qwen3.5-4B MLX 4-bit | identical snapshot |
| Context ceiling | 4,096 tokens | 4,096 tokens |
| Notifications | chatty, no_backoff=true, 5 s target | identical |
| Seed | 42 | 42 |
| Tools | same configuration, REPL disabled | identical |
| Memory, index, KV and output directory | fresh, isolated | fresh, isolated |
| Demo | native Opening Night workspace, fixed window size/visibility | identical |
| Initial capture configuration | same | same |

Policy-driven sensing, pacing, trim, pause and unload/reload remain enabled in the
policy arm: these are the treatment, and their loss of capture coverage must be reported.
No prompt refinement, manual questions, boost, context reset, reference suggestions or
document edits during either arm. Keep power source, other apps, HUD configuration,
and visible workspace geometry constant. Record versions and settings, rather than
assuming the shared working tree stays unchanged.

Use all 25 current scenes, index 0 at t=0 and index i at t=12*i seconds; final scene
at t=288, finish at t=300. Derive and save the schedule from the frozen scene list;
reject a changed scene count/hash rather than silently running a different replay.
Scene release is independent of capture speed. Save scheduled release and actual server
release times separately. A missed source is a coverage result, not a reason to delay
one arm's timeline. No artificial memory pressure.

Workload choice is pending the user's preference: **demo only first** or a separately
specified, identical CPU/GPU schedule. The first pair is a descriptive pilot. A quiet
demo may never require backoff, and similar curves would then be inconclusive about
contention handling. Added work should be a separate experiment, not silently inserted.

Keep startup/load telemetry but mark it separately from the 300-second comparison.
Prevent capture/ingestion during load from giving one arm an earlier view of sources;
reset source state and clear any pre-start capture queue at the shared start barrier.
Recheck memory and wait for comparable thermal/load conditions between arms. Record
initial and final state, including the swap baseline; cooldown does not reset swap.
Use one model process at a time. For a follow-up, reverse arm order to assess order effects.

## Saved measurements and figures

External sampling at 1 Hz continues through load, pause, unload and exit. Preserve raw
records and missing values. Agent counters need their own source timestamps and age;
do not redraw a stale runtime record as fresh work. Policy-state durations are elapsed
time weighted, not counts of irregular tick samples.

| Figure | Time-aligned traces | What it answers |
|---|---|---|
| Resource use | whole-Mac/CPU/GPU/memory-system W; CPU/GPU activity; agent CPU | Does policy reduce load, and when? |
| Memory | agent physical footprint and tree RSS separately; MLX active/cache; context/KV; host headroom/compressed memory; swap growth and rates | Does it contain memory, and what gets trimmed? |
| Thermal | die temperature, fans, power source | Does it reduce heat/fan activity? |
| Policy actions | recommended vs running strategy, actual duty, trim/unload/reload events and reasons | What action caused each change? |
| Agent progress | cumulative generated tokens and tokens per wall second, active-generation rate separately, completed turns, capture/ingestion age and queue/drops | How much speed and coverage does backing off cost? |
| User-visible behavior | source release/capture/ingest/notification times; verbatim sent messages; visible frame intervals | Does slower work still arrive usefully, and does the UI remain smooth? |

Always plot both arms on shared axes with the same units and source-release markers.
Show time-window token rates plus cumulative progress: the HUD's latest token latency
is not end-to-end throughput. Existing `main_decode_s` surrounds `respond()` and includes
pacing, so label it accurately; do not call it pure GPU kernel time. Check accounting
for interrupted generations before treating token totals as complete.

Report whole-system energy over equal completed windows, mean/peak power, footprint,
swap growth, capture coverage, generated tokens/300 s, notification latency and rate,
and time in each running strategy. Power is not model-only watts. Memory counters
overlap and must not be summed. Report stops and partial durations prominently; do not
compare a shorter failed run's energy to a full run as an efficiency win.

Save every notification body, timestamp and evidence in `notifications.jsonl` and an
inspection table. Review usefulness, factual support, novelty and lateness separately
from notification count. A lower emission rate can reflect fewer useful opportunities,
missed captures, policy delay or improved selectivity; it is not a quality score.

Visible WebKit requestAnimationFrame intervals are a frame-cadence proxy, not input
latency. Missing/hidden probe windows are excluded and reported. Demo-only resource
graphs cannot prove foreground slowdown improved. A later no-agent baseline and
fixed-work foreground benchmark can quantify that, with the same task demand and
deadline-miss/completion accounting. Neither is added to the initial two-arm request.

## Reuse and changes required before execution

Source inspection on 2026-12-03 found:

- `profile.py` already supervises sequential arms, waits for model-ready, isolates state,
  exports external telemetry, saves runtime snapshots and enforces guards. Reuse it.
- It always starts `load_worker.py`: add an explicit demo-only path which never imports
  or starts that worker. Simply changing `--duration 300` does not make this protocol.
- It caps scene releases at index 7 and advances every 25 s. Replace this with the
  frozen 25-scene/12-second schedule and a model-ready/capture start barrier.
- Existing report plots eight resource channels and hardcodes 40/75/110/145 s load
  boundaries. Read the arm manifest/timeline instead and add progress, policy, capture
  and UI traces. Include complete/failed/stopped status and exposure duration.
- Runtime snapshots are written after `tick()`, while generations can block between
  ticks. Preserve record age, flush final counters and action events, and check token
  accounting rather than relying on the last HUD TPS number.
- Save the full experiment manifest: machine/macOS, model revision/quantization,
  effective agent options, prompt and runtime/sensor/policy/scenario hashes, exact
  commands, UI/server/window configuration, seeds, start/finish times and guards.
  Hashing only `loop.py` is insufficient. Freeze dependencies as well as prompts.
- Reject reused output directories and stale ready/runtime files; validate server and
  workspace match the intended run before changing anything. The native app's Next
  Scene menu is hardcoded to port 8765, whereas the profiler defaults to 8877: use one
  explicit endpoint consistently. Do not reuse or restart the currently open demo.
- Strengthen overlap detection beyond the current python/python3 command-name filter
  (it can miss Python.app and other known runners). Guard owned process groups/helpers,
  verify shutdown, and mark crashes/API failures/signals incomplete with a saved reason.
- Enable and attribute existing `profile-probe.js` using `/workspace?profile=1`; persist
  arm-tagged probe data in that arm's artifacts, outside the agent-visible workspace.
- Do not compare `scripts/run-adaptive.sh` with `scripts/run-full-blast.sh` directly:
  full-blast additionally changes notification backoff and capture/OCR behavior. The
  profiler's identical no_backoff/chatty settings are the better starting point.

Keep the existing 4-bit guards as the starting ceiling: normal memory pressure and
at least 4.5 GiB headroom before load, 3 GiB process-footprint/tree-RSS stop, <1 GiB
headroom stop, warning pressure stop, 0.75 GiB swap growth or sustained >25 MiB/s
swap-out stop, 84 C die stop and startup/wall deadlines. Audit actual units and
machine-RAM-derived limits during implementation; do not relax guards to complete an arm.
External safety guards apply equally with policy on or off. Refused starts are recorded.

## Evidence available now

No five-minute on/off result exists here. The prior no-model baseline stopped at
117.3158 s with host memory warning; its partial graph and raw data are at
`results/20261203/policy/`. No adaptive/full model arms completed in that experiment.
An already-open OpeningNight process was observed during this read-only audit; no
matching core.agent/model_policy benchmark process appeared in the process snapshot.
This is a point-in-time observation, not a lock against another task starting later.

No benchmark, model, test suite, sensor sampling session or demo server was launched
to prepare this plan. The changes above remain implementation work before any run.
