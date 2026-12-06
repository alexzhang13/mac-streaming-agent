# Opening Night

A fully local film-festival production desktop for demonstrating memory, corrections,
proactive help and writing a handover. No dependencies beyond the project's environment;
no cloud calls, downloads, external assets or model loading from the browser.

## See the walkthrough (no model)

From the repository root:

```sh
.venv/bin/python -m experiments.opening_night.server --port 8765
```

For the native source platform (no Chrome), run in a second terminal:

```sh
.venv/bin/python -m experiments.opening_night.native_platform
```

This builds a small AppKit/WebKit app using Apple's installed Swift compiler. Its
**Scenario → Next Scene** menu advances the sources (⌘N). TinyJarvis is a separate
application and observes only this window. Its native HUD is enabled using
`--native-hud` on the guarded runner below.

The optional browser control room remains available for reference/testing only.
Open http://127.0.0.1:8765 and click **Play walkthrough**. The eight scenes take about
42 seconds. **Next scene** allows manual pacing. The simulated applications are staged
source surfaces, rather than fully functional email/chat applications. The Event plan
fields are editable and saved locally. At the final scene the four fields are checked.
Change $340 back to $250 to see the score fall.

Reference mode uses deterministic rules, writes real memory files, then clears its
in-memory context and searches/reads those files. Its 4/4 result validates the demo
workflow, not model intelligence. All reference suggestions are labelled. No model
usage is invented. Restart makes a fresh reference memory directory.

**Save report** writes JSON and a standalone `report.html` into the printed run directory.
The HTML can be opened offline after Ctrl-C stops the server. Run data stays on disk.

## Real agent (each model run requires specific approval)

Start a server with a fresh, explicit run directory, then open `/workspace` in its own
browser **window**. Supply that native window ID to the approved runner. The agent must
capture the workspace window, not the control room; this prevents reading its own
notifications and the private scoring fields.

```sh
.venv/bin/python -m experiments.opening_night.server --port 8765 --run-dir experiments/opening_night/results/new-run
# Only after approval for this specific cached-model run:
.venv/bin/python -m experiments.opening_night.guarded_test --run-dir experiments/opening_night/results/new-run --window-id WINDOW_ID --native-hud
```

The supervisor refuses reused model-attempt directories and overlapping known agent
commands. It requests the cached Qwen3.5-4B MLX 4-bit model offline, a 4096-token context,
a nominal 90-second run, and kills at 4 GiB physical footprint or 95 seconds. It refuses
less than 4.5 GiB host headroom or non-normal memory pressure and also stops at less than 0.5 GiB headroom, pressure >=4,
or swap-out above 10 MB/s. These are conservative stop conditions, not guarantees that
foreground performance is unaffected. Do not run other model processes alongside it.

Real mode does not fill the document or insert scripted suggestions. Context reset and
questions use the isolated agent's actual file protocol. Disabled controls indicate
there is no fresh running agent. The runner advances sources on a fixed timeline and
requests reset/retrieval; final document score and model-answer quality are separate.
A useful follow-up is capture-acknowledged pacing rather than fixed deadlines.

## Evidence and limits

`results/demo/guard-result.json` records the approved 2026-12-03 attempt: stopped by the
host-memory guard after 3.32 seconds, peak sampled process footprint 2771.5 MiB. It
produced no agent turns and establishes no real-model recall result. A second, separately approved native-HUD attempt is in `results/native-20261203`: stopped after 3.50 seconds at 2513.2 MiB sampled footprint, with a 560.3 MB/s host swap-out sample. Both attempts stopped before agent turns. No further model was loaded. `report.html` combines this clearly labelled stopped startup with the
reference workflow evidence. See the wiki experiment page for machine and commands.

Actual HUD samples expose context occupancy, generated tokens, CPU, capture age/queue,
process footprint and whole-Mac watts when available. Whole-Mac watts are not model-only
power; memory components overlap. Startup footprint is sampled independently by the
supervisor, so a startup failure still has a graph. Missing metrics remain blank.
There is no endurance/eviction result or causal memory ablation from this short demo.

## Checks

```sh
.venv/bin/pytest -q tests/test_opening_night.py tests/test_hud_usage.py
node --check experiments/opening_night/app.js
```

The tests cover source release isolation, changing facts, real reference retrieval
after reset, unknown-answer abstention, stale draft rejection, real-agent mailbox
controls, honest stopped-run reporting and avoiding duplicate stale HUD samples.
