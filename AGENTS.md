# AGENTS.md

TinyJarvis: an always-on, fully local agent for Apple Silicon Macs that runs on spare compute. Python 3.14+ under uv, MLX.

## Rules

- No interference: never trade the user's foreground responsiveness for agent quality.
- Fully private: no cloud APIs, telemetry or remote logging in `tinyjarvis/`.
- Do not load a model, grow a long context or start a second copy without asking; stop any process past a few GB.
- Keep code minimal: no comments beyond a one-line module docstring, no unused code.

## Commands

```bash
uv sync && uv run pytest -q       # tests use a tiny random model
./run.sh                          # demo: agent in debug mode with the HUD
./run_all_experiments.sh [--plots]    # reproduce the paper
```

## Index

| Path | What |
|---|---|
| `tinyjarvis/__main__.py` | CLI (`python -m tinyjarvis`), defined in `agent/__main__.py` |
| `tinyjarvis/agent/` | main loop (`loop.py`), tools, screen capture worker, notification grounding |
| `tinyjarvis/harness/` | StreamingLLM ring cache (`streaming.py`), Metal decode kernels (`ring_attention.py`), ring prefill, speculative decoding |
| `tinyjarvis/env/` | screen sensing: window list, privacy gate, AX text, OCR fallback (`native/MacObserver`, Swift), app scrapers, dedup |
| `tinyjarvis/monitor/` | IOKit/SMC sensors, per-process GPU time |
| `tinyjarvis/control/` | backoff policy and strategies S0-S4 |
| `tinyjarvis/memory/` | memory folder and full-text index |
| `tinyjarvis/sandbox/` | sandboxed Python tool |
| `tinyjarvis/runtime/` | model loading |
| `tinyjarvis/prompts/` | system and tick prompts |
| `tinyjarvis/hud/` | Swift HUD (debug panel, notifications) |
| `benchmark/fetch_data.py` | downloads EMemBench, ProAgentBench, OOLONG, MT-Eval, MemoryAgentBench, τ²-bench |
| `benchmark/long_horizon/` | `run_suite.py` (one benchmark x one agent), `profile_context.py` (decode sweep), τ² server |
| `benchmark/systems/` | `run.py` (factorial, session campaigns), `bgagent.py`, `fg.py` (foreground programs), `mon.py`, analysis |
| `experiments/<section>/` | `run.sh` -> `raw/` -> `summarize.py` -> `results/` -> `plot.py` -> tables and figures |
| `tests/` | unit tests |
