# Pressure axes

The study assumes a StreamingLLM agent is already loaded at 9B or 14B, and other programs then open. This runner does not load a model. The swap file on this machine is already near full, and a previous 4B load reached about 14 GB.

It records the four axes we can read without root, then tries the immediate actions that stay under 8 MB:

- counters with no canary, then the same window with a 1 MB canary, to see if the canary is itself the traffic
- drop an 8 MB dirty buffer by `free`, by `free` plus `malloc_zone_pressure_relief`, and by `munmap`
- two hash threads for one second at background, utility, and user-interactive QoS
- one 8 MB copy, cut off after about a third of a second

The run stops itself if pressure leaves Normal, compression exceeds 200 MB/s, the swap file grows by 64 MB, this process passes 400 MB, or 40 seconds elapse.

```sh
uv run python experiments/pressure/run.py
```

`mlx_knobs.py` times `clear_cache`, a 256-token KV eviction, and the memory limit, still with no weights. `plot_actions.py` writes `results/actions.svg`.

The notes for the study are in `wiki/design/pressure-response.md`.
