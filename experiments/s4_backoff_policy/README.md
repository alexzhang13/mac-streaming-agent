# §4 Backoff policy (Figures 2 and 4, Tables 3 and 5)

The agent runs next to four foreground programs (GPU renderer, memory-bound app, compile, UI thread) under ten configurations, 5 repetitions (factorial), and through one scripted user session, 3 repetitions (session).

```bash
./run.sh                 # ~7 h on AC power, other apps closed
uv run python plot.py    # results/ -> fig_s4_harm.pdf, fig_s4_timeline.pdf, tab_s4_ablation.tex, tab_s4_full.tex
```

![harm](fig_s4_harm.png)
![timeline](fig_s4_timeline.png)

| Agent | Late frames/s | BW lost % | Build % | Notes/min idle | Extra W idle | Die °C idle | Switches/min | Pause s |
|---|---|---|---|---|---|---|---|---|
| No agent | 0.0 | 0 | 0 | 0 | 0 | 55 | | |
| Unthrottled | +59.0 | +21 | +36 | 88 | +39 | 95 | | |
| Oracle pause | 0.0 | +1 | +8 | 87 | +34 | 88 | | |
| TinyJarvis (ours) | +0.3 | +1 | +4 | 27 | +13 | 75 | 3.6 | 1.4 |
| No per-app GPU time | +13.0 | +1 | +5 | 25 | +12 | 75 | 7.9 | 0.8 |
| No heat rule | +0.4 | +1 | +7 | 70 | +30 | 87 | 1.5 | 1.2 |
| No slow recovery | +0.4 | +1 | +6 | 38 | +17 | 77 | 16.2 | 0.9 |
