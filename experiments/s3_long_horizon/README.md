# §3 Long-horizon benchmarks (Table 1, Appendix A)

Five agents on six benchmarks, Qwen3.5-4B 4-bit on an M5 MacBook Pro (32 GB).

```bash
./run.sh                 # every cell; skips cells already in raw/
uv run python plot.py    # results/ -> tab_s3_harness.tex, numbers.json
```

| Agent | EMem | ProAgent | OOLONG | MT-Eval | MAB | τ² | GiB | tok/s |
|---|---|---|---|---|---|---|---|---|
| Full context (ReAct) | 67.0 | 69.7 | 27.6 | 84.2 | 71.3 | 44.0 | 12.4 | 15 |
| + search + code | 78.1 | 58.5 | 33.6 | 81.1 | 68.3 | 40.0 | 12.5 | 15 |
| StreamingLLM(16K) | 35.4 | 72.7 | 34.3 | 76.6 | 53.8 | 26.0 | 3.9 | 40 |
| + search | 52.3 | 69.8 | 27.9 | 68.7 | 51.6 | 44.0 | 3.8 | 40 |
| + search + code (ours) | 76.8 | 55.5 | 23.1 | 67.1 | 54.4 | 28.0 | 3.8 | 40 |

Text numbers (`numbers.json`): ReAct hits the 12 GiB guard at 232K tokens on ProAgentBench; EMem counting is 7% with search and 71% with code; ours says "interrupt" on 26% of ProAgentBench checkpoints.
