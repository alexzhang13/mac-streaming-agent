# MLX knobs, no weights

Stopped: completed

Memory limit before: 24.5 GB. Set to 128 MB for this process.
Wired limit came back as 0 when set to 0.

Dropping the array took 13.06 ms. clear_cache took 0.12 ms.
Unload (del, gc, clear_cache) took 9.19 ms.
Over-limit attempt: 16 MB allocation succeeded while the limit was 8 MB

| Phase | Footprint MB | Active MB | Cache MB | Pressure |
| --- | --- | --- | --- | --- |
| baseline | 11.5 | — | — | 1 |
| imported | 70.3 | 0.0 | 0.0 | 1 |
| held-16mb | 173.6 | 16.8 | 0.0 | 1 |
| dropped | 173.6 | 0.0 | 16.8 | 1 |
| cleared | 173.6 | 0.0 | 0.0 | 1 |
| cleared-later | 156.8 | 0.0 | 0.0 | 1 |
| limit0-held | 173.6 | 16.8 | 0.0 | 1 |
| limit0-cleared | 173.6 | 0.0 | 0.0 | 1 |
| over-limit-held | 173.6 | 16.8 | 0.0 | 1 |
| after-over-limit | 173.6 | 0.0 | 0.0 | 1 |
| kv-full | 173.7 | 16.8 | 0.0 | 1 |
| kv-evicted | 232.7 | 34.1 | 0.0 | 1 |
| unloaded | 232.7 | 0.0 | 0.0 | 1 |
| final | 232.7 | 0.0 | 0.0 | 1 |

KV window 16.8 MB. Five evictions of 256 tokens, ms: 36.76, 2.89, 3.74, 2.24, 2.54.
