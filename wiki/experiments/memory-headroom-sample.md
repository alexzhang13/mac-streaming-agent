---
title: Memory headroom sample
type: experiment
status: draft
updated: 2026-11-26
---

# Memory headroom sample

One reading of how much of the 24 GB is spoken for while the Mac is in ordinary use, with no model loaded. It was taken to answer the user's question about how much unified memory the agent can count on. It is a snapshot, not a controlled test.

## Setup

- Machine: Apple M4 Pro, 24.0 GB, macOS 26.5.2 (Build 25F84). Up 143 days.
- Model: none loaded. No agent process was running.
- Time: 2026-11-26, about 22:12, on battery at 61%.
- What else was running: Cursor (frontmost), Safari with many tabs, Notion, Slack, Outlook, Dropbox, 1Password, Messages, iTerm2, Spotlight.
- Commands: `profiling/.build/debug/MacProfiler --once`, `memory_pressure`, `vm_stat`, `sysctl vm.swapusage`, `top -l 1 -o mem -n 25 -stats pid,command,mem,cpu`, `footprint 1065`, and `ps -axo rss=,comm=` summed with `awk`.

## Results

From the profiler, which uses the Activity Monitor split:

| Part | Size |
| --- | --- |
| Memory used | 16.7 GB of 24.0 GB |
| App | 9.1 GB |
| Wired | 5.1 GB |
| Compressed | 2.5 GB |
| Cached files | 6.4 GB |
| Free | 185 MB |

- That leaves 7.3 GB not held by apps, wired memory, or the compressor. 6.4 GB of it was in use as file cache.
- Pressure level 1, Normal. Compression, decompression, and swap rates were all 0 over the 0.4 s interval.
- Swap file 9.0 GB used of 10.0 GB.
- `memory_pressure` reported "System-wide memory free percentage: 66%".
- `vm_stat`: 4,730,822 pages stored in the compressor, about 77 GB of original data, occupying 165,390 pages, about 2.7 GB of RAM.

By process:

- Resident memory summed over all processes: 13.3 GB. Resident size leaves out compressed and swapped pages and counts shared pages more than once.
- Safari and WebKit: 1.6 GB resident across 69 processes.
- Cursor: 2.8 GB resident across 21 processes.
- `ControlCenter` (pid 1065) had a footprint of 18 GB, all of it dirty `MALLOC_LARGE`, by both `top` and `footprint`. It was not among the largest resident processes, so nearly all of that is compressed or swapped out.

## Other samples from the same evening

Recorded on [Resource monitoring](../design/resource-monitoring.md) and [Mac profiler sample](mac-profiler-sample.md).

| Sample | Used | Compressed | Cached files | Swap file |
| --- | --- | --- | --- | --- |
| Quiet, earlier | not recorded | 7.8 GB | not recorded | 12.8 of 14.0 GB |
| Working, a 5.4 GB Python process running | 18.8 GB | 6.3 GB | 4.5 GB | 9.0 of 10.0 GB |
| This one, no model | 16.7 GB | 2.5 GB | 6.4 GB | 9.0 of 10.0 GB |

The working sample was compressing at 4.6 GB/s with pressure still Normal.

## What this does not show

- Where compression starts as the agent grows. No run has loaded the model while watching the compression rate.
- Whether the foreground apps slow down when the agent takes the file cache.
- A typical day. This is one app mix on one evening, on a machine that has been up for 143 days.
- That `ControlCenter` is leaking. The footprint is measured. The cause is not.
