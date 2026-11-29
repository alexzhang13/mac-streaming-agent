# Follow-ups the same night

The table in `summary.md` is the 18 s run. Two checks after it are not in `samples.csv`.

## QoS, integer spin, no hashlib

`hashlib.sha256` on 64 KB did not load a core: two threads finished about 14,000 hashes each in 0.3 s and `getrusage` charged 19 ms. A one-thread Python integer loop did. `getrusage` reported 0.99 cores for 0.35 s. `proc_pid_rusage` user time, the "Our CPU" column, charged 8 ms for that same loop, so that column is not the process's CPU.

Work finished by one thread in 0.6 s, order interactive, background, utility, background, interactive:

| QoS | Adds |
| --- | --- |
| user interactive | 17.1 M, then 16.6 M |
| utility | 16.6 M |
| background | 2.8 M, then 3.3 M |

Background finished about six times less. A separate 0.8 s pass charged 0.93, 0.97, and 0.98 cores for background, utility, and interactive, and host CPU stayed between 15% and 21%. The slowdown is in the work rate, not in the CPU percentage.

## 32 MB copy

One utility-QoS thread memcpying 32 MB. Stopped on the first sample.

- 100 copies in 59 ms, 57 GB/s of payload
- compression on that sample: 1453 MB/s
- pressure stayed 1
- the thread was joined 0.11 ms after the stop flag
- footprint 78 MB with both mappings, 11 MB after munmap
- a sample 0.4 s later: compression 0, swap still 7.25 of 8.00 GiB, pressure 1, `pmset -g therm` still no warning
