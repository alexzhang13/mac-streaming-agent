---
title: Architecture
type: design
status: draft
updated: 2026-11-29
---

# Architecture

How the design areas fit together in the current prototype.

## Agent <-> Environment Decomposition

The system is intentionally structured as a clean **`Agent <-> Environment`** loop, where the **Environment** provides *both* screen observations and live Mac hardware telemetry:

```mermaid
flowchart TD
    user([User & macOS Desktop])

    subgraph env [Environment — core/agent/environment.py]
        screen[Screen Sensing: core/env/\nMacObserver OCR / AX / Scrapers / SQLite FTS5]
        sensors[Hardware Sensors: core/monitor/sensors.py\nZero-root IOReport + IOHID + AppleSMC + Mach VM]
    end

    subgraph control [Adaptive Control — core/control/]
        policy[Mac-Agnostic Policy Router\nNormalized 0..1 pressure + DVFS-aware + AIMD]
        strats[5 Discrete Strategies\nS0 FULL_BURST .. S4 EVICT_COLD]
    end

    subgraph agent [Agent & Minimal HUD — core/agent/ & ui/TinyJarvisHUD/]
        loop[TinyJarvisAgent Loop\nStreamingLLM + dry-run prototype]
        hud[TinyJarvisHUD\nTop-Right Notification + Top-Left DEBUG MODE]
    end

    user -- screen & app activity --> screen
    user -- system load --> sensors
    sensors -- SystemMetrics + HardwareProfile --> policy
    policy -- Strategy --> strats
    strats -- CaptureBudget preset --> screen
    strats -- duty cycle / cache cap / unload --> loop
    screen -- Observation --> loop
    sensors -- 5 core metrics --> loop
    loop -- atomic hud_state.json --> hud
    hud --> user
```

## Module Map

| Package | Responsibility |
| --- | --- |
| `core/env/` | Native Swift `MacObserver` + Python privacy gate, app scrapers, dHash/text dedup, SQLite WAL + FTS5 history store. |
| `core/monitor/` | Zero-root hardware telemetry (`SensorMonitor`, `HardwareProfile`, `SystemMetrics`) exposing the 5 core metrics with graceful degradation. |
| `core/control/` | 5 discrete strategies (`strategies.py`) and swappable Mac-agnostic `AdaptivePolicy` (`policy.py`). |
| `core/harness/` & `core/runtime/` | `StreamingLLM` bounded KV cache and MLX model loaders. |
| `core/agent/` | `AgentEnvironment` (composes `core/env/` + `core/monitor/`), `TinyJarvisAgent` loop, and `python -m core.agent` CLI. |
| `ui/TinyJarvisHUD/` | Minimalist native SwiftUI floating HUD: top-right notification pill + top-left `DEBUG MODE` 5-metric card + menu bar toggle. |

## Design pages

- [Activity sensing](activity-sensing.md)
- [Agent harness](agent-harness.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [User interaction](user-interaction.md)
- [Resource monitoring](resource-monitoring.md)
- [Adaptive compute](adaptive-compute.md)
- [Inference runtime](inference-runtime.md)
- [Evaluation](evaluation.md)
- [Distributed inference](distributed-inference.md)

## Open questions

- Is the controller a separate component, or does the agent regulate itself? The proposal allows both.
- Is this one process or several? A supervisor that can pause or kill the model process would be a strong guarantee against interference.
- Sensing, embedding for retrieval, and monitoring all cost compute too. Does the controller budget the whole agent, or only the LLM?

## Related

- [Vision](../project/vision.md)
- [Open questions](../project/open-questions.md)
