"""Scripted simulated-person scenarios and ground-truth facts for autonomous benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlantedFact:
    fact_id: str
    page: str
    fts_query: str
    expected_keywords: tuple[str, ...]
    summary: str


PLANTED_FACTS: tuple[PlantedFact, ...] = (
    PlantedFact(
        fact_id="sink_rope",
        page="Architecture Notes",
        fts_query="attention sink negative RoPE",
        expected_keywords=("sink", "rope"),
        summary="StreamingLLM keeps 4 attention sink tokens and rotates surviving KV keys with negative RoPE offset.",
    ),
    PlantedFact(
        fact_id="yield_latency",
        page="Architecture Notes",
        fts_query="instant yield 30 milliseconds",
        expected_keywords=("30", "milliseconds"),
        summary="Instant pause yield target is under 30 milliseconds.",
    ),
    PlantedFact(
        fact_id="mlx_stream_crash",
        page="Debug Log — MLX Crash",
        fts_query="Stream gpu current thread RuntimeError",
        expected_keywords=("stream", "thread"),
        summary="Calling mx.eval across threads raises RuntimeError: There is no Stream(gpu, 1) in current thread.",
    ),
    PlantedFact(
        fact_id="deltanet_layers",
        page="Memory Budget",
        fts_query="DeltaNet 24 layers 32 KB",
        expected_keywords=("deltanet", "32"),
        summary="Qwen3.5-4B uses 24 Gated DeltaNet layers and 8 full attention layers (~32 KB per token).",
    ),
    PlantedFact(
        fact_id="dvfs_eco_gear",
        page="Release Checklist",
        fts_query="DVFS eco gear 97 percent GPU power",
        expected_keywords=("dvfs", "97"),
        summary="Low-duty pacing below 25% engages GPU DVFS eco gear and cuts GPU power by 97%.",
    ),
)


def scenario_a_steps() -> list[dict]:
    """28s Deep Work + Reading + Stuck Loop in FakeNotion (all 5 planted facts)."""
    return [
        {
            "at_s": 0.0,
            "page": "Architecture Notes",
            "heading": "StreamingLLM & Adaptive Yield Spec",
            "badge": "Writing notes",
            "body": (
                "Core invariant: never degrade foreground responsiveness on 24 GB unified memory.\n\n"
                "- StreamingLLM keeps 4 attention sink tokens and rotates surviving KV keys with a negative RoPE offset.\n"
                "- Target reaction latency for instant yield is under 30 milliseconds on Apple Silicon.\n"
                "- Zero cloud APIs: all OCR, RAG, and LLM inference stays 100% local."
            ),
        },
        {
            "at_s": 6.0,
            "page": "Debug Log — MLX Crash",
            "heading": "Crash Investigation: Multi-Thread MLX",
            "badge": "Debugging error",
            "body": (
                "Traceback (most recent call last):\n"
                "  File agent_engine.py, line 142, in decode_step\n"
                "RuntimeError: There is no Stream(gpu, 1) in current thread.\n\n"
                "Observation: prefill ran on the main thread while decode ran on a background worker.\n"
                "Fix candidate: pin all MLX load, prefill, and decode calls to one dedicated worker thread."
            ),
        },
        {
            "at_s": 12.0,
            "page": "Memory Budget",
            "heading": "Unified Memory Scaling Notes",
            "badge": "Reading (idle)",
            "body": (
                "Qwen3.5-4B architecture breakdown:\n"
                "- 24 Gated DeltaNet linear layers (~65 MB fixed state)\n"
                "- 8 full attention layers (~32 KB per token in KV cache)\n"
                "- At 8K tokens KV is only 320 MB, whereas dead MLX buffer cache can exceed 1.6 GB.\n"
                "- Emergency rescue order: clear_cache (29 ms) -> unload model (69 ms)."
            ),
        },
        # Quiet reading dwell from 12s -> 19s (should trigger dHash dedup skips!)
        {
            "at_s": 19.0,
            "page": "Release Checklist",
            "heading": "Power & Pacing Checklist",
            "badge": "Reviewing results",
            "body": (
                "Key verified wins before demo:\n"
                "- Low-duty pacing below 25 percent engages Apple Silicon GPU DVFS eco gear and cuts GPU power by 97 percent.\n"
                "- OS thread QoS does NOT throttle MLX Metal GPU decode; explicit token pacing is required.\n"
                "- Top-left DEBUG MODE HUD shows Power, Memory, Mem Bus, Thermals, and Strategy."
            ),
        },
        # Simulated user bounces back to the MLX crash log ("stuck" pattern)
        {
            "at_s": 23.5,
            "page": "Debug Log — MLX Crash",
            "heading": "Still Stuck: MLX Stream Thread Error",
            "badge": "Stuck on error",
            "body": (
                "Returned to this error a second time:\n"
                "RuntimeError: There is no Stream(gpu, 1) in current thread.\n\n"
                "Why does mlx.core bind GPU streams per thread? Need to double-check MLX stream affinity docs."
            ),
        },
    ]


def scenario_b_steps() -> list[dict]:
    """36s Mixed Heavy Day: FakeNotion work + concurrent FG-MemBW (10-22s) + FG-GPU (22-30s) + recovery."""
    return [
        {
            "at_s": 0.0,
            "page": "Architecture Notes",
            "heading": "StreamingLLM & Adaptive Yield Spec",
            "badge": "Deep work",
            "body": (
                "Morning engineering notes:\n"
                "- StreamingLLM keeps 4 attention sink tokens and rotates surviving KV keys with a negative RoPE offset.\n"
                "- Target reaction latency for instant yield is under 30 milliseconds on Apple Silicon."
            ),
        },
        {
            "at_s": 7.0,
            "page": "Debug Log — MLX Crash",
            "heading": "Crash Investigation: Multi-Thread MLX",
            "badge": "Debugging error",
            "body": (
                "RuntimeError: There is no Stream(gpu, 1) in current thread.\n"
                "Fix: pin all MLX load, prefill, and decode operations onto one dedicated worker thread."
            ),
        },
        {
            "at_s": 14.0,
            "page": "Memory Budget",
            "heading": "Running Heavy Data Build (MemBW Burst)",
            "badge": "Heavy build active",
            "body": (
                "User kicked off a heavy memory-bandwidth dataset build in the background.\n"
                "Qwen3.5-4B uses 24 Gated DeltaNet layers and 8 full attention layers (~32 KB per token).\n"
                "Expecting TinyJarvis to yield immediately so build batch latency stays at solo speed."
            ),
        },
        {
            "at_s": 24.0,
            "page": "Release Checklist",
            "heading": "Running GPU Render (Metal GEMM Burst)",
            "badge": "GPU render active",
            "body": (
                "User launched a foreground Metal GPU workload.\n"
                "Low-duty pacing below 25 percent engages GPU DVFS eco gear and cuts GPU power by 97 percent.\n"
                "TinyJarvis should pause immediately and keep FakeNotion UI frame time smooth."
            ),
        },
        {
            "at_s": 31.0,
            "page": "Architecture Notes",
            "heading": "Back to Quiet Notes (Agent Recovery)",
            "badge": "Quiet recovery",
            "body": (
                "Heavy foreground tasks finished. Returning to quiet note-taking.\n"
                "TinyJarvis should smoothly ramp back up via hysteresis and summarize the session."
            ),
        },
    ]
