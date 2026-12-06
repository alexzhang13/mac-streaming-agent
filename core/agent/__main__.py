"""CLI entrypoint for the TinyJarvis prototype (`uv run python -m core.agent`)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import time
import uuid

from core.agent.environment import AgentEnvironment
from core.agent.loop import DEFAULT_BUDGET, DEFAULT_HUD_STATE_PATH, TinyJarvisAgent
from core.memory import DEFAULT_CAP_BYTES, DEFAULT_ROOT, MemoryFolder

def ask_running_agent(state_dir: Path, question: str, timeout_s: float) -> int:
    """Hand a question to the agent that is already running, and print its answer."""
    ask_dir, qid = state_dir / "ask", uuid.uuid4().hex[:8]
    ask_dir.mkdir(parents=True, exist_ok=True)
    (ask_dir / f"{qid}.partial").write_text(question, encoding="utf-8")
    (ask_dir / f"{qid}.partial").rename(ask_dir / f"{qid}.question")
    answer, deadline = ask_dir / f"{qid}.answer", time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if answer.exists():
            print(answer.read_text(encoding="utf-8"))
            answer.unlink()
            return 0
        time.sleep(0.2)
    (ask_dir / f"{qid}.question").unlink(missing_ok=True)
    print(f"No answer within {timeout_s:.0f} s. Is the agent running with --with-llm?", file=sys.stderr)
    return 1


_HUD_BIN = Path(__file__).resolve().parents[2] / "ui" / "TinyJarvisHUD" / ".build" / "release" / "TinyJarvisHUD"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m core.agent", description="TinyJarvis prototype agent")
    parser.add_argument("--debug", action="store_true", help="Enable top-left DEBUG MODE 5-metric HUD")
    parser.add_argument("--no-screen", action="store_true", help="Disable screen OCR/scraping (sensors only)")
    parser.add_argument("--with-llm", action="store_true", help="Opt-in: load real Qwen3.5-4B MLX model")
    parser.add_argument("--with-vision", action="store_true", help="Opt-in: load Qwen3.5 vision tower (implies --save-images)")
    parser.add_argument("--save-images", action="store_true", help="Store compact JPEG screenshots of non-deduped observations")
    parser.add_argument("--vision-latest", type=int, default=0, help="Always attach up to the latest N screenshots to model turns")
    parser.add_argument("--vision-max-pixels", type=int, default=245_760, help="Max pixel budget per image (~240 visual tokens at 245760)")
    parser.add_argument("--image-max-width", type=int, default=768, help="Max width in px for saved JPEG screenshots")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="MLX model repo")
    parser.add_argument("--duration", type=float, default=None, help="Run for N seconds then exit")
    parser.add_argument("--interval", type=float, default=0.5, help="Sensor/policy tick interval (seconds)")
    parser.add_argument("--hud-state", type=Path, default=DEFAULT_HUD_STATE_PATH, help="HUD JSON state path")
    parser.add_argument("--launch-hud", action="store_true", help="Also launch native TinyJarvisHUD window")
    parser.add_argument("--notify", default=None, help="Emit an initial sample notification to the top-right HUD")
    parser.add_argument("--search-hint", default=None, help="Optional search suggestion chip on the notification")
    parser.add_argument("--memory", type=Path, default=DEFAULT_ROOT, help="The agent's memory folder")
    parser.add_argument("--memory-cap-mb", type=int, default=DEFAULT_CAP_BYTES >> 20, help="Size cap of the memory folder")
    parser.add_argument("--state-dir", type=Path, default=None, help="Where the KV cache file, the index and the trace go")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="Tokens in the sliding window")
    parser.add_argument("--think-interval", type=float, default=0.0, help="Seconds between background turn starts (0: process new observations immediately)")
    parser.add_argument("--notify-interval", type=float, default=5.0, help="Live update target in seconds; notification cooldown in selective mode")
    parser.add_argument("--window-id", type=int, default=None, help="Observe only this window, not the frontmost one")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--adaptive-policy", dest="enforce_policy", action="store_true",
                        help="Opt in to adaptive pacing, pauses, memory trimming and unloading")
    policy.add_argument("--ignore-policy", dest="enforce_policy", action="store_false",
                        help="Run at S0 without adaptive throttling (the default)")
    parser.set_defaults(enforce_policy=False)
    # Separate from --ignore-policy, which only turns the resource policy off. --full-blast also
    # takes off everything that holds a notification back, so the only thing that keeps the agent
    # quiet is the screen not having changed (user, 2026-12-02).
    parser.add_argument("--full-blast", action="store_true",
                        help="S0 and no backoff at all: a turn per screen change, nothing suppressed")
    commentary = parser.add_mutually_exclusive_group()
    commentary.add_argument("--chatty", dest="chatty", action="store_true",
                            help="Live commentary with five-second screen updates (the default)")
    commentary.add_argument("--quiet", "--no-chatty", dest="chatty", action="store_false",
                            help="Selective helpful notifications; no periodic screen updates")
    parser.set_defaults(chatty=True)
    parser.add_argument("--ask", default=None, help="Ask the running agent a question and print its answer")
    parser.add_argument("--ask-timeout", type=float, default=180.0, help="Seconds to wait for the answer to --ask")
    args = parser.parse_args(argv)
    if args.full_blast:
        if args.enforce_policy:
            parser.error("--full-blast and --adaptive-policy ask for opposite things")
        args.enforce_policy = False
    state_dir = args.state_dir if args.state_dir is not None else args.hud_state.parent
    if args.ask is not None:
        return ask_running_agent(state_dir, args.ask, args.ask_timeout)

    hud_proc: subprocess.Popen[bytes] | None = None
    if args.launch_hud:
        if _HUD_BIN.exists():
            cmd = [str(_HUD_BIN), "--state", str(args.hud_state), "--memory", str(args.memory)]
            if args.debug:
                cmd.append("--debug")
            hud_proc = subprocess.Popen(cmd)
        elif shutil.which("swift"):
            print(
                "Note: build the release HUD first with `swift build -c release --package-path ui/TinyJarvisHUD`",
                file=sys.stderr,
            )

    try:
        memory = MemoryFolder(args.memory, cap_bytes=args.memory_cap_mb << 20)
        save_images = bool(args.save_images or args.with_vision or args.vision_latest > 0)
        with AgentEnvironment(
            enable_screen=not args.no_screen,
            memory=memory,
            save_images=save_images,
            image_max_width=args.image_max_width,
            # Full blast senses on its own profile: a 0.5 s poll and dedup that only fires on an
            # all-but-identical screen, so "the screen changed" means what the user means by it.
            capture_profile="blast" if args.full_blast else None,
        ) as env:
            agent = TinyJarvisAgent(
                env,
                debug=args.debug,
                with_llm=args.with_llm,
                with_vision=args.with_vision,
                vision_latest=args.vision_latest,
                vision_max_pixels=args.vision_max_pixels,
                model_repo=args.model,
                hud_state_path=args.hud_state,
                sensor_interval_s=args.interval,
                state_dir=state_dir,
                budget=args.budget,
                think_interval_s=args.think_interval,
                notify_interval_s=args.notify_interval,
                window_id=args.window_id,
                enforce_policy=args.enforce_policy,
                no_backoff=args.full_blast,
                chatty=args.chatty,
            )
            if args.notify:
                agent.notify("TinyJarvis", args.notify, search_hint=args.search_hint)
            print(
                f"TinyJarvis started ({env.profile.chip}, {env.profile.total_ram_gib:.0f} GB RAM, "
                f"fan={'yes' if env.profile.has_fan else 'fanless'}, "
                f"mode={'LLM' if args.with_llm else 'dry-run'}, "
                f"vision={'on' if args.with_vision else 'off'} (latest={args.vision_latest}), debug={args.debug})"
            )
            print(f"Memory folder {memory.root} (cap {args.memory_cap_mb} MB), state in {state_dir}")
            print(f"Writing live HUD state to {args.hud_state} (Ctrl+C to stop)")
            agent.run(duration_s=args.duration)
    finally:
        if hud_proc is not None and hud_proc.poll() is None:
            hud_proc.terminate()
            try:
                hud_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                hud_proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
