"""CLI entrypoint for the MacJarvis prototype (`uv run python -m core.agent`)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from core.agent.environment import AgentEnvironment
from core.agent.loop import DEFAULT_HUD_STATE_PATH, MacJarvisAgent

_HUD_BIN = Path(__file__).resolve().parents[2] / "ui" / "MacJarvisHUD" / ".build" / "release" / "MacJarvisHUD"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m core.agent", description="MacJarvis prototype agent")
    parser.add_argument("--debug", action="store_true", help="Enable top-left DEBUG MODE 5-metric HUD")
    parser.add_argument("--no-screen", action="store_true", help="Disable screen OCR/scraping (sensors only)")
    parser.add_argument("--with-llm", action="store_true", help="Opt-in: load real Qwen3.5-4B MLX model")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="MLX model repo")
    parser.add_argument("--duration", type=float, default=None, help="Run for N seconds then exit")
    parser.add_argument("--interval", type=float, default=0.5, help="Sensor/policy tick interval (seconds)")
    parser.add_argument("--hud-state", type=Path, default=DEFAULT_HUD_STATE_PATH, help="HUD JSON state path")
    parser.add_argument("--launch-hud", action="store_true", help="Also launch native MacJarvisHUD window")
    parser.add_argument("--notify", default=None, help="Emit an initial sample notification to the top-right HUD")
    parser.add_argument("--search-hint", default=None, help="Optional search suggestion chip on the notification")
    args = parser.parse_args(argv)

    hud_proc: subprocess.Popen[bytes] | None = None
    if args.launch_hud:
        if _HUD_BIN.exists():
            cmd = [str(_HUD_BIN), "--state", str(args.hud_state)]
            if args.debug:
                cmd.append("--debug")
            hud_proc = subprocess.Popen(cmd)
        elif shutil.which("swift"):
            print(
                "Note: build the release HUD first with `swift build -c release --package-path ui/MacJarvisHUD`",
                file=sys.stderr,
            )

    try:
        with AgentEnvironment(enable_screen=not args.no_screen) as env:
            agent = MacJarvisAgent(
                env,
                debug=args.debug,
                with_llm=args.with_llm,
                model_repo=args.model,
                hud_state_path=args.hud_state,
                sensor_interval_s=args.interval,
            )
            if args.notify:
                agent.notify("MacJarvis", args.notify, search_hint=args.search_hint)
            print(
                f"MacJarvis started ({env.profile.chip}, {env.profile.total_ram_gib:.0f} GB RAM, "
                f"fan={'yes' if env.profile.has_fan else 'fanless'}, "
                f"mode={'LLM' if args.with_llm else 'dry-run'}, debug={args.debug})"
            )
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
