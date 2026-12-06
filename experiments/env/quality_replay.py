"""Bounded local notification-quality replay. One model load, real production agent/tools.

Run only with user authorization for this specific model run:
 HF_HUB_OFFLINE=1 .venv/bin/python experiments/env/quality_replay.py --out PATH --seconds 180 --rss-gib 3
Synthetic screen fixtures do not replace a live sensing test. Saved output needs independent review.
"""
from __future__ import annotations
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def worker(args):
    if args.prompts_dir:
        import core.prompts as prompts
        prompts.load_prompt = lambda name: (args.prompts_dir / f"{name}.md").read_text().strip()
    import mlx.core as mx
    mx.random.seed(42)
    from core.agent import AgentEnvironment, TinyJarvisAgent
    if args.harness_source:
        import importlib.util
        spec=importlib.util.spec_from_file_location("core.agent._frozen_quality", args.harness_source)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        TinyJarvisAgent=module.TinyJarvisAgent
    from core.env import CaptureBudget, Observation
    from core.memory import MemoryFolder

    class Screen:
        budget = CaptureBudget.preset("balanced")
        pages = deque()
        def observe(self, **kwargs):
            return self.pages.popleft() if self.pages else None
        def set_budget(self, budget): self.budget = budget
        def close(self): pass

    state = args.out
    state.mkdir(parents=True, exist_ok=True)
    screen = Screen()
    now = [time.time()]
    memory = MemoryFolder(state / "memory")
    env = AgentEnvironment(screen=screen, memory=memory, persist_history=False)
    agent = TinyJarvisAgent(env, debug=True, with_llm=True, with_repl=False,
                           state_dir=state, hud_state_path=state / "hud_state.json", budget=4096, model_repo=args.model,
                           no_backoff=True, clock=lambda: now[0], kv_save_interval_s=1e9)
    deadline = time.monotonic() + args.seconds
    agent._run_deadline = deadline

    def batch(request):
        import re
        batch_id = request.get("id", "replay")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", batch_id):
            raise ValueError("invalid batch id")
        out = state / batch_id if args.session else state
        out.mkdir(exist_ok=True)
        agent.state_dir = out
        agent.hud_state_path = out / "hud_state.json"
        agent.review_notifications = bool(request.get("review", False))
        agent.ground_notifications = bool(request.get("ground", False))
        cases = request.get("cases") or json.loads(args.cases.read_text())
        (out / "cases.json").write_text(json.dumps(cases, indent=2))
        (out / "request.json").write_text(json.dumps(request, indent=2))
        (out / "system-prompt.md").write_text(agent.system_prompt())
        for name in ("tick", "tick_chatty", "agent", "notification_review", "grounding"):
            (out / f"prompt-{name}.md").write_text(((args.prompts_dir or ROOT / "core" / "prompts") / f"{name}.md").read_text())
        agent._sent_by_focus.clear()
        agent._notification_history.clear()
        for case in cases:
            if time.monotonic() >= deadline: break
            agent._stream.reset()
            agent._inbox.clear()
            agent._live_evidence.clear()
            agent._on_screen.clear()
            agent._recent_sent.clear()
            agent._focus_cursor = 0
            agent._unseen = 0
            agent._last_think = 0
            agent.trace("scenario", **case)
            windows = case.get("windows") or [dict(id=1, title=case["title"], text=case["text"], role="foreground")]
            for index, window in enumerate(windows):
                screen.pages.append(Observation(ts=now[0], app_name="Replay", bundle_id="test.quality",
                    window_id=index+1, window_title=window["title"], scraper="fixture", extraction_method="fixture",
                    context_key=f"{case['id']}::{window['title']}", text=window["text"],
                    structured={"capture_role":window.get("role", "foreground")}))
                agent.tick(force_screen=True)
            for turn in range(case["turns"]):
                if time.monotonic() >= deadline: break
                now[0] += 10
                agent.trace("case_turn", case=case["id"], turn=turn+1)
                agent.work()
        (out / "done.json").write_text(json.dumps({"finished_at":time.time(), "events":len(agent.events)}))
        print("Batch complete: " + batch_id, flush=True)

    try:
        agent._ensure_llm_loaded()
        (state / "source-loop.py").write_text((args.harness_source or ROOT / "core" / "agent" / "loop.py").read_text())
        if args.session:
            requests = state / "requests"
            requests.mkdir(exist_ok=True)
            (state / "ready.json").write_text(json.dumps({"pid":os.getpid(), "deadline":time.time()+args.seconds}))
            while time.monotonic() < deadline and not (state / "stop.request").exists():
                pending = sorted(requests.glob("*.json"))
                if not pending:
                    time.sleep(.25)
                    continue
                path = pending[0]
                request = json.loads(path.read_text())
                path.unlink()
                batch(request)
        else:
            batch({"id":"replay", "review":args.review, "ground":args.ground})
    finally:
        agent.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("quality_cases.json"))
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--prompts-dir",type=Path)
    parser.add_argument("--harness-source",type=Path)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--rss-gib", type=float, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--session", action="store_true", help="One model load; process saved request batches until deadline")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--ground", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    from experiments.env.guarded_live_run import tree_rss_gib, swap_free_mb, free_pct
    commands = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout
    if any(" -m core.agent " in line or ("quality_replay.py" in line and "--worker" in line) for line in commands.splitlines()):
        raise SystemExit("Another model agent is running; refusing overlap.")
    from core.monitor import SensorMonitor
    from core.monitor.memory import process_bytes
    host_monitor = SensorMonitor()
    host_before = host_monitor.sample()
    required_headroom = 7.0 if "9B" in args.model else 6.0 if "8bit" in args.model else 4.0
    if host_before.mem_headroom_gib < required_headroom or host_before.pressure_level >= 2:
        host_monitor.close()
        raise SystemExit(f"Unsafe before load: headroom {host_before.mem_headroom_gib:.2f} GiB; need {required_headroom}")
    swap_streak = 0
    initial_swap, initial_free = swap_free_mb(), free_pct()
    if initial_swap < 150 or initial_free < 10:
        raise SystemExit(f"Unsafe before load: swap free {initial_swap:.0f} MB, system free {initial_free:.0f}%")
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
    (args.out/"command.json").write_text(json.dumps(cmd))
    process = subprocess.Popen(cmd, env={**os.environ, "HF_HUB_OFFLINE":"1"})
    peak, stop, began = 0.0, None, time.monotonic()
    try:
        while process.poll() is None:
            rss, swap, free = tree_rss_gib(process.pid), swap_free_mb(), free_pct()
            peak = max(peak, rss)
            host = host_monitor.sample()
            swap_streak = swap_streak+1 if host.swapout_mbps > 25 else 0
            if host.pressure_level >= 2 or host.mem_headroom_gib < 1:
                stop = "host memory pressure/headroom guard"
            elif host.swap_used_gib-host_before.swap_used_gib > .75 or swap_streak >= 3:
                stop = "host swap growth/rate guard"
            elif (host.die_temp_c or 0) >= 84:
                stop = "thermal guard"
            elif process_bytes(process.pid)/1024**3 > args.rss_gib:
                stop = "physical footprint guard"
            elif rss > args.rss_gib: stop = f"RSS {rss:.2f} GiB > {args.rss_gib}"
            elif swap < 150: stop = f"swap free {swap:.0f} MB"
            elif free < 10: stop = f"system free {free:.0f}%"
            elif time.monotonic()-began > args.seconds+20: stop = "wall deadline"
            processes = subprocess.run(["ps", "-axo", "comm=,args="], capture_output=True, text=True).stdout
            if any(line.split(maxsplit=1)[0].rsplit("/",1)[-1].lower() in {"python", "python3"}
                   and " -m core.agent " in line for line in processes.splitlines() if line.split()):
                stop = "another core.agent started; stopping this session to avoid overlap"
            if stop:
                process.send_signal(signal.SIGINT)
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: process.kill()
                break
            time.sleep(.5)
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()
        host_monitor.close()
        metadata = dict(peak_tree_rss_gib=peak, stopped=stop, exit_code=process.returncode,
                        seconds=args.seconds, rss_limit_gib=args.rss_gib, model=args.model, budget=4096)
        (args.out/"guard.json").write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata), flush=True)
    return process.returncode

if __name__ == "__main__":
    sys.exit(main())
