"""Supervise one approved 90 s / 4 GiB run and drive the local scenario via its API.

This script never opens a browser or loads a model in the supervisor. Open /workspace
in its own browser window first and supply its native window ID.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window-id", type=int, required=True)
    parser.add_argument("--native-hud", action="store_true", help="Launch the real TinyJarvis native HUD for this run")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--adaptive-policy", action="store_true")
    args = parser.parse_args()
    from core.monitor.memory import process_bytes
    from core.monitor import SensorMonitor
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "guard-result.json").exists() or (root / "agent/metadata.json").exists():
        raise SystemExit("This directory already contains a model attempt; use a fresh session for another separately approved run.")
    processes = subprocess.check_output(["ps", "-axo", "pid,command"], text=True)
    if any(("-m core.agent" in line and "--with-llm" in line) or "-m experiments.opening_night.agent_run" in line
           for line in processes.splitlines()):
        raise SystemExit("Another model agent is already running; no model was started.")
    sensors = SensorMonitor()
    before = sensors.sample()
    if before.mem_total_gib - before.mem_used_gib < 4.0 or before.pressure_level >= 2:
        sensors.close()
        raise SystemExit("Need at least 4 GiB headroom and normal memory pressure for this guarded model test; no model was started.")
    def api(action, body=None):
        raw = json.dumps(body or {}).encode()
        request = urllib.request.Request(args.url + "/api/" + action, data=raw, headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.load(response)
    api("restart")
    api("mode", {"mode":"live"})
    command = [sys.executable, "-m", "experiments.opening_night.agent_run", "--run-dir", str(root),
               "--window-id", str(args.window_id), "--duration", "90"]
    if args.adaptive_policy:
        command.append("--adaptive-policy")
    samples, started, reason, index = [], time.monotonic(), "completed", 0
    last_host_check = started
    host_used = before.mem_used_gib
    host_sample = dict(used_gib=before.mem_used_gib, total_gib=before.mem_total_gib,
                       pressure_level=before.pressure_level, swapout_mbps=before.swapout_mbps)
    host_before = dict(host_sample)
    trigger = None
    swap_streak = 0
    milestones = [(12, "advance"), (22, "advance"), (33, "advance"), (44, "advance"),
                  (54, "advance"), (56, "reset-context"), (62, "advance"),
                  (64, "ask"), (80, "advance")]
    hud = None
    if args.native_hud:
        binary = Path(__file__).resolve().parents[2] / "ui/TinyJarvisHUD/.build/release/TinyJarvisHUD"
        if not binary.exists():
            raise SystemExit("Build the real HUD first: swift build -c release --package-path ui/TinyJarvisHUD")
        hud = subprocess.Popen([str(binary), "--state", str(root / "agent/hud_state.json"),
                                "--memory", str(root / "agent/memory"), "--debug"])
    with (root / "agent-console.log").open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "HF_HUB_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false"})
        print(f"Guarded local agent PID {proc.pid}: 90 seconds, stop at 4 GiB physical footprint", flush=True)
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                try:
                    footprint = process_bytes(proc.pid)
                except OSError:
                    footprint = 0
                if time.monotonic() - last_host_check >= 1:
                    host = sensors.sample()
                    host_used = host.mem_used_gib
                    last_host_check = time.monotonic()
                    host_sample = dict(used_gib=host.mem_used_gib, total_gib=host.mem_total_gib,
                                       pressure_level=host.pressure_level, swapout_mbps=host.swapout_mbps)
                    # Allow bounded model initialization before judging sustained swap.
                    # The footprint cap, low headroom and critical pressure guards remain immediate.
                    swap_streak = swap_streak + 1 if elapsed >= 8 and host.swapout_mbps > 10 else 0
                    if host.mem_total_gib - host.mem_used_gib < 0.5 or swap_streak >= 3 or host.pressure_level >= 4:
                        reason = "stopped: host memory guard"
                        trigger = dict(elapsed=elapsed, footprint_bytes=footprint, host=host_sample)
                        samples.append(dict(elapsed=elapsed, footprint_bytes=footprint, host_used_gib=host_used))
                        proc.kill()
                        break
                samples.append(dict(elapsed=elapsed, footprint_bytes=footprint, host_used_gib=host_used))
                if footprint > 4 * 1024**3:
                    reason = "stopped: 4 GiB footprint guard"
                    proc.kill()
                    break
                if elapsed > 95:
                    reason = "stopped: wall-clock guard"
                    proc.kill()
                    break
                if index < len(milestones) and elapsed >= milestones[index][0]:
                    _, action = milestones[index]
                    body = {"question":"Who has the venue keys now, when does the loading dock close, and what is the final AV total? Search your saved evidence and cite it. Also say whether the courier's phone number was supplied."} if action == "ask" else None
                    api(action, body)
                    print(f"{elapsed:.1f}s {action}", flush=True)
                    index += 1
                time.sleep(0.2)
            proc.wait(timeout=3)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3)
    if hud is not None and hud.poll() is None:
        hud.terminate()
        try:
            hud.wait(timeout=2)
        except subprocess.TimeoutExpired:
            hud.kill()
            hud.wait(timeout=2)
    sensors.close()
    if proc.returncode != 0 and reason == "completed":
        reason = "agent failed; inspect agent-console.log"
    result = dict(host_before=host_before, trigger=trigger, reason=reason, returncode=proc.returncode, elapsed=time.monotonic()-started,
                  peak_footprint_mib=max((s["footprint_bytes"] for s in samples), default=0)/1024**2,
                  command=command, guard_samples=samples)
    (root / "guard-result.json").write_text(json.dumps(result, indent=2))
    try:
        api("export")
    except OSError as error:
        print(f"Report export failed; guard-result.json is saved: {error}", flush=True)
    print(json.dumps({k:v for k,v in result.items() if k != "guard_samples"}, indent=2), flush=True)

if __name__ == "__main__":
    main()
