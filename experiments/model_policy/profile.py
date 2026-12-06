"""One guarded, isolated five-minute demo arm. Import/help never loads a model.

Use run_pair.py prepare/execute for the complete experiment. Existing user sessions
are never reused or stopped. Only owned process groups are terminated.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.model_policy.protocol import (MODEL, activity, arm_complete, atomic_json,
    guard_reason, model_processes_from_ps, schedule)


def api(url, action, body=None):
    request = urllib.request.Request(url + '/api/' + action,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)


def model_processes(exclude=()):
    return model_processes_from_ps(subprocess.check_output(['ps', '-axo', 'pid=,comm=,args='], text=True), exclude)


def kill_owned_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop_group(proc, grace=5):
    if proc is None:
        return
    # Process groups are created for each owned child, including its native helpers.
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def worker(args):
    import mlx.core as mx
    mx.random.seed(42)
    from core.agent import AgentEnvironment, TinyJarvisAgent
    from core.memory import MemoryFolder
    from experiments.model_policy.instrumentation import WorkMeter
    meter = None
    class ProfileAgent(TinyJarvisAgent):
        last_snapshot = None
        last_publish = 0.0
        last_state = None
        def publish(self, force=True):
            if meter is None or (not force and time.monotonic() - self.last_publish < .5):
                return
            self.last_publish = time.monotonic()
            capture = self.env.capture_status
            strategy = self._strategy.name
            state = activity(strategy, meter.stage, locked=getattr(self, '_screen_locked', False),
                failed=bool(capture and (capture.get('last_error') or capture.get('last_capture_error'))), idle=meter.idle)
            record = dict(metrics=self.last_snapshot.metrics.to_dict() if self.last_snapshot else None,
                ts=time.time(), monotonic=time.monotonic(), recommended=(self.last_snapshot.decision.strategy.name if self.last_snapshot else None),
                running=strategy, activity=state, phase=meter.stage, decode_tokens=meter.decode_tokens,
                prefill_tokens=meter.prefill_tokens, ingested=meter.ingested, turns=meter.turns,
                interrupted=meter.interrupted, stats=dict(self.stats),
                context=self._stream.context if self._stream else 0,
                cache_bytes=self._stream.cache_bytes if self._stream else 0,
                pending=len(self._inbox), capture=capture,
                mlx=dict(active_mib=mx.get_active_memory()/2**20, cache_mib=mx.get_cache_memory()/2**20,
                         peak_mib=mx.get_peak_memory()/2**20),
                tok_s=self._last_tok_s if self._in_turn else None,
                cpu_time_s=time.process_time(), model_loaded=self._model_loaded)
            with (args.out/'agent-samples.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            atomic_json(args.out/'runtime.json', record)
            if state != self.last_state:
                with (args.out/'activity.jsonl').open('a') as f:
                    f.write(json.dumps(dict(ts=record['ts'], monotonic=record['monotonic'], activity=state, running=strategy))+'\n')
                self.last_state = state
        def tick(self, **kwargs):
            snap = super().tick(**kwargs)
            self.last_snapshot = snap
            for obs in snap.observations:
                if not obs.is_deduped:
                    with (args.out/'captures.jsonl').open('a') as f:
                        f.write(json.dumps(dict(ts=obs.ts, delivered_at=time.time(), text=obs.text))+'\n')
            self.publish()
            return snap
        def _ensure_llm_loaded(self):
            result = super()._ensure_llm_loaded()
            if meter is not None and self._stream is not None:
                meter.install(self._stream)
            return result
        def _pace(self, tokens):
            meter.pace(tokens)
            self.publish(force=False)
            return super()._pace(tokens)
        def _turn(self, *args, **kwargs):
            said, stopped = super()._turn(*args, **kwargs)
            if stopped:
                meter.interrupted += 1
            else:
                meter.turns += 1
            meter.idle = said.strip().strip('.').upper() == 'IDLE'
            self.publish()
            return said, stopped
        def close(self):
            # Preserve final work and cache counters before normal shutdown unloads.
            self.publish()
            return super().close()
    started = None
    with AgentEnvironment(memory=MemoryFolder(args.out/'memory'), db_path=args.out/'history.db') as env:
        agent = ProfileAgent(env, with_llm=True, with_repl=False, debug=True, model_repo=str(args.model_path),
            budget=4096, state_dir=args.out, hud_state_path=args.out/'hud_state.json', window_id=args.window_id,
            enforce_policy=args.mode=='adaptive', no_backoff=True, chatty=True,
            think_interval_s=0, notify_interval_s=5, kv_save_interval_s=1e9)
        def ingested(text):
            with (args.out/'ingestion.jsonl').open('a') as f:
                f.write(json.dumps(dict(ts=time.time(), text=text))+'\n')
        meter = WorkMeter(agent.publish, ingested)
        # No env.start_capture or agent.run until supervisor publishes the barrier.
        agent._ensure_llm_loaded()
        (args.out/'system-prompt.md').write_text(agent.system_prompt())
        atomic_json(args.out/'ready.json', dict(pid=os.getpid(), ts=time.time()))
        deadline = time.monotonic()+80
        while not (args.out/'start.json').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Start barrier not released')
            time.sleep(.05)
        barrier = json.loads((args.out/'start.json').read_text())
        started = barrier['monotonic']
        while time.monotonic() < started:
            time.sleep(min(.02, started-time.monotonic()))
        env.reset_capture()
        remaining = args.duration - (time.monotonic()-started)
        if remaining <= 0:
            raise TimeoutError('Missed start barrier')
        try:
            agent.run(duration_s=remaining)
        finally:
            agent.publish()
            atomic_json(args.out/'worker-final.json', dict(complete=time.monotonic()-started >= args.duration,
                ts=time.time(), decode_tokens=meter.decode_tokens, prefill_tokens=meter.prefill_tokens,
                turns=meter.turns, interrupted=meter.interrupted, ingested=meter.ingested))


def supervise(args):
    from core.monitor import SensorMonitor
    from core.monitor.memory import process_bytes
    from experiments.study.telemetry import SystemMonitor
    from experiments.env.guarded_live_run import tree_rss_gib
    from experiments.opening_night.scenario import SCENES
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    agent = monitor = None
    stop = 'setup incomplete'
    reached_end = False
    first_swap = None
    t0 = start_wall = None
    released = -1
    peak_rss = peak_fp = 0
    before = None
    command = [sys.executable, str(Path(__file__).resolve()), '--out', str(args.out), '--mode', args.mode,
               '--window-id', str(args.window_id), '--url', args.url, '--duration', str(args.duration),
               '--model', args.model, '--model-path', str(args.model_path), '--memory-limit', str(args.memory_limit), '--server-run-dir', str(args.server_run_dir), '--worker']
    console = None
    result = {}
    try:
        if model_processes():
            raise RuntimeError('Another model worker is running; refusing overlap')
        with SensorMonitor() as sensors:
            before = sensors.sample()
            hardware = asdict(sensors.profile) if hasattr(sensors, 'profile') else None
        first_swap = before.swap_used_gib
        atomic_json(args.out/'preflight.json', before.to_dict())
        if before.pressure_level != 1 or before.mem_headroom_gib < 4.5:
            raise RuntimeError('Preflight requires normal pressure and at least 4.5 GiB headroom')
        # Server is a dedicated experiment-owned process, checked by path before mutations.
        state = api(args.url, 'state')
        if Path(state['run_dir']).resolve() != args.server_run_dir.resolve() or state['mode'] != 'reference' or state['stage'] != 0:
            raise RuntimeError('Server is not a fresh dedicated run directory')
        if state['total'] != len(SCENES):
            raise RuntimeError('Server scenario differs from frozen worker')
        api(args.url, 'mode', {'mode':'live'})
        api(args.url, 'profile-arm', {'arm':args.out.name})
        api(args.url, 'play', {'playing':False})
        plan = schedule(len(SCENES), args.duration)
        atomic_json(args.out/'metadata.json', dict(command=command, mode=args.mode, model=args.model,
            model_path=str(args.model_path), duration=args.duration, seed=42, budget=4096, schedule=plan, window_id=args.window_id,
            server_run_dir=str(args.server_run_dir), host_before=before.to_dict(), hardware=hardware, workload='demo-only'))
        console = (args.out/'console.log').open('w')
        start_wall = time.monotonic()
        agent = subprocess.Popen(command, stdout=console, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, 'HF_HUB_OFFLINE':'1', 'TOKENIZERS_PARALLELISM':'false'})
        atomic_json(args.out/'owned-process.json', dict(pid=agent.pid, command=command, ts=time.time()))
        monitor = SystemMonitor(agent_pid=agent.pid)
        stop = None
        swapping = 0
        with (args.out/'telemetry.jsonl').open('w') as telem, (args.out/'timeline.jsonl').open('w') as events:
            while True:
                now = time.monotonic()
                if t0 is None and (args.out/'ready.json').exists():
                    # Check source state has not been advanced by a human during load.
                    if api(args.url, 'workspace')['stage'] != 0:
                        raise RuntimeError('Workspace changed during model startup')
                    t0 = time.monotonic()+.3
                    atomic_json(args.out/'start.json', dict(monotonic=t0, ts=time.time()+.3))
                elapsed = time.monotonic()-t0 if t0 is not None else None
                try:
                    runtime = json.loads((args.out/'runtime.json').read_text())
                except (OSError, ValueError):
                    runtime = None
                sample = asdict(monitor.sample('startup' if elapsed is None or elapsed < 0 else 'demo'))
                live = agent.poll() is None
                rss = tree_rss_gib(agent.pid) if live else 0
                try:
                    fp = process_bytes(agent.pid)/2**30 if live else 0
                except OSError:
                    if agent.poll() is None:
                        raise
                    live = False
                    fp = 0
                peak_rss, peak_fp = max(peak_rss, rss), max(peak_fp, fp)
                sample.update(wall_ts=time.time(), timeline_s=elapsed, tree_rss_gib=rss, process_footprint_gib=fp,
                    runtime=runtime, runtime_age_s=time.time()-runtime['ts'] if runtime else None)
                # External hardware records are fresh. Never present stale agent snapshots as fresh.
                telem.write(json.dumps(sample)+'\n'); telem.flush()
                if first_swap is None:
                    first_swap = sample['swap_used_gib']
                swapping = swapping+1 if (sample.get('swapout_mbps') or 0)>25 else 0  # telemetry uses decimal MB/s
                stop = guard_reason(sample, memory_limit=args.memory_limit, total_gib=before.mem_total_gib,
                                    initial_swap=first_swap, swapping=swapping)
                if model_processes(exclude=(agent.pid,)):
                    stop = 'another model started; arm invalidated'
                if stop:
                    break
                if t0 is None and time.monotonic()-start_wall > 75:
                    stop = 'model startup deadline'; break
                if elapsed is not None and elapsed > args.duration+10:
                    stop = 'worker shutdown deadline'; break
                if elapsed is not None and elapsed >= 0:
                    expected = max(p['scene'] for p in plan if p['scheduled_s'] <= min(elapsed, args.duration))
                    while released < expected:
                        target = released+1
                        if target:
                            current = api(args.url, 'workspace')['stage']
                            if current != released:
                                raise RuntimeError('Workspace changed outside scheduled replay')
                            api(args.url, 'advance', {})
                        released = target
                        events.write(json.dumps(dict(scene=target, scheduled_s=plan[target]['scheduled_s'],
                            timeline_s=time.monotonic()-t0, ts=time.time()))+'\n'); events.flush()
                    reached_end = elapsed >= args.duration
                if not live:
                    if not reached_end:
                        stop = 'worker exited before timeline end'
                    break
                # Tight scene/barrier scheduling, independent 1Hz hardware sampling below.
                next_at = start_wall + int(time.monotonic()-start_wall)+1
                if t0 is not None:
                    upcoming = [t0+p['scheduled_s'] for p in plan if p['scene']>released]
                    if upcoming:
                        next_at = min(next_at, upcoming[0])
                time.sleep(max(.01, min(1, next_at-time.monotonic())))
    except BaseException as exc:
        stop = f'{type(exc).__name__}: {exc}'
    finally:
        stopped_at = time.monotonic()
        if agent:
            stop_group(agent)
        if monitor:
            monitor.close()
        if console:
            console.close()
        final_path = args.out/'worker-final.json'
        final = json.loads(final_path.read_text()) if final_path.exists() else {}
        elapsed = max(0, stopped_at-t0) if t0 is not None else 0
        complete = arm_complete(stop=stop, worker_exit=agent.returncode if agent else None, final=final,
            elapsed=elapsed, duration=args.duration, released=released, count=len(SCENES))
        if not complete and stop is None:
            stop = 'worker did not finish cleanly'
        result = dict(stop=stop, complete=complete, timeline_s=elapsed, duration_s=args.duration,
            peak_tree_rss_gib=peak_rss, peak_footprint_gib=peak_fp, agent_exit=agent.returncode if agent else None)
        atomic_json(args.out/'guard.json', result)
        print(json.dumps(result), flush=True)
    return 0 if result['complete'] else 2


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['full','adaptive'], required=True)
    p.add_argument('--window-id', type=int, required=True)
    p.add_argument('--url', required=True)
    p.add_argument('--server-run-dir', type=Path, required=True)
    p.add_argument('--duration', type=float, default=300)
    p.add_argument('--model', choices=[MODEL], default=MODEL)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--memory-limit', type=float, default=3)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a=p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if a.duration != 300 or not 0 < a.memory_limit <= 3:
        p.error('This protocol fixes 300 seconds and a maximum 3 GiB guard')
    return worker(a) if a.worker else supervise(a)

if __name__=='__main__':
    sys.exit(main())
