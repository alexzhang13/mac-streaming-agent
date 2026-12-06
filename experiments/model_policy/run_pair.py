"""Prepare is inert; execute runs the explicitly approved pair, never on import.

prepare: freeze source/binaries and write the exact protocol. No sensors/model/UI.
execute: two sequential guarded 300s demo-only arms, then persistent figures/report.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.model_policy.protocol import MODEL, atomic_json, digest, source_hashes
from experiments.model_policy.profile import model_processes, stop_group

BINARIES = (
    'experiments/opening_night/.build/PolicyOpeningNight.app/Contents/MacOS/OpeningNight',
    'core/env/native/MacObserver/.build/release/MacObserver',
    'ui/TinyJarvisHUD/.build/release/TinyJarvisHUD',
    'experiments/opening_night/.build/PolicyOpeningNight.app/Contents/Info.plist',
)

def file_hash(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached_model():
    cache = Path.home()/'.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit'
    revision = (cache/'refs/main').read_text().strip()
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Invalid cached model revision')
    snapshot = cache/'snapshots'/revision
    files = {str(p.relative_to(snapshot)):dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
             resolved=str(p.resolve())) for p in snapshot.rglob('*') if p.is_file()}
    if not any(name.endswith('.safetensors') for name in files):
        raise ValueError('Cached 4-bit weights are incomplete; no download will be attempted')
    return dict(revision=revision, path=str(snapshot), files=files)


def prepare(out):
    from experiments.opening_night.scenario import SCENES
    from experiments.model_policy.protocol import schedule
    missing = [p for p in BINARIES if not (ROOT/p).is_file()]
    if missing:
        raise ValueError(f'Build required binaries first: {missing}')
    model_snapshot = cached_model()
    # Never reuse a directory containing earlier observations or model state.
    out.mkdir(parents=True, exist_ok=False)
    sources = source_hashes(ROOT)
    frozen = out/'source'
    for name in [*sources, *BINARIES]:
        target = frozen/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    binary_hashes = {name:file_hash(frozen/name) for name in BINARIES}
    manifest = dict(protocol='demo-policy-v1', model=MODEL, model_snapshot=model_snapshot, quantization='MLX 4-bit',
        duration=300, seed=42, budget=4096, workload='demo-only', order=['full','adaptive'],
        settings=dict(chatty=True, no_backoff=True, notify_interval_s=5, think_interval_s=0, with_repl=False),
        schedule=schedule(len(SCENES)), scenario_sha256=digest(SCENES), source_hashes=sources,
        source_digest=digest(sources), binary_hashes=binary_hashes,
        prepared_at=time.time(), machine=dict(arch=os.uname().machine,
        macos=platform.mac_ver()[0]), python=sys.executable,
        distributions={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']},
        guards=dict(min_headroom_gib=4.5, memory_limit_gib=3, pressure_stop=2,
                    min_runtime_headroom_gib=1, swap_growth_gib=.75, swapout_mb_s=25,
                    swapout_samples=3, die_temp_c=84, startup_s=75),
        commands=[dict(mode=mode, script='source/experiments/model_policy/profile.py',
                       duration=300, memory_limit=3, model=MODEL) for mode in ('full','adaptive')])
    atomic_json(out/'manifest.json', manifest)
    print(f'Prepared only: {out}\nRun later: {sys.executable} {frozen/'experiments/model_policy/run_pair.py'} execute --out {out}', flush=True)
    return manifest


def verify_frozen(out):
    manifest = json.loads((out/'manifest.json').read_text())
    for name, expected in {**manifest['source_hashes'], **manifest['binary_hashes']}.items():
        if file_hash(out/'source'/name) != expected:
            raise ValueError(f'Frozen file changed: {name}')
    if manifest['duration'] != 300 or manifest['model'] != MODEL or manifest['workload'] != 'demo-only':
        raise ValueError('Unsupported experiment manifest')
    for name, expected in manifest['model_snapshot']['files'].items():
        path = Path(manifest['model_snapshot']['path'])/name
        stat = path.stat()
        if dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, resolved=str(path.resolve())) != expected:
            raise ValueError(f'Cached model file changed: {name}')
    current = {d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    if current != manifest['distributions']:
        raise ValueError('Python environment changed since preparation')
    return manifest


def get_json(url):
    with urllib.request.urlopen(url, timeout=1) as r:
        return json.load(r)


def wait_server(proc, url, root):
    deadline = time.monotonic()+10
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError('Owned demo server exited; see server.log')
        try:
            state = get_json(url+'/api/state')
            if Path(state['run_dir']).resolve() != root.resolve():
                raise RuntimeError('Port belongs to a different session')
            return
        except (OSError, ValueError):
            time.sleep(.1)
    raise TimeoutError('Owned server did not become ready')


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def find_window(proc, frozen):
    # The existing native helper is used only during execute; no OCR/model here.
    from core.env.observer import MacObserverClient
    with MacObserverClient(binary_path=frozen/BINARIES[1]) as observer:
        if not observer.permissions().screen_recording:
            raise RuntimeError('Screen Recording permission is required for the existing capture helper')
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError('Owned native demo exited')
            matches = [w for w in observer.snapshot()['windows'] if w.pid == proc.pid and w.on_screen]
            if matches:
                return matches[0].window_id
            time.sleep(.1)
    raise TimeoutError('No visible window for owned demo PID')


def execute(out):
    manifest = verify_frozen(out)
    # Refuse a competing model BEFORE starting even the demo/probes.
    if model_processes():
        raise RuntimeError('Existing model run detected; leave it untouched and retry later')
    attempts = out/'arms'
    attempts.mkdir(exist_ok=False)
    frozen = out/'source'
    outcomes = {}
    try:
        for index, mode in enumerate(manifest['order']):
            verify_frozen(out)
            if model_processes():
                raise RuntimeError('A model is already running; no overlapping arm')
            # No automatic resume/reuse: each arm is its own server/window/state.
            server_root = out/'servers'/mode
            server_root.mkdir(parents=True, exist_ok=False)
            server = native = hud = supervisor = None
            handles = []
            arm_failure = None
            try:
                port = free_port()
                url = f'http://127.0.0.1:{port}'
                def launch(command, log):
                    handle = log.open('w'); handles.append(handle)
                    return subprocess.Popen(command, cwd=frozen, start_new_session=True,
                        stdout=handle, stderr=subprocess.STDOUT,
                        env={**os.environ, 'HF_HUB_OFFLINE':'1', 'TOKENIZERS_PARALLELISM':'false', 'PYTHONPATH':str(frozen), 'TINYJARVIS_LIVE_NARRATION':'0'})
                server = launch([sys.executable, '-m', 'experiments.opening_night.server', '--port', str(port),
                    '--run-dir', str(server_root)], server_root/'server.log')
                wait_server(server, url, server_root)
                native = launch([str(frozen/BINARIES[0]), url+'/workspace?profile=1'], server_root/'native.log')
                window = find_window(native, frozen)
                arm = attempts/mode
                command = [sys.executable, str(frozen/'experiments/model_policy/profile.py'),
                    '--out', str(arm), '--mode', mode, '--window-id', str(window), '--url', url,
                    '--server-run-dir', str(server_root), '--duration', '300', '--memory-limit', '3',
                    '--model-path', manifest['model_snapshot']['path']]
                atomic_json(server_root/'command.json', command)
                supervisor = launch(command, server_root/'supervisor.log')
                # Identical HUD in both arms, reading only the isolated arm files.
                hud = launch([str(frozen/BINARIES[2]), '--state', str(arm/'hud_state.json'),
                              '--memory', str(arm/'memory'), '--debug'], server_root/'hud.log')
                deadline = time.monotonic()+400
                while supervisor.poll() is None:
                    if time.monotonic()>deadline:
                        raise TimeoutError('Supervisor wall deadline')
                    if server.poll() is not None or native.poll() is not None or hud.poll() is not None:
                        raise RuntimeError('Owned demo/server/HUD exited during arm')
                    time.sleep(.5)
                outcomes[mode] = json.loads((arm/'guard.json').read_text())
                # Copy UI data outside the agent-accessible state, even after a stop.
                probe = server_root/'ui-probes.jsonl'
                if probe.exists():
                    shutil.copy2(probe, arm/'ui-probes.jsonl')
                if supervisor.returncode != 0 or not outcomes[mode]['complete']:
                    raise RuntimeError(f'{mode} stopped: {outcomes[mode].get("stop")}')
            except BaseException as exc:
                arm_failure = f'{type(exc).__name__}: {exc}'
                raise
            finally:
                for proc in (supervisor, hud, native, server):
                    stop_group(proc, grace=12 if proc is supervisor else 5)
                owned = attempts/mode/'owned-process.json'
                if owned.exists():
                    from experiments.model_policy.profile import kill_owned_group
                    kill_owned_group(json.loads(owned.read_text())['pid'])
                arm_path = attempts/mode
                if arm_path.exists() and arm_failure:
                    guard_path = arm_path/'guard.json'
                    guard = json.loads(guard_path.read_text()) if guard_path.exists() else {}
                    guard.update(complete=False, stop=arm_failure)
                    atomic_json(guard_path, guard)
                for handle in handles:
                    handle.close()
            if index == 0:
                # A fixed minimum rest; the next arm still independently refuses unsafe preflight.
                # Saved initial sensor states allow readers to assess remaining thermal/order bias.
                time.sleep(30)
        atomic_json(out/'execution.json', dict(complete=True, outcomes=outcomes))
    except BaseException as exc:
        atomic_json(out/'execution.json', dict(complete=False, reason=f'{type(exc).__name__}: {exc}', outcomes=outcomes))
        raise
    finally:
        # Reporting has no inference, also runs after a partial/failed experiment.
        from experiments.model_policy.report import generate
        generate(attempts)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('action', choices=['prepare','execute'])
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    out=a.out.resolve()
    if a.action == 'prepare':
        prepare(out)
    else:
        def terminate(*_):
            raise KeyboardInterrupt('terminated')
        signal.signal(signal.SIGTERM, terminate)
        execute(out)

if __name__=='__main__':
    main()
