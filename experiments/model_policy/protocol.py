"""Pure protocol/validation helpers: importing this module starts nothing."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re

MODEL = 'mlx-community/Qwen3.5-4B-MLX-4bit'
DURATION = 300.0

def atomic_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)

def schedule(count, duration=DURATION):
    if count < 1 or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Need scenes and a positive finite duration')
    return [{'scene': i, 'scheduled_s': i * duration / count} for i in range(count)]

def source_hashes(root):
    paths = []
    for folder in ('core', 'experiments/model_policy', 'experiments/opening_night'):
        paths.extend(p for p in (root / folder).rglob('*')
                     if p.is_file() and p.suffix in {'.py', '.md', '.swift', '.html', '.css', '.js', '.metal', '.h', '.mm', '.c', '.cpp', '.json', '.plist'}
                     and not any(part in {'results', '.build', '__pycache__', '.pytest_cache'} for part in p.relative_to(root).parts))
    paths += [root / 'experiments/study/telemetry.py', root / 'experiments/env/guarded_live_run.py', root / 'pyproject.toml', root / 'uv.lock']
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths)) if p.exists()}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def model_processes_from_ps(output, exclude=()):
    """Inspect executable + argv, never match shell strings containing a model command."""
    found = []
    for line in output.splitlines():
        row = line.strip().split(maxsplit=2)
        if len(row) != 3 or not row[0].isdigit() or int(row[0]) in exclude:
            continue
        pid, executable, args = row
        name = Path(executable).name.lower()
        python = bool(re.fullmatch(r'python(?:3(?:\.\d+)?)?', name))
        model = ('-m core.agent' in args and '--with-llm' in args) or any(
            runner in args for runner in ('opening_night.agent_run', 'opening_night/agent_run.py')) or ('--worker' in args and any(r in args for r in ('quality_replay.py', 'model_policy/profile.py')))
        if python and model:
            found.append({'pid': int(pid), 'command': args})
    return found

def guard_reason(sample, *, memory_limit, total_gib, initial_swap, swapping):
    required = ('pressure', 'mem_used_gib', 'swap_used_gib', 'tree_rss_gib', 'process_footprint_gib')
    if any(not isinstance(sample.get(k), (int, float)) or not math.isfinite(sample[k]) for k in required):
        return 'missing safety telemetry'
    if max(sample['tree_rss_gib'], sample['process_footprint_gib']) > memory_limit:
        return 'model memory limit'
    if sample['pressure'] >= 2:
        return 'host memory pressure'
    if total_gib - sample['mem_used_gib'] < 1:
        return 'less than 1 GiB host headroom'
    if sample['swap_used_gib'] - initial_swap > .75 or swapping >= 3:
        return 'host swap guard'
    if (sample.get('die_temp_max_c') or 0) >= 84:
        return 'thermal guard'
    return None

def activity(strategy, stage, *, locked=False, failed=False, idle=False):
    if strategy in ('PAUSE_WARM', 'TRIM_MEMORY'):
        return 'policy_paused'
    if strategy == 'EVICT_COLD':
        return 'policy_unloaded'
    if failed:
        return 'capture_failure'
    if locked:
        return 'screen_locked'
    if stage == 'decode' and strategy == 'ECO_CRUISE':
        return 'reasoning_paced'
    return stage if stage != 'waiting' else 'idle_response_wait' if idle else 'scheduled_wait'

def arm_complete(*, stop, worker_exit, final, elapsed, duration, released, count):
    return (stop is None and worker_exit == 0 and bool(final.get('complete'))
            and elapsed >= duration and released == count - 1)
