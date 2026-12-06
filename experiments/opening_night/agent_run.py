"""One isolated local-agent run; must be explicitly approved before invoking with a model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window-id", type=int, required=True)
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--full-blast", action="store_true")
    parser.add_argument("--adaptive-policy", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from core.agent import AgentEnvironment, TinyJarvisAgent
    from core.memory import MemoryFolder

    root = args.run_dir.resolve() / "agent"
    root.mkdir(parents=True, exist_ok=True)
    metadata = dict(machine=platform.machine(), macos=platform.mac_ver()[0], host=platform.node(),
                    model="mlx-community/Qwen3.5-4B-MLX-4bit", quantization="MLX 4-bit", budget=4096,
                    duration_s=args.duration, started_at=time.time(), window_id=args.window_id,
                    pid=os.getpid(), command=" ".join(__import__('sys').argv))
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    memory = MemoryFolder(root / "memory")
    with AgentEnvironment(memory=memory, db_path=root / "history.db") as env:
        agent = TinyJarvisAgent(env, with_llm=True, with_repl=False, debug=True, budget=4096,
                               state_dir=root, hud_state_path=root / "hud_state.json", window_id=args.window_id,
                               enforce_policy=args.adaptive_policy, no_backoff=args.full_blast, chatty=True, think_interval_s=0, notify_interval_s=5)
        agent.run(duration_s=args.duration)
        metadata.update(ended_at=time.time(), stats=agent.stats)
        (root / "metadata.json").write_text(json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()
