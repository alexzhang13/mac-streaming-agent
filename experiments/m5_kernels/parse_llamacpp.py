"""Parse llama-bench jsonl (e2e_llamacpp.sh) into results/e2e_llamacpp.json."""
import json, sys
from pathlib import Path
rows = []
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.strip().startswith("{"):
        continue
    r = json.loads(line)
    rows.append({k: r.get(k) for k in ("type_k", "type_v", "n_prompt", "n_gen", "n_depth", "n_batch", "n_ubatch",
                                        "avg_ts", "stddev_ts", "samples_ts", "model_type", "model_size", "build_commit", "gpu_info")})
out = Path(__file__).parent / "results" / "e2e_llamacpp.json"
out.write_text(json.dumps(rows, indent=1))
for r in rows:
    print(r["type_k"], "pp" if r["n_prompt"] else "tg", r["n_ubatch"], f"{r['avg_ts']:.1f} ± {r['stddev_ts']:.1f} tok/s")
