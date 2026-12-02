"""llama.cpp baseline for speculative decoding: llama-server (localhost only) on the Qwen3.5-4B Q4_K_M GGUF,
q8_0 KV, flash attention, all layers on GPU, ctx 16384, greedy, 256 tokens, the identical token-id prompts
(spec_prompts.json). Configs: no speculation; ngram-simple tuned like ours (lookup 3, draft 16);
ngram-mod (llama.cpp defaults). ngram-mod's draft table persists across requests in a server, so every
measured request runs on a freshly started server (after one warm-up request on an unrelated prompt):
no request ever sees a previous reply to the same task. 2 reps per task; decode tok/s from server timings.
Usage: bench_llamacpp_spec.py <llama-server> <model.gguf>"""
import json, statistics, subprocess, sys, time, urllib.request
from pathlib import Path
server, gguf = sys.argv[1], sys.argv[2]
prompts = json.loads(Path("experiments/m5_kernels/results/spec_prompts.json").read_text())
CONFIGS = {
    "none": [],
    "ngram-simple(n3,m64)": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "64"],
    "ngram-mod(default)": ["--spec-type", "ngram-mod"],
}
def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:8099{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())
WARM = list(range(1000, 1512))  # unrelated token ids, warm-up only
def serve(extra, tag):
    p = subprocess.Popen([server, "-m", gguf, "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "16384",
                          "--host", "127.0.0.1", "--port", "8099", "-np", "1", "--no-webui", *extra],
                         stdout=subprocess.DEVNULL, stderr=open(f"experiments/m5_kernels/results/llama_server_{tag}.log", "w"))
    for _ in range(240):
        try:
            if json.loads(urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2).read()).get("status") == "ok":
                return p
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not start")
res = {}
for cname, extra in CONFIGS.items():
    res[cname] = {}
    for task, ids in prompts.items():
        runs = []
        for rep in range(2):
            p = serve(extra, cname.split("(")[0])
            try:
                post("/completion", {"prompt": WARM, "n_predict": 32, "temperature": 0, "top_k": 1, "cache_prompt": False})
                r = post("/completion", {"prompt": ids, "n_predict": 256, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 0})
            finally:
                p.terminate(); p.wait()
            t = r["timings"]
            runs.append({"tok_s": t["predicted_per_second"], "n": t["predicted_n"], "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"), "prefill_tok_s": t["prompt_per_second"]})
        res[cname][task] = {"runs": runs, "tok_s": statistics.median(x["tok_s"] for x in runs), "text": r["content"][:300]}
        print(f"{cname:22s} {task:12s} {res[cname][task]['tok_s']:.1f} tok/s  n={runs[-1]['n']} draft {runs[-1]['draft_n']} acc {runs[-1]['draft_acc']}  {r['content'][:60]!r}", flush=True)
Path("experiments/m5_kernels/results/llamacpp_spec.json").write_text(json.dumps(res, indent=1))
