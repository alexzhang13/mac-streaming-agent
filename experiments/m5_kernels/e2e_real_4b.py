"""End-to-end check with the real Qwen3.5-4B-MLX-4bit through the StreamingLLM harness on the M5.

For each KV mode (bf16, q8, q4) on a 16K ring:
  1. Fill one stream past the 16K budget (ring wrapped) with real text (the wiki's markdown).
  2. Interleave ingest segments with the fused NAX prefill ON and OFF on the same continuing stream:
     each segment feeds N_SEG tokens in chunks of L; record tok/s and peak memory (MLX peak and
     process footprint) per segment.
  3. Parity: two fresh streams (NAX on / off) fed the same 6K-token prompt, then 64 greedy tokens;
     compare the final prefill log-probs and the generated token ids.

Run: PYTHONPATH=. uv run python experiments/m5_kernels/e2e_real_4b.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

from core.harness.streaming import RingSinkCache, StreamingLLM
from core.monitor import process_bytes
from core.runtime.loading import load_model

REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
OUT = Path(__file__).parent / "results"
LIMIT_BYTES = 7 * 2**30  # stop if the process footprint passes this


def corpus_tokens(tok, n: int) -> list[int]:
    text = "\n\n".join(p.read_text() for p in sorted(Path("wiki").rglob("*.md")))
    ids = tok.encode(text)
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def set_nax(llm, on: bool):
    for c in llm.cache:
        if isinstance(c, RingSinkCache):
            c.use_nax_prefill = on


def guard():
    fp = process_bytes()
    if fp > LIMIT_BYTES:
        raise SystemExit(f"process footprint {fp / 2**30:.2f} GiB over limit; stopping")
    return fp


def ingest(llm, ids, L):
    mx.synchronize()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for i in range(0, len(ids), L):
        lp = llm._feed(ids[i : i + L])
        mx.eval(lp)
    dt = time.perf_counter() - t0
    return {"tok_s": len(ids) / dt, "s": dt, "mlx_peak_gib": mx.get_peak_memory() / 2**30, "footprint_gib": guard() / 2**30}


def run_stock(model, tok, Ls, n_seg, reps):
    """Stock mlx-lm (no StreamingLLM, plain growing KVCache, MLX SDPA). For every chunk length the cache
    is rebuilt so the timed segments span the same depths, centred on 16K, as the ring runs."""
    from mlx_lm.models.cache import make_prompt_cache

    total = reps * n_seg
    start_depth = 16384 - total // 2
    ids = corpus_tokens(tok, start_depth + total + 4 * max(Ls) + 64)
    res = {"kv": "stock_kvcache_bf16", "segments": []}
    for L in Ls:
        cache = make_prompt_cache(model)
        warm = 4 * L
        pre = start_depth - warm
        for i in range(0, pre, 256):
            mx.eval(model(mx.array([ids[i : min(i + 256, pre)]]), cache=cache))
        for i in range(pre, start_depth, L):  # untimed warm-up at this chunk length
            mx.eval(model(mx.array([ids[i : i + L]]), cache=cache))
        pos = start_depth
        for r in range(reps):
            seg = ids[pos : pos + n_seg]
            depth0 = pos
            pos += n_seg
            mx.synchronize()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            for i in range(0, len(seg), L):
                mx.eval(model(mx.array([seg[i : i + L]]), cache=cache))
            dt = time.perf_counter() - t0
            m = {"L": L, "rep": r, "tok_s": len(seg) / dt, "mlx_peak_gib": mx.get_peak_memory() / 2**30,
                 "footprint_gib": guard() / 2**30, "depth_start": depth0}
            res["segments"].append(m)
            print(f"[stock] L={L:4d} rep={r} depth {depth0}: {m['tok_s']:7.1f} tok/s  mlx_peak {m['mlx_peak_gib']:.2f} GiB", flush=True)
        del cache
        mx.clear_cache()
    return res


def run_mode(model, tok, kv, Ls, n_seg, reps):
    llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
    ids = corpus_tokens(tok, 18000 + (len(Ls) * reps * 2 + 2) * n_seg + 8 * sum(Ls) + 64)
    pos = 0
    set_nax(llm, True)
    fill = ids[:18000]
    pos = 18000
    t0 = time.perf_counter()
    for i in range(0, len(fill), 256):
        mx.eval(llm._feed(fill[i : i + 256]))
    print(f"[{kv}] filled 18000 tokens in {time.perf_counter() - t0:.1f}s, ring offset "
          f"{[c.offset for c in llm.cache if isinstance(c, RingSinkCache)][0]}, footprint {guard() / 2**30:.2f} GiB", flush=True)
    res = {"kv": kv, "segments": []}
    for L in Ls:
        # untimed warm-up of both paths at this chunk length (Metal pipeline compilation, GPU clocks)
        for on in (True, False):
            set_nax(llm, on)
            ingest(llm, ids[pos : pos + 4 * L], L)
            pos += 4 * L
        for r in range(reps):
            for on in ((True, False) if r % 2 == 0 else (False, True)):
                set_nax(llm, on)
                seg = ids[pos : pos + n_seg]
                pos += n_seg
                m = ingest(llm, seg, L)
                m.update({"L": L, "nax": on, "rep": r})
                res["segments"].append(m)
                print(f"[{kv}] L={L:4d} nax={'on ' if on else 'off'} rep={r}: {m['tok_s']:7.1f} tok/s  mlx_peak "
                      f"{m['mlx_peak_gib']:.2f} GiB  footprint {m['footprint_gib']:.2f} GiB", flush=True)
    # decode speed (L=1 path is unchanged by the prefill kernel)
    set_nax(llm, True)
    lp = llm._feed(ids[pos : pos + 16])
    nxt = int(mx.argmax(lp[0]).item())
    t0 = time.perf_counter()
    for _ in range(128):
        lp = llm._feed([nxt])
        nxt = int(mx.argmax(lp[0]).item())
    res["decode_tok_s"] = 128 / (time.perf_counter() - t0)
    print(f"[{kv}] greedy decode at a full 16K ring: {res['decode_tok_s']:.1f} tok/s", flush=True)
    del llm
    mx.clear_cache()
    # parity
    prompt = corpus_tokens(tok, 6000)
    gens, lps = {}, {}
    for on in (True, False):
        llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
        set_nax(llm, on)
        lp = None
        for i in range(0, len(prompt), 256):
            lp = llm._feed(prompt[i : i + 256])
        mx.eval(lp)
        lps[on] = lp.astype(mx.float32)
        nxt = int(mx.argmax(lp[0]).item())
        g = [nxt]
        for _ in range(63):
            lp = llm._feed([nxt])
            nxt = int(mx.argmax(lp[0]).item())
            g.append(nxt)
        gens[on] = g
        del llm
        mx.clear_cache()
    same = sum(a == b for a, b in zip(gens[True], gens[False]))
    first_div = next((i for i, (a, b) in enumerate(zip(gens[True], gens[False])) if a != b), None)
    res["parity"] = {
        "greedy_tokens_equal": same, "of": len(gens[True]), "first_divergence": first_div,
        "prefill_logprob_max_abs_diff": mx.abs(lps[True] - lps[False]).max().item(),
        "top1_equal": int(mx.argmax(lps[True]).item()) == int(mx.argmax(lps[False]).item()),
        "text_on": tok.decode(gens[True])[:200], "text_off": tok.decode(gens[False])[:200],
    }
    print(f"[{kv}] parity: {same}/{len(gens[True])} greedy tokens equal (first divergence {first_div}), "
          f"max |dlogprob| {res['parity']['prefill_logprob_max_abs_diff']:.4f}", flush=True)
    return res


def main():
    kvs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bf16", "q8", "q4", "stock"]
    t0 = time.perf_counter()
    model, tok = load_model(REPO)
    print(f"loaded in {time.perf_counter() - t0:.1f}s, footprint {guard() / 2**30:.2f} GiB", flush=True)
    results = {"model": REPO, "device": mx.device_info(), "modes": []}
    for kv in kvs:
        if kv == "stock":
            results["modes"].append(run_stock(model, tok, [16, 64, 256], 1024, 5))
        else:
            results["modes"].append(run_mode(model, tok, kv, [16, 64, 256], 1024, 5))
        OUT.mkdir(exist_ok=True)
        (OUT / "e2e_real_4b.json").write_text(json.dumps(results, indent=1))
    print("done")


if __name__ == "__main__":
    main()
