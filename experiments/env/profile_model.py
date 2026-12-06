"""What the agent's model path actually does: prefill tok/s, decode tok/s, time to first token.

Loads the same model through the same StreamingLLM the agent builds, so the numbers are the ones
the agent gets rather than a best case from a different harness. Reports whether the specialized
Metal ring kernels and speculative decoding are actually in play.

    uv run python experiments/env/profile_model.py [--budget 16384] [--repo ...]
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def rss_gib() -> float:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 ** 3)  # macOS reports bytes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--decode-tokens", type=int, default=128)
    args = ap.parse_args()

    import mlx.core as mx

    from core.agent.tools import tools_for
    from core.harness.streaming import RingSinkCache, StreamingLLM
    from core.prompts import load_prompt
    from core.runtime.loading import load_model

    t0 = time.perf_counter()
    model, tokenizer = load_model(args.repo, with_vision=False)
    load_s = time.perf_counter() - t0

    layout = load_prompt("memory_layout").partition("\n\n")[2]
    prompt = load_prompt("agent").replace("{memory_layout}", layout)
    t1 = time.perf_counter()
    from core.agent.loop import _turn_modes_block
    prompt += "\n\n" + _turn_modes_block()
    llm = StreamingLLM(model, tokenizer, prompt, budget=args.budget, tools=tools_for())
    build_s = time.perf_counter() - t1

    w0 = llm.windows[0] if llm.windows else None
    print(f"model        {args.repo}")
    print(f"load         {load_s:6.2f} s   StreamingLLM build {build_s:5.2f} s   peak RSS {rss_gib():.2f} GiB")
    print(f"system       sink={len(llm.sink)} tok   budget={llm.budget}   kv_mode={llm.kv_mode}")
    print(f"ring cache   {type(w0).__name__ if w0 else None}  "
          f"specialized_metal={getattr(w0, 'uses_specialized_metal', None)}")
    print(f"speculative  {llm.speculative}   sampling={llm.sampling}")
    print()

    # Warm the kernels once; the first forward pass of any shape pays compilation.
    llm.feed("warmup")
    list(llm.respond(max_tokens=4))

    # ---- prefill ----------------------------------------------------------------
    # Feed blocks of filler text and time the model's forward pass over them.
    filler = ("The capture worker drains ScreenCaptureKit frames and hands the text to the agent "
              "loop, which decides whether anything on screen is worth a notification. ")
    print("PREFILL (feeding observations/prompts into the window)")
    for want in (256, 1024, 4096):
        text = filler * (want // 20 + 2)
        ids = llm._encode(text)[:want]
        body = tokenizer.decode(ids)
        mx.eval(mx.array([0]))
        t = time.perf_counter()
        llm.feed(body)
        mx.eval([c.state for c in llm.cache])
        dt = time.perf_counter() - t
        print(f"  {want:5d} tok   {dt*1000:8.1f} ms   {want/dt:8.1f} tok/s")

    # ---- decode -----------------------------------------------------------------
    print()
    print("DECODE (writing a reply)")
    for label, spec in (("speculative on", True), ("speculative off", False)):
        if spec and not llm.speculative:
            continue
        llm.speculative, llm._spec = spec, None
        llm.feed("Say a few sentences about what the capture worker does, in plain prose.")
        first_at, n, chars = None, 0, 0
        t = time.perf_counter()
        for piece in llm.respond(max_tokens=args.decode_tokens):
            if first_at is None:
                first_at = time.perf_counter() - t
            chars += len(piece)
            n += 1
        dt = time.perf_counter() - t
        toks = max(1, len(llm._encode(" " * 0) or []) or 0)
        print(f"  {label:16s} ttft {first_at*1000 if first_at else 0:7.1f} ms   "
              f"{chars/max(dt,1e-9):7.1f} char/s   wall {dt:5.2f} s   segments {n}")

    # ---- a realistic agent turn --------------------------------------------------
    # What the user actually waits for is feed + generate, not generate alone: the agent re-feeds
    # the whole tick prompt every turn, and prefill is the slower of the two.
    print()
    print("A REALISTIC TICK TURN (what the user waits for)")
    from core.agent.loop import TURN_MODES
    steps_md = load_prompt("tick_chatty")
    pointer = f"Follow **MODE {TURN_MODES['tick_chatty']}** from the system prompt."
    tick = load_prompt("tick").replace("{news}", "The last 1 [OBS] message is new.")
    tick = tick.replace("{time}", "2026-12-02 16:20").replace("{recent}", "-   0s ago  Safari - arXiv")
    tick = tick.replace("{sent}", "(none)").replace("{steps}", pointer)
    old_tick = tick.replace(pointer, steps_md)
    print(f"  tick prompt was      {len(llm._encode(old_tick)):5d} tok  -> now "
          f"{len(llm._encode(tick)):5d} tok  (instruction block moved into the sink)")
    obs = ("[OBS 2026-12-02T16:20:01-05:00] Safari - arXiv\n" + filler * 6)[:1400]

    print(f"  one observation       {len(llm._encode(obs)):5d} tok")

    # Same process, alternating, because prefill throughput moves with whatever else the Mac is
    # doing: between two runs minutes apart it went 675 -> 450 tok/s, which would swamp the effect.
    old_feeds, new_feeds = [], []
    for _ in range(4):
        for label, text, into in (("old", old_tick, old_feeds), ("new", tick, new_feeds)):
            t = time.perf_counter()
            llm.feed(text)
            into.append(time.perf_counter() - t)
            list(llm.respond(max_tokens=1))  # close the turn so the next feed is comparable
    a, b = st.median(old_feeds), st.median(new_feeds)
    print(f"  feeding the tick      old {a*1000:7.1f} ms   new {b*1000:7.1f} ms   "
          f"saved {(a-b)*1000:.0f} ms/turn ({100*(a-b)/a:.0f}%)")

    feeds, firsts, wholes = [], [], []
    for _ in range(3):
        t = time.perf_counter()
        llm.feed(obs)
        llm.feed(tick)
        feeds.append(time.perf_counter() - t)
        t = time.perf_counter()
        first = None
        for _piece in llm.respond(max_tokens=140):
            if first is None:
                first = time.perf_counter() - t
        firsts.append(first or 0.0)
        wholes.append(time.perf_counter() - t)
    feed_s, gen_s = st.median(feeds), st.median(wholes)
    print(f"  feed obs + tick       {feed_s:7.2f} s   <-- prefill, paid every single turn")
    print(f"  generate the reply    {gen_s:7.2f} s   (first token {st.median(firsts)*1000:.0f} ms)")
    print(f"  ONE TURN              {feed_s + gen_s:7.2f} s   prefill is {100*feed_s/(feed_s+gen_s):.0f}% of it")
    print()
    print(f"peak RSS {rss_gib():.2f} GiB   context now {llm.context} tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
