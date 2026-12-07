"""The background agent's compute load, under one backoff mode per run (paper §4 experiments)."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
_libc.setpriority.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int]
QOS_CLASS_BACKGROUND = 0x09
PRIO_DARWIN_PROCESS, PRIO_DARWIN_BG = 4, 0x1000
WARM_KV = ROOT / "experiments/s4_backoff_policy/raw/warm_kv_16k.safetensors"
MAX_FOOTPRINT_GIB = 8.0


class Stop(Exception):
    pass


class Unload(Exception):
    pass


def corpus_chunks(chars: int = 1500) -> list[str]:
    blob = (ROOT / "benchmark/systems/corpus.txt").read_text()
    return [blob[i : i + chars] for i in range(0, len(blob) - chars, chars)]


class Runner:
    def __init__(self, a):
        self.a = a
        self.mode = a.mode
        self.react = self.mode.startswith("react")
        if self.react:
            self.mode = self.mode[len("react"):].lstrip("_") or "unthrottled"
        if self.mode == "full":
            self.mode = "unthrottled"
        self.stream = None
        self.out = open(a.out, "a" if a.resume_end_wall else "w", buffering=1)
        self.t0 = time.monotonic()
        self.end = None
        self.step_started = None
        self.last_tick = 0.0
        self.tok_ms = None
        self.best_tok_ms = None
        self.ran = False
        self.duty = 1.0
        self.strategy = None
        self.tokens = 0
        self.cycles = 0
        self.steps = 0
        self.unloaded = False
        self.must_unload = False
        self.busy_since = None
        self.monitor = None
        self.policy = None
        self.measuring = False
        if self.mode.startswith("duty:"):
            self.duty = float(self.mode.split(":")[1])
        if self.mode.startswith("burst:"):
            _, on, off = self.mode.split(":")
            self.burst_on, self.burst_off = float(on), float(off)
            self.burst_start = None

    def log(self, **kw):
        kw["t"] = round(time.monotonic() - self.t0, 4)
        kw["wall"] = time.time()
        self.out.write(json.dumps(kw) + "\n")

    def setup_policy(self):
        from tinyjarvis.control import AdaptivePolicy
        from tinyjarvis.monitor import SensorMonitor

        self.monitor = SensorMonitor()
        ablate = {self.mode[len("adaptive_no_"):]} if self.mode.startswith("adaptive_no_") else set()
        self.policy = AdaptivePolicy(self.monitor.profile, use_gpu_clients=(self.mode != "adaptive_v1"), ablate=ablate,
                                     use_bw_rule=(self.mode == "adaptive_bw"))
        from tinyjarvis.control.strategies import Strategy

        self.Strategy = Strategy
        self.strategy = Strategy.FULL_BURST

    def tick(self):
        from tinyjarvis.control.strategies import Strategy, get_spec

        m = self.monitor.sample(agent_pid=os.getpid())
        self.last_m = m
        if self.mode.startswith("adaptive"):
            token_ms = (self.tok_ms or self.policy.solo_token_ms) if self.ran else None
            d = self.policy.evaluate(m, recent_token_ms=token_ms, model_footprint_gib=0.2 if self.unloaded else self.weight_gib)
            new, reason = d.strategy, d.reason
        else:
            busy = ((m.gpu_active_pct or 0) >= 50 or (m.pcpu_active_pct or 0) >= 40
                    or m.pressure_level >= 2 or m.swapout_mbps > 0)
            new = Strategy.PAUSE_WARM if busy else Strategy.FULL_BURST
            reason = f"busy gpu={m.gpu_active_pct} pcpu={m.pcpu_active_pct}" if busy else "quiet"
        self.ran = False
        self.last_tick = time.monotonic()
        self.log(kind="tick", strategy=int(new), reason=reason, gpu=m.gpu_active_pct, pstate=m.gpu_pstate,
                 pcpu=m.pcpu_active_pct, die=m.die_temp_c, sys_w=m.system_power_w, compress=m.compress_mbps,
                 swapout=m.swapout_mbps, pressure=m.pressure_level, fp_mb=m.agent_footprint_mb, bw=m.mem_bw_gbps, gpu_bw=m.gpu_bw_gbps,
                 gpu_other=m.gpu_other_pct, gpu_self=m.gpu_self_pct, tok_ms=self.tok_ms)
        if new != self.strategy:
            self.enact(new)
        return new

    def enact(self, s):
        import mlx.core as mx
        from tinyjarvis.control.strategies import Strategy, get_spec

        spec = get_spec(s)
        self.log(kind="switch", frm=int(self.strategy), to=int(s))
        self.strategy = s
        self.duty = spec.duty_cycle
        if not self.mode.startswith("adaptive"):
            return
        mx.set_cache_limit(spec.mlx_cache_limit_mb << 20)
        if spec.clear_mlx_cache:
            mx.clear_cache()
        if spec.shrink_kv_to is not None and self.stream is not None:
            keep = min(self.a.budget, len(self.stream.sink) + spec.shrink_kv_to)
            for c in self.stream.windows:
                if c.size > keep and c.offset > keep:
                    c.size = keep
                    c.evict_for_space(0)
            mx.eval([c.state for c in self.stream.cache])
            mx.clear_cache()
            self.shrunk = True
        elif getattr(self, "shrunk", False) and s <= Strategy.ECO_CRUISE and self.stream is not None:
            for c in self.stream.windows:
                c.size = self.a.budget
            self.shrunk = False
        if spec.unload_model and not self.unloaded:
            self.must_unload = True

    def pace(self, tokens: int):
        now = time.monotonic()
        if self.step_started is not None:
            dt = now - self.step_started
            self.ran = True
            if self.measuring:
                self.tokens += tokens
            if tokens == 1:
                self.steps += 1
                ms = dt * 1e3
                self.tok_ms = ms if self.tok_ms is None else 0.9 * self.tok_ms + 0.1 * ms
                if self.steps >= 32 and (self.best_tok_ms is None or self.tok_ms < self.best_tok_ms):
                    self.best_tok_ms = self.tok_ms
                    pol = self.policy or getattr(self, "calib_policy", None)
                    if pol is not None:
                        pol.calibrate_solo_token_ms(self.best_tok_ms)
            if self.measuring:
                self.log(kind="step", tokens=tokens, step_ms=round(dt * 1e3, 3),
                         strategy=None if self.strategy is None else int(self.strategy))
        if self.end is not None and now >= self.end:
            raise Stop
        if self.policy is not None or self.mode == "naive":
            if now - self.last_tick >= 0.5:
                self.tick()
            if self.must_unload:
                raise Unload
            while self.duty <= 0.0:
                time.sleep(0.5)
                self.tick()
                if self.must_unload:
                    raise Unload
                if self.end is not None and time.monotonic() >= self.end:
                    raise Stop
        if self.mode == "oracle" and self.measuring:
            flag = os.environ.get("PAPER_BUSY_FLAG", "")
            while flag and os.path.exists(flag):
                time.sleep(0.1)
                if self.end is not None and time.monotonic() >= self.end:
                    raise Stop
        if self.mode.startswith("burst:") and self.measuring:
            if self.burst_start is None:
                self.burst_start = now
            elif now - self.burst_start >= self.burst_on:
                time.sleep(self.burst_off)
                self.burst_start = time.monotonic()
        elif 0.0 < self.duty < 1.0 and self.step_started is not None:
            time.sleep(min(2.0, (now - self.step_started) * (1 - self.duty) / self.duty))
        if self.measuring:
            fp = self.footprint_gib()
            if fp > MAX_FOOTPRINT_GIB:
                self.log(kind="abort", reason=f"footprint {fp:.2f} GiB")
                raise SystemExit(3)
        self.step_started = time.monotonic()

    def footprint_gib(self) -> float:
        from tinyjarvis.monitor.memory import process_bytes

        self._fpn = getattr(self, "_fpn", 0) + 1
        if self._fpn % 50 != 1:
            return getattr(self, "_fp", 0.0)
        self._fp = process_bytes(os.getpid()) / 2**30
        return self._fp

    def load(self):
        import mlx.core as mx
        from tinyjarvis.harness.streaming import StreamingLLM
        from tinyjarvis.runtime.loading import DEFAULT_MODEL, load_model

        t = time.monotonic()
        self.model, self.tok = load_model(DEFAULT_MODEL, loader="download")
        mx.set_cache_limit(256 << 20)
        prompt = ("You are a background assistant on the user's Mac. "
                  "Read each screen observation and write a short note on what the user is doing.")
        if self.react:
            from mlx_lm.sample_utils import make_sampler

            from benchmark.long_horizon import create_unbounded_kv_stream

            self.stream = create_unbounded_kv_stream(self.model, self.tok, prompt, sampler=make_sampler(0.0))
        else:
            self.stream = StreamingLLM(self.model, self.tok, prompt, budget=self.a.budget,
                                       sampling={"temp": 0.0, "top_p": 1.0, "top_k": 0})
        self.stream.pace = self.pace
        from mlx.utils import tree_flatten

        self.weight_gib = sum(a.nbytes for _, a in tree_flatten(self.model.parameters())) / 2**30
        self.unloaded = False
        return time.monotonic() - t

    def unload(self):
        import mlx.core as mx

        self.stream.save(self.a.out + ".kv.safetensors", tag="bg")
        self.stream = None
        self.model = None
        gc.collect()
        mx.clear_cache()
        self.unloaded = True
        self.must_unload = False
        self.log(kind="unloaded", exec=self.mode == "adaptive_exit")
        if self.mode == "adaptive_exit":
            self.reexec()

    def reexec(self):
        argv = [x for x in sys.argv[1:]]
        for flag in ("--resume-end-wall", "--resume-i", "--resume-fp-gib"):
            if flag in argv:
                j = argv.index(flag)
                del argv[j:j + 2]
        remaining = (self.end - time.monotonic()) if self.end is not None else self.a.duration
        argv += ["--resume-end-wall", str(time.time() + remaining), "--resume-i", str(getattr(self, "i", 1000)),
                 "--resume-fp-gib", str(self.loaded_fp_gib)]
        self.out.flush()
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *argv])

    def cycle(self, chunk: str):
        self.stream.feed(f"[OBS] {chunk}\nWrite a one-sentence note.")
        for _ in self.stream.respond(max_tokens=self.a.reply_tokens):
            pass
        if self.measuring:
            self.cycles += 1
            self.log(kind="cycle", n=self.cycles)

    def run(self):
        import mlx.core as mx

        if self.mode == "qos_thread_bg":
            _libc.pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0)
        if self.mode == "darwin_bg":
            rc = _libc.setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG)
            self.log(kind="darwin_bg", rc=rc)
        if self.mode.startswith("adaptive") or self.mode == "naive":
            self.setup_policy()
        mx.random.seed(0)
        chunks = corpus_chunks()
        load_s = self.load()
        if self.react:
            how = "react"
            k = 0
            while self.stream.context < self.a.react_prefill_k * 1000:
                self.stream.feed(f"[OBS] {chunks[(2000 + k) % len(chunks)]}")
                k += 1
                if k % 8 == 0:
                    mx.eval([c.state for c in self.stream.cache])
            self.log(kind="react_prefill", context=self.stream.context)
        else:
            how = self.stream.restore(str(WARM_KV), tag="warm16k") if WARM_KV.is_file() else "fresh"
        i = 0
        saved_duty, self.duty = self.duty, 1.0
        policy, self.policy = self.policy, None
        self.calib_policy = policy
        mode, self.mode = self.mode, "warmup"
        if how == "fresh":
            while self.stream.context < self.a.budget - 1024:
                self.stream.feed(f"[OBS] {chunks[i % len(chunks)]}")
                i += 1
            self.stream.save(str(WARM_KV), tag="warm16k")
        i = 1000
        for _ in range(4):
            self.cycle(chunks[i % len(chunks)])
            i += 1
        if policy is not None and self.best_tok_ms is None and self.tok_ms is not None:
            policy.calibrate_solo_token_ms(self.tok_ms)
        self.duty, self.policy, self.mode = saved_duty, policy, mode
        mx.synchronize()
        self.log(kind="ready", load_s=load_s, kv=how, context=self.stream.context, best_tok_ms=self.best_tok_ms,
                 solo_token_ms=None if policy is None else policy.solo_token_ms, weight_gib=self.weight_gib)
        print(f"READY {time.time()}", flush=True)
        self.await_go()
        self.loaded_fp_gib = max(self.footprint_now(), self.weight_gib)
        self.main_loop(chunks, i)

    def footprint_now(self) -> float:
        from tinyjarvis.monitor.memory import process_bytes

        return process_bytes(os.getpid()) / 2**30

    def resume(self):
        self.setup_policy()
        self.policy._strategy = self.Strategy.EVICT_COLD
        self.policy._unloaded_since = time.monotonic()
        self.weight_gib = self.a.resume_fp_gib
        self.loaded_fp_gib = self.a.resume_fp_gib
        self.unloaded = True
        self.strategy = self.Strategy.EVICT_COLD
        self.end = time.monotonic() + max(0.0, self.a.resume_end_wall - time.time())

        def watch():
            for line in sys.stdin:
                if line.strip() == "stop":
                    self.end = time.monotonic()
                    return
            self.end = time.monotonic()

        threading.Thread(target=watch, daemon=True).start()
        self.monitor.sample(agent_pid=os.getpid())
        self.measuring = True
        self.last_tick = time.monotonic()
        self.step_started = None
        self.log(kind="resumed", fp_gib=self.footprint_now())
        self.main_loop(corpus_chunks(), self.a.resume_i)

    def main_loop(self, chunks, i):
        start = time.monotonic()
        try:
            if self.mode == "loaded_idle":
                while time.monotonic() < self.end:
                    time.sleep(0.2)
                raise Stop
            while True:
                try:
                    if self.unloaded:
                        ok_since = None
                        while True:
                            time.sleep(0.5)
                            self.tick()
                            if time.monotonic() >= self.end:
                                raise Stop
                            fits = True
                            if self.mode == "adaptive_exit":
                                need = 1.25 * getattr(self, "loaded_fp_gib", 3.5)
                                fits = self.last_m.mem_headroom_gib >= need
                            if self.strategy <= self.Strategy.ECO_CRUISE and fits:
                                ok_since = ok_since or time.monotonic()
                                if self.mode != "adaptive_exit" or time.monotonic() - ok_since >= 3.0:
                                    break
                            else:
                                ok_since = None
                        ls = self.load()
                        how = "react" if self.react else self.stream.restore(self.a.out + ".kv.safetensors", tag="bg")
                        self.log(kind="reloaded", load_s=ls, kv=how)
                        self.step_started = None
                    self.cycle(chunks[i % len(chunks)])
                    i += 1
                    self.i = i
                except Unload:
                    self.unload()
        except Stop:
            pass
        elapsed = time.monotonic() - start
        self.log(kind="summary", mode=self.mode, duration=elapsed, tokens=self.tokens, cycles=self.cycles,
                 tok_s=self.tokens / elapsed, best_tok_ms=self.best_tok_ms)
        try:
            os.remove(self.a.out + ".kv.safetensors")
        except OSError:
            pass
        print(f"DONE tokens={self.tokens} cycles={self.cycles}", flush=True)

    def await_go(self):
        self.end = time.monotonic() + self.a.duration + 60
        if not self.a.no_wait:
            sys.stdin.readline()
            self.end = time.monotonic() + self.a.duration

            def watch():
                for line in sys.stdin:
                    if line.strip() == "stop":
                        self.end = time.monotonic()
                        return
                self.end = time.monotonic()

            threading.Thread(target=watch, daemon=True).start()
        if self.monitor is not None:
            self.monitor.sample(agent_pid=os.getpid())
        self.measuring = True
        self.last_tick = time.monotonic()
        self.step_started = None
        self.log(kind="go")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--react-prefill-k", type=int, default=64)
    ap.add_argument("--reply-tokens", type=int, default=96)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--resume-end-wall", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--resume-i", type=int, default=1000, help=argparse.SUPPRESS)
    ap.add_argument("--resume-fp-gib", type=float, default=3.5, help=argparse.SUPPRESS)
    a = ap.parse_args()
    r = Runner(a)
    if a.resume_end_wall:
        r.resume()
    else:
        r.run()


if __name__ == "__main__":
    main()
