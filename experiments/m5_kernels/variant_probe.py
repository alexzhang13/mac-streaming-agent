import sys, mlx.core as mx
from experiments.m5_kernels.bench_ring_prefill import make_cache, timeit
from experiments.m5_kernels import ring_prefill_nax as R
kv = sys.argv[1]; Ls = [int(x) for x in sys.argv[2].split(",")]
specs = sys.argv[3].split(",")  # v5, v5+NS8, v5+TGT320
cap = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
c, rope = make_cache(kv, cap, 256, cap + 3000)
k_un, v_log = c.export_logical(); k_rot = rope(k_un, offset=0)
for L in Ls:
    q = mx.random.normal((1, R.HQ, L, R.D)).astype(mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k_rot.astype(mx.float32), v_log.astype(mx.float32), scale=R.D**-0.5, mask="causal").transpose(0,2,1,3)
    for sp in specs:
        parts = sp.split("+"); ver = int(parts[0][1:]); fl = []
        ns = None; tgt = 160
        for f_ in parts[1:]:
            if f_.startswith("NS"): ns = int(f_[2:])
            elif f_.startswith("TGT"): tgt = int(f_[3:])
            else: fl.append(f_)
        if ns is None: ns = R.choose_splits(L, c.offset, target_tgs=(320 if ver == 7 else tgt))
        if ver == 11:
            f = lambda: R.ring_prefill_attention_v5h2(q, c._kv_buffers(), keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, n_splits=ns)
        elif ver == 10:
            f = lambda: R.ring_prefill_attention_v9b(q, c._kv_buffers(), keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, n_splits=ns)
        elif ver == 9:
            f = lambda: R.ring_prefill_attention_v9(q, c._kv_buffers(), kv_mode=kv, keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, n_splits=ns)
        elif ver == 8:
            f = lambda: R.ring_prefill_attention_v8(q, c._kv_buffers(), keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5)
        elif ver == 7:
            f = lambda: R.ring_prefill_attention_v7(q, c._kv_buffers(), kv_mode=kv, keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, n_splits=ns)
        elif ver == 6:
            f = lambda: R.ring_prefill_attention_int8(q, c._kv_buffers(), keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, n_splits=ns, pv_int8="PV_INT8" in fl)
        else:
          f = lambda: R.ring_prefill_attention(q, c._kv_buffers(), kv_mode=kv, keep=256, capacity=cap, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, flags=tuple(fl), version=ver, n_splits=ns)
        err = mx.abs(f().astype(mx.float32) - ref).max().item()
        print(f"{kv} L={L:4d} {sp:18s} ns={ns:3d} {timeit(f, iters=7)[0]:7.3f} ms  err={err:.4f}", flush=True)
