# Ablate W4A8 v2 to find where time goes: (a) full, (b) no epilogue scales, (c) + no weight restaging, (d) + no x loads
import time, statistics, mlx.core as mx
from experiments.m5_kernels import w4a8_gemm_v2 as V
from experiments.m5_kernels.w4a8_gemm import HEADER, quantize_x
src = V.SRC
noepi = src.replace("float(I0[j]) * (sx[rf * 2] * s0) + sxs[rf * 2] * b0f", "float(I0[j])").replace(
 "float(I0[4 + j]) * (sx[rf * 2 + 1] * s0) + sxs[rf * 2 + 1] * b0f", "float(I0[4+j])").replace(
 "float(I1[j]) * (sx[rf * 2] * s1) + sxs[rf * 2] * b1f", "float(I1[j])").replace(
 "float(I1[4 + j]) * (sx[rf * 2 + 1] * s1) + sxs[rf * 2 + 1] * b1f", "float(I1[4+j])")
nostage = noepi.replace("if (more) STAGE(buf ^ 1);", "").replace("const int buf = g & 1;", "const int buf = 0;")
nox = nostage.replace("const uint4 u = *(const device uint4*)((const device char*)xq + (ulong)xr[i] * K + g * 64 + f4 * 16);",
                      "const uint4 u = uint4(xr[i] + g);")
mmaonly = nox.replace("const uint4 u = *(const threadgroup uint4*)(Ws[buf] + (wn * 32 + fm + 8 * r) * WLD + f4 * 16);", "const uint4 u = uint4(r + g);")
M, K, N = 256, 2560, 9216
wq, s, b = mx.quantize((mx.random.normal((N, K)) * .02).astype(mx.bfloat16), group_size=64, bits=4)
x = mx.random.normal((M, K)).astype(mx.bfloat16); xq, xs = quantize_x(x); mx.eval(wq, s, b, xq, xs)
def run(code, tag):
    k = mx.fast.metal_kernel(name="abl_" + tag, input_names=["xq","xs","wq","sc","bs","params"], output_names=["y"], source=code, header=HEADER + "#define WLD 80\n")
    f = lambda: k(inputs=[xq, xs, wq, s, b, mx.array([M, K//64, N], dtype=mx.int32)], grid=(N//64*128, M//64, 1), threadgroup=(128,1,1), output_shapes=[(M,N)], output_dtypes=[mx.bfloat16])[0]
    for _ in range(3): mx.eval(f())
    ts = []
    for _ in range(9):
        t = time.perf_counter(); mx.eval(*[f() for _ in range(8)]); ts.append((time.perf_counter()-t)/8)
    ms = statistics.median(ts)*1e3
    print(f"{tag:10s} {ms:.3f} ms  {2*M*K*N/ms/1e9:5.1f} TOPS", flush=True)
for c, tg in [(src,"full"),(noepi,"noepi"),(nostage,"nostage"),(nox,"nox"),(mmaonly,"mmaonly")]: run(c, tg)
t0 = lambda: mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4)
for _ in range(3): mx.eval(t0())
ts=[]
for _ in range(9):
    t=time.perf_counter(); mx.eval(*[t0() for _ in range(8)]); ts.append((time.perf_counter()-t)/8)
print("mlx qmm", statistics.median(ts)*1e3)
