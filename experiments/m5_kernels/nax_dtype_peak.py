"""Register-resident NAX throughput by operand dtype on M5 (no memory traffic)."""
import time, statistics, mlx.core as mx
HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
def src(at, bt, ct, m, n, k):
    return f"""
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor({m}, {n}, {k}, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<{at}, {bt}, {ct}>();
  auto cb = op.template get_right_input_cooperative_tensor<{at}, {bt}, {ct}>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, {ct}>();
  const uint lane = thread_index_in_simdgroup;
  #pragma unroll
  for (ushort i = 0; i < ca.get_capacity(); i++) ca[i] = {at}((lane + i) & 3);
  #pragma unroll
  for (ushort i = 0; i < cb.get_capacity(); i++) cb[i] = {bt}((lane * 3 + i) & 3);
  #pragma unroll
  for (ushort i = 0; i < cc.get_capacity(); i++) cc[i] = 0;
  for (int it = 0; it < ITERS; it++) op.run(ca, cb, cc);
  {ct} acc = 0;
  #pragma unroll
  for (ushort i = 0; i < cc.get_capacity(); i++) acc += cc[i];
  out[thread_position_in_grid.x] = float(acc);
"""
ITERS = 2048
rows = []
for (at, bt, ct) in [("half", "half", "float"), ("half", "half", "half"), ("bfloat", "bfloat", "float"), ("half", "int8_t", "float"), ("int8_t", "int8_t", "int32_t")]:
    for (m, n, k) in [(16, 32, 16), (32, 32, 32), (16, 64, 32)]:
        try:
            kern = mx.fast.metal_kernel(name=f"peak_{at}_{bt}_{ct}_{m}_{n}_{k}", input_names=["dummy"], output_names=["out"],
                                        source=src(at, bt, ct, m, n, k), header=HEADER + f"#define ITERS {ITERS}\n")
            tgs, tpb = 10 * 64, 128
            dummy = mx.zeros((1,))
            f = lambda: kern(inputs=[dummy], grid=(tgs * tpb, 1, 1), threadgroup=(tpb, 1, 1), output_shapes=[(tgs * tpb,)], output_dtypes=[mx.float32])[0]
            mx.eval(f())
            ts = []
            for _ in range(5):
                t = time.perf_counter(); mx.eval(f()); ts.append(time.perf_counter() - t)
            t = statistics.median(ts)
            sgs = tgs * tpb // 32
            flops = sgs * ITERS * 2 * m * n * k
            print(f"{at:7s} x {bt:7s} -> {ct:7s} {m}x{n}x{k}: {flops / t / 1e12:6.2f} T(FL)OPS", flush=True)
        except Exception as e:
            print(f"{at} x {bt} -> {ct} {m}x{n}x{k}: FAILED {str(e).splitlines()[0][:120]}")
