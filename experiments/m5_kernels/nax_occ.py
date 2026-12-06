import time, statistics, mlx.core as mx, sys
H = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
def body(nacc, pad):
    return f"""
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, int8_t, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, int8_t, float>();
  const uint lane = thread_index_in_simdgroup;
  for (short i = 0; i < 8; i++) {{ ca[i] = half((lane + i) & 3); cb[i] = int8_t(i & 3); cb[8+i] = int8_t(lane & 3); }}
  float junk[{pad}];
  for (short i = 0; i < {pad}; i++) junk[i] = dummy[(lane + i) & 0];
  float acc = 0;
  {"".join(f"auto c{j} = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>(); for (short i = 0; i < 16; i++) c{j}[i] = 0;" for j in range(nacc))}
  for (int it = 0; it < ITERS; it++) {{
    {"".join(f"op.run(ca, cb, c{j});" for j in range(nacc))}
    #pragma unroll
    for (short i = 0; i < {pad}; i++) junk[i] = junk[i] * 1.0001f + 0.5f;
  }}
  {"".join(f"for (short i = 0; i < 16; i++) acc += c{j}[i];" for j in range(nacc))}
  for (short i = 0; i < {pad}; i++) acc += junk[i];
  out[thread_position_in_grid.x] = acc;
"""
ITERS = 512
for nacc in [1, 4]:
  for pad in [1, 64]:
    k = mx.fast.metal_kernel(name=f"occ_{nacc}_{pad}", input_names=["dummy"], output_names=["out"], source=body(nacc, pad), header=H + f"#define ITERS {ITERS}\n")
    for tgs in [10, 20, 40, 80, 320]:
        tpb = 256
        d = mx.zeros((1,))
        f = lambda: k(inputs=[d], grid=(tgs * tpb, 1, 1), threadgroup=(tpb, 1, 1), output_shapes=[(tgs * tpb,)], output_dtypes=[mx.float32])[0]
        mx.eval(f()); ts = []
        for _ in range(7):
            t = time.perf_counter(); mx.eval(f()); ts.append(time.perf_counter() - t)
        fl = tgs * tpb // 32 * ITERS * nacc * 2 * 16 * 32 * 16
        print(f"nacc={nacc} pad={pad:3d} TGs(8 SG)={tgs:4d} {fl / statistics.median(ts) / 1e12:6.2f} TFLOPS", flush=True)
