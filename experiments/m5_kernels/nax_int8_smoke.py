"""Check the M5 NAX cooperative-tensor element layout when the right operand is int8."""
import mlx.core as mx
HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n"
def src(tb, rt):
    return f"""
  const ushort lane = thread_index_in_simdgroup;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, {tb}, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, {rt}, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, {rt}, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  if (lane == 0) cap[0] = cb.get_capacity();
  for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++) {{
    short r = fm + i * 8, c = fn + j;
    ca[i*4+j] = A[r*16 + c];
    // B frag: element (r, c) of the 16x16 sub-tile; storage is [n][k] when transposed
    {"cb[i*4+j] = B[r*16 + c]; cb[8+i*4+j] = B[(16 + r)*16 + c];" if tb == "true" else "cb[i*4+j] = B[r*32 + c]; cb[8+i*4+j] = B[r*32 + 16 + c];"}
    cc[i*4+j] = 0.f; cc[8+i*4+j] = 0.f;
  }}
  op.run(ca, cb, cc);
  for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++) {{
    short r = fm + i * 8, c = fn + j;
    C[r*32 + c] = cc[i*4+j]; C[r*32 + 16 + c] = cc[8+i*4+j];
  }}
"""
for tb in ["false", "true"]:
    for rt, mdt in [("half", mx.float16), ("int8_t", mx.int8)]:
        k = mx.fast.metal_kernel(name=f"nax_i8_{tb}_{rt}", input_names=["A", "B"], output_names=["C", "cap"], source=src(tb, rt), header=HEADER)
        A = mx.random.normal((16, 16)).astype(mx.float16)
        Bf = mx.random.randint(-127, 128, (32, 16) if tb == "true" else (16, 32))
        B = Bf.astype(mdt)
        C, cap = k(inputs=[A, B], grid=(32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(16, 32), (1,)], output_dtypes=[mx.float32, mx.int32])
        Bm = Bf.astype(mx.float32)
        ref = A.astype(mx.float32) @ (Bm.T if tb == "true" else Bm)
        print(f"transpose_b={tb} right={rt}: capacity={cap.item()} max_rel_err={(mx.abs(C - ref).max() / mx.abs(ref).max()).item():.2e}")
