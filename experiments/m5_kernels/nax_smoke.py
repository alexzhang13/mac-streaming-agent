"""Smoke test: can mx.fast.metal_kernel reach the M5 Neural Accelerators via MPP matmul2d?"""
import mlx.core as mx

HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""
SRC = """
  // one simdgroup: C[16x32] = A[16x16] * B[16x32]; frag layout per MLX BaseNAXFrag
  const ushort lane = thread_index_in_simdgroup;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++) {
    short r = fm + i * 8, c = fn + j;
    ca[i*4+j] = A[r*16 + c];
    cb[i*4+j] = B[r*32 + c];          // B frag n0: rows=k, cols=n[0..16)
    cb[8 + i*4+j] = B[r*32 + 16 + c]; // B frag n1
    cc[i*4+j] = 0.f; cc[8+i*4+j] = 0.f;
  }
  op.run(ca, cb, cc);
  for (short i = 0; i < 2; i++) for (short j = 0; j < 4; j++) {
    short r = fm + i * 8, c = fn + j;
    C[r*32 + c] = cc[i*4+j];
    C[r*32 + 16 + c] = cc[8+i*4+j];
  }
"""
k = mx.fast.metal_kernel(name="nax_smoke", input_names=["A", "B"], output_names=["C"],
                         source=SRC, header=HEADER)
A = mx.random.normal((16, 16)).astype(mx.float16)
B = mx.random.normal((16, 32)).astype(mx.float16)
(C,) = k(inputs=[A, B], grid=(32, 1, 1), threadgroup=(32, 1, 1),
         output_shapes=[(16, 32)], output_dtypes=[mx.float32])
ref = A.astype(mx.float32) @ B.astype(mx.float32)
print("max err", mx.abs(C - ref).max().item())
