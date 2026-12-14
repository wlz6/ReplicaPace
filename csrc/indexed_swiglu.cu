// Batched GEMV over the original expert pool, with one device pointer per token.
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/Exceptions.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/silu.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {
// Rebuild the pointer lists inside the graph so every replay sees the current
// routes. The gate and up matrices are adjacent and use one combined GEMV.
__global__ void build_pointers(void **ptr, const int64_t *slots, int64_t n,
                               int64_t capacity, int64_t h, int64_t m, int bytes,
                               char *pool, char *x, char *pair, char *act, char *y) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t slot = slots[i];
  CUDA_KERNEL_ASSERT(slot >= 0 && slot < capacity);
  char *weight = pool + slot * 3 * m * h * bytes;
  ptr[i]       = weight;
  ptr[n+i]     = x + i * h * bytes;
  ptr[2*n+i]   = pair + i * 2 * m * bytes;
  ptr[3*n+i]   = weight + 2 * m * h * bytes;
  ptr[4*n+i]   = act + i * m * bytes;
  ptr[5*n+i]   = y + i * h * bytes;
}
}  // namespace

at::Tensor indexed_swiglu(const at::Tensor &x, const at::Tensor &pool,
                          const at::Tensor &slots) {
  TORCH_CHECK(x.is_cuda() && pool.device() == x.device() && slots.device() == x.device(),
              "expected all inputs on one CUDA device");
  TORCH_CHECK(x.dim() == 2 && pool.dim() == 4 && pool.size(1) == 3 &&
              pool.size(3) == x.size(1) && slots.dim() == 1 && slots.size(0) == x.size(0),
              "expected [T,H], [S,3,M,H] and [T] inputs");
  TORCH_CHECK(x.is_contiguous() && pool.is_contiguous() && slots.is_contiguous() &&
              slots.scalar_type() == at::kLong && pool.scalar_type() == x.scalar_type() &&
              (x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16),
              "expected contiguous fp32/bf16 inputs with int64 slot indices");
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t n = x.size(0), h = x.size(1), m = pool.size(2);
  TORCH_CHECK(n <= INT_MAX && h > 0 && h <= INT_MAX && m > 0 && m <= INT_MAX / 2,
              "unsupported batched GEMV dimensions");
  auto y = at::empty({n, h}, x.options());
  if (n == 0) return y;
  auto pair = at::empty({n, 2 * m}, x.options());
  auto act = at::empty({n, m}, x.options());
  auto pointers = at::empty({6, n}, slots.options());
  auto ptr = reinterpret_cast<void **>(pointers.data_ptr());
  build_pointers<<<(n + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      ptr, slots.data_ptr<int64_t>(), n, pool.size(0), h, m, x.element_size(),
      static_cast<char *>(pool.data_ptr()), static_cast<char *>(x.data_ptr()),
      static_cast<char *>(pair.data_ptr()), static_cast<char *>(act.data_ptr()),
      static_cast<char *>(y.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto handle = at::cuda::getCurrentCUDABlasHandle();
  auto type = x.scalar_type() == at::kFloat ? CUDA_R_32F : CUDA_R_16BF;
  const float alpha = 1, beta = 0;
  // cuBLAS views each row-major [M,H] matrix as column-major [H,M].
  TORCH_CUDABLAS_CHECK(cublasGemmBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, 2*m, 1, h, &alpha,
      ptr, type, h, ptr+n, type, h, &beta, ptr+2*n, type, 2*m, n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  at::silu_out(act, pair.narrow(1, 0, m));
  act.mul_(pair.narrow(1, m, m));
  TORCH_CUDABLAS_CHECK(cublasGemmBatchedEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, h, 1, m, &alpha,
      ptr+3*n, type, h, ptr+4*n, type, m, &beta, ptr+5*n, type, h, n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  return y;
}
