// CUDA IPC + peer copy engine for cross-process expert weight migration.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <tuple>
#include <vector>

#define CHECK_CUDA(call)                                                        \
  do {                                                                          \
    cudaError_t cuda_err_ = (call);                                             \
    TORCH_CHECK(cuda_err_ == cudaSuccess, #call, ": ",                          \
                cudaGetErrorString(cuda_err_));                                 \
  } while (0)

namespace {
using IpcExport = std::tuple<std::vector<uint8_t>, int64_t>;
// (destination slot, device ordinal, source address, source slot, number
// of slots, source pool's byte offset in the allocation, source pool slots).
using CopyRun = std::array<int64_t, 7>;

IpcExport get_ipc_handle(const at::Tensor &pool) {
  TORCH_CHECK(pool.is_cuda() && pool.is_contiguous() && pool.numel() > 0,
              "weight pool must be a non-empty contiguous CUDA tensor");
  c10::cuda::CUDAGuard guard(pool.device());
  // CUDA exports the allocator's entire allocation. Peers need this tensor's
  // byte offset even when its PyTorch storage starts at tensor offset zero.
  size_t allocation_bytes = 0;
  void *base = c10::cuda::CUDACachingAllocator::getBaseAllocation(
      pool.storage().data_ptr().get(), &allocation_bytes);
  auto offset = reinterpret_cast<uintptr_t>(pool.data_ptr()) -
                reinterpret_cast<uintptr_t>(base);
  TORCH_CHECK(offset <= allocation_bytes &&
                  pool.nbytes() <= allocation_bytes - offset,
              "weight pool exceeds its CUDA allocation");
  cudaIpcMemHandle_t handle;
  CHECK_CUDA(cudaIpcGetMemHandle(&handle, base));
  const auto *raw = reinterpret_cast<const uint8_t *>(&handle);
  return {std::vector<uint8_t>(raw, raw + sizeof(handle)), offset};
}

std::vector<uint8_t> device_uuid(int device) {
  cudaDeviceProp properties;
  CHECK_CUDA(cudaGetDeviceProperties(&properties, device));
  const auto *bytes = reinterpret_cast<const uint8_t *>(properties.uuid.bytes);
  return std::vector<uint8_t>(bytes, bytes + sizeof(properties.uuid.bytes));
}

void enable_peer_access(int device, int peer_device) {
  if (device == peer_device) return;
  c10::cuda::CUDAGuard guard(device);
  cudaError_t status = cudaDeviceEnablePeerAccess(peer_device, 0);
  if (status == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return;
  }
  CHECK_CUDA(status);
}

int64_t open_ipc_handle(const std::vector<uint8_t> &blob, int device) {
  TORCH_CHECK(blob.size() == sizeof(cudaIpcMemHandle_t), "invalid IPC handle");
  c10::cuda::CUDAGuard guard(device);
  cudaIpcMemHandle_t handle;
  std::memcpy(&handle, blob.data(), sizeof(handle));
  void *base = nullptr;
  CHECK_CUDA(cudaIpcOpenMemHandle(&base, handle, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(base);
}

void close_ipc_handle(int64_t base, int device) {
  c10::cuda::CUDAGuard guard(device);
  CHECK_CUDA(cudaIpcCloseMemHandle(reinterpret_cast<void *>(base)));
}

void copy_expert_runs(const at::Tensor &pool, const std::vector<CopyRun> &runs,
                      int64_t stream_ptr) {
  TORCH_CHECK(pool.is_cuda() && pool.is_contiguous() && pool.dim() > 0 &&
                  pool.numel() > 0,
              "destination must be a non-empty contiguous CUDA slot pool");
  const auto dst_slots = pool.size(0);
  const auto slot_bytes = static_cast<int64_t>(pool.nbytes()) / dst_slots;
  // Validate every run before enqueuing any of them.
  for (const auto &[dst, peer, address, src, slots, offset, src_slots] : runs) {
    TORCH_CHECK(slots > 0 && dst >= 0 && src >= 0 && offset >= 0 && address,
                "invalid copy slot, length, or peer allocation");
    TORCH_CHECK(slots <= dst_slots && dst <= dst_slots - slots,
                "copy overruns destination slot pool");
    TORCH_CHECK(slots <= src_slots && src <= src_slots - slots,
                "copy overruns source slot pool");
    if (peer == pool.get_device()) {
      auto target = reinterpret_cast<uintptr_t>(pool.data_ptr()) + dst * slot_bytes;
      auto source = static_cast<uintptr_t>(address) + offset + src * slot_bytes;
      auto distance = target < source ? source - target : target - source;
      TORCH_CHECK(distance >= static_cast<uintptr_t>(slots * slot_bytes),
                  "local copy source and destination overlap");
    }
  }
  c10::cuda::CUDAGuard guard(pool.device());
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  for (const auto &[dst, peer, address, src, slots, offset, src_slots] : runs) {
    void *target = static_cast<char *>(pool.data_ptr()) + dst * slot_bytes;
    const void *source =
        reinterpret_cast<const char *>(address) + offset + src * slot_bytes;
    if (peer == pool.get_device()) {
      CHECK_CUDA(cudaMemcpyAsync(target, source, slots * slot_bytes,
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      CHECK_CUDA(cudaMemcpyPeerAsync(target, pool.get_device(), source, peer,
                                     slots * slot_bytes, stream));
    }
  }
}

__global__ void commit_kernel(int32_t *log2phy, const int32_t *new_log2phy,
                              int32_t *logcnt, const int32_t *new_logcnt,
                              int64_t n_entries, int64_t n_experts) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_entries) log2phy[i] = new_log2phy[i];
  if (i < n_experts) logcnt[i] = new_logcnt[i];
}

// Kernels on one stream are ordered, so graph replays on the caller's stream
// see either version of the table while retaining the same addresses.
void commit_routing_table(const at::Tensor &log2phy,
                          const at::Tensor &new_log2phy,
                          const at::Tensor &logcnt,
                          const at::Tensor &new_logcnt, int64_t stream_ptr) {
  TORCH_CHECK(log2phy.is_cuda(), "routing tables must be CUDA tensors");
  for (const auto *table : {&log2phy, &new_log2phy, &logcnt, &new_logcnt}) {
    TORCH_CHECK(table->device() == log2phy.device(),
                "routing tables must be on the same CUDA device");
    TORCH_CHECK(table->scalar_type() == at::kInt,
                "routing tables must be int32");
    TORCH_CHECK(table->is_contiguous(), "routing tables must be contiguous");
  }
  TORCH_CHECK(log2phy.sizes() == new_log2phy.sizes(), "log2phy shape mismatch");
  TORCH_CHECK(logcnt.sizes() == new_logcnt.sizes(), "logcnt shape mismatch");

  int64_t n_entries = log2phy.numel(), n_experts = logcnt.numel();
  int64_t n = std::max(n_entries, n_experts);
  if (n == 0) return;
  c10::cuda::CUDAGuard guard(log2phy.device());
  const int threads = 256;
  commit_kernel<<<(n + threads - 1) / threads, threads, 0,
                  reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      log2phy.data_ptr<int32_t>(), new_log2phy.data_ptr<int32_t>(),
      logcnt.data_ptr<int32_t>(), new_logcnt.data_ptr<int32_t>(), n_entries,
      n_experts);
  CHECK_CUDA(cudaGetLastError());
}
}  // namespace

at::Tensor indexed_swiglu(const at::Tensor &, const at::Tensor &, const at::Tensor &);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("indexed_swiglu", &indexed_swiglu);
  m.def("get_ipc_handle", &get_ipc_handle);
  m.def("device_uuid", &device_uuid);
  m.def("enable_peer_access", &enable_peer_access);
  m.def("open_ipc_handle", &open_ipc_handle);
  m.def("close_ipc_handle", &close_ipc_handle);
  m.def("copy_expert_runs", &copy_expert_runs);
  m.def("commit_routing_table", &commit_routing_table);
}
