// VyrGPU - verifiable compute kernels used by the feasibility tests.
//
// All kernels operate on raw buffers bound as root UAVs and use grid-stride
// loops. A binding can address up to 4 GiB using 32-bit byte offsets.
#pragma once

#include "core/gpu.h"

namespace vyr {

enum class Kernel : int {
  Fill = 0,      // dst[w] = pattern_word(base + w, seed)
  Verify,        // counts mismatches vs pattern and accumulates a checksum
  HashWork,      // compute bound: dst[i] = iterate(mix32, src[i] or index, iters)
  Axpy,          // memory bound: dst[i] = src[i] * 3 + dst[i] (uint arithmetic)
  ReduceSum,     // out[0] += sum(src)   (mod 2^32)
  Count
};

struct KernelArgs {
  uint32_t c[8] = {};
};

class ComputeKernels {
 public:
  explicit ComputeKernels(Gpu& gpu);

  // Records the kernel into `list`. Bind aligned raw UAVs large enough for
  // the specified words. Vector kernels take a vector count in c[0] and
  // zero to three remaining words in c[4]. Empty ranges record no work.
  void dispatch(ID3D12GraphicsCommandList* list, Kernel k, D3D12_GPU_VIRTUAL_ADDRESS u0,
                D3D12_GPU_VIRTUAL_ADDRESS u1, const KernelArgs& args, uint32_t work_items) const;

  // Convenience wrappers ---------------------------------------------------
  // The pattern uses 64-bit logical indices, including for partial vectors.
  void fill(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst, uint64_t nwords, uint64_t base_word,
            uint32_t seed) const;
  // Accumulates mismatches and the sum of words mod 2^32. With count_words,
  // the caller must provide a third uint32_t for the number of words read.
  void verify(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS src, D3D12_GPU_VIRTUAL_ADDRESS result,
              uint64_t nwords, uint64_t base_word, uint32_t seed, bool count_words = false) const;
  // If src == 0 the generated index (base plus offset) must fit in uint32_t.
  void hash_work(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst, D3D12_GPU_VIRTUAL_ADDRESS src,
                 uint64_t n, uint64_t base_index, uint32_t iters) const;
  // dst[i] = iterate(dst[i] ^ src[i], iters)
  void hash_pair(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst_inout, D3D12_GPU_VIRTUAL_ADDRESS src,
                 uint64_t n, uint32_t iters) const;
  void axpy(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst, D3D12_GPU_VIRTUAL_ADDRESS src,
            uint64_t n) const;
  void reduce_sum(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS src, D3D12_GPU_VIRTUAL_ADDRESS out,
                  uint64_t n) const;

  Gpu& gpu() const { return gpu_; }

 private:
  Gpu& gpu_;
  ComPtr<ID3D12RootSignature> root_;
  ComPtr<ID3D12PipelineState> pso_[static_cast<int>(Kernel::Count)];
};

// CPU reference of the HashWork kernel.
uint32_t hash_work_ref(uint32_t input, uint32_t iters);

// GPU timestamp helper (direct or compute queue).
class GpuTimer {
 public:
  GpuTimer(Gpu& gpu, Queue& queue, uint32_t max_queries = 256);
  // Each resolve consumes a fresh batch. Stamp every index in [0, count)
  // before resolving, in any order. Stamping again invalidates prior reads.
  void stamp(ID3D12GraphicsCommandList* l, uint32_t idx);
  void resolve(ID3D12GraphicsCommandList* l, uint32_t count);
  // Seconds between two stamps (call after the list completed).
  double seconds(uint32_t a, uint32_t b);

 private:
  ComPtr<ID3D12QueryHeap> heap_;
  ComPtr<ID3D12Resource> readback_;
  std::vector<uint8_t> stamped_;
  uint32_t resolved_ = 0;
  double freq_;
};

}  // namespace vyr
