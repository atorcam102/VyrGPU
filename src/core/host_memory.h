// VyrGPU - host memory shared by every physical GPU.
//
// A single page-aligned host allocation is imported into each D3D12 device
// with ID3D12Device3::OpenExistingHeapFromAddress, so every GPU can DMA
// directly to/from the same bytes (the D3D12 equivalent of pinned memory
// mapped into several devices). No intermediate per-GPU copies are needed.
#pragma once

#include "core/gpu.h"

namespace vyr {

class HostSharedBuffer {
 public:
  HostSharedBuffer(const std::vector<Gpu*>& gpus, uint64_t bytes);
  ~HostSharedBuffer();
  HostSharedBuffer(const HostSharedBuffer&) = delete;
  HostSharedBuffer& operator=(const HostSharedBuffer&) = delete;

  void* data() const { return ptr_; }
  template <typename T> T* as() const { return static_cast<T*>(ptr_); }
  uint64_t size() const { return size_; }
  ID3D12Resource* resource(int gpu) const { return res_.at(gpu).Get(); }

 private:
  void* ptr_ = nullptr;
  uint64_t size_ = 0;
  std::vector<ComPtr<ID3D12Heap>> heaps_;
  std::vector<ComPtr<ID3D12Resource>> res_;
};

}  // namespace vyr
