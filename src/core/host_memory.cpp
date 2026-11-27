#include "core/host_memory.h"

namespace vyr {

HostSharedBuffer::HostSharedBuffer(const std::vector<Gpu*>& gpus, uint64_t bytes) {
  size_ = align_up(bytes, 64 * KiB);
  ptr_ = VirtualAlloc(nullptr, size_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!ptr_) fail("HostSharedBuffer: VirtualAlloc failed");
  int max_index = 0;
  for (auto* g : gpus) max_index = std::max(max_index, g->index());
  heaps_.resize(max_index + 1);
  res_.resize(max_index + 1);
  for (auto* g : gpus) {
    ComPtr<ID3D12Device3> d3;
    VYR_CHECK(g->device()->QueryInterface(IID_PPV_ARGS(&d3)));
    VYR_CHECK(d3->OpenExistingHeapFromAddress(ptr_, IID_PPV_ARGS(&heaps_[g->index()])));
    auto rd = buffer_desc(size_, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    VYR_CHECK(g->device()->CreatePlacedResource(heaps_[g->index()].Get(), 0, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                IID_PPV_ARGS(&res_[g->index()])));
  }
}

HostSharedBuffer::~HostSharedBuffer() {
  res_.clear();
  heaps_.clear();
  if (ptr_) VirtualFree(ptr_, 0, MEM_RELEASE);
}

}  // namespace vyr
