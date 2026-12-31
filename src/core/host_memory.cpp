#include "core/host_memory.h"

namespace vyr {

HostSharedBuffer::HostSharedBuffer(const std::vector<Gpu*>& gpus, uint64_t bytes) {
  if (!bytes || gpus.empty()) fail("HostSharedBuffer: a size and at least one GPU are required");
  size_t count = 0;
  for (auto* g : gpus) {
    if (!g || g->index() < 0) fail("HostSharedBuffer: invalid GPU");
    count = std::max(count, size_t(g->index()) + 1);
  }
  heaps_.resize(count);
  res_.resize(count);
  size_ = align_up(bytes, 64 * KiB);
  ptr_.reset(VirtualAlloc(nullptr, size_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
  if (!ptr_) fail("HostSharedBuffer: VirtualAlloc failed");
  for (auto* g : gpus) {
    if (heaps_[g->index()]) fail("HostSharedBuffer: duplicate GPU index");
    ComPtr<ID3D12Device3> d3;
    VYR_CHECK(g->device()->QueryInterface(IID_PPV_ARGS(&d3)));
    VYR_CHECK(d3->OpenExistingHeapFromAddress(data(), IID_PPV_ARGS(&heaps_[g->index()])));
    auto rd = buffer_desc(size_, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    VYR_CHECK(g->device()->CreatePlacedResource(heaps_[g->index()].Get(), 0, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                IID_PPV_ARGS(&res_[g->index()])));
  }
}

}  // namespace vyr
