// VyrGPU - logical resource space.
//
// A single 64-bit logical address space whose pages are backed by memory on
// any physical GPU. This is the user-mode prototype of the "one logical
// device" memory model: callers address memory by logical offset, and the
// space resolves each range to (physical GPU, resource, offset) segments.
// Work is then scheduled on the GPU that owns the data ("compute follows
// data"), which avoids recurrent PCIe transfers.
#pragma once

#include "core/gpu.h"
#include "core/topology.h"

#include <functional>
#include <stdexcept>

namespace vyr {

// Only a page allocation that returns E_OUTOFMEMORY is a capacity signal.
// Device removal, host errors and invalid requests must still abort a probe.
struct PageOutOfMemory : std::runtime_error {
  PageOutOfMemory(size_t gpu, const std::string& message) : std::runtime_error(message), gpu(gpu) {}
  size_t gpu;
};

enum class Placement {
  FillInOrder,   // fill GPU0 up to its limit, then GPU1, ... (primary first)
  Proportional,  // spread proportionally to each GPU's limit
  Interleave,    // round robin page by page
};

struct Page {
  uint64_t logical = 0;  // logical byte offset of the page
  uint64_t size = 0;
  int gpu = -1;          // owner (primary copy)
  ComPtr<ID3D12Resource> res;
  std::vector<std::pair<int, ComPtr<ID3D12Resource>>> replicas;  // read-only copies on other GPUs
};

struct Segment {
  uint64_t logical;   // logical start of the segment
  uint64_t length;
  int gpu;
  ID3D12Resource* res;
  uint64_t offset;    // byte offset inside res
  size_t page_index;
};

struct SpaceStats {
  uint64_t virtual_bytes = 0;                 // logical address space mapped
  std::vector<uint64_t> allocated_per_gpu;    // bytes of primary pages per GPU
  std::vector<uint64_t> replicated_per_gpu;   // bytes of replicas per GPU
};

class LogicalSpace {
 public:
  LogicalSpace(std::vector<Gpu*> gpus, uint64_t page_bytes = 256 * MiB);
  LogicalSpace(const LogicalSpace&) = delete;
  LogicalSpace& operator=(const LogicalSpace&) = delete;

  // Append a range rounded up to 64 KiB. Smaller pages can use a GPU's
  // remaining aligned capacity. A failed allocation leaves the space intact.
  // The most recent successful allocation's limits cover owners and replicas.
  uint64_t allocate(uint64_t size, Placement policy, const std::vector<uint64_t>& limit_per_gpu);

  void for_each_segment(uint64_t addr, uint64_t size, const std::function<void(const Segment&)>& fn) const;

  // Each range is checked before any transfer. Writes drop replicas of
  // touched pages. A device failure can still interrupt a valid transfer.
  void write(uint64_t addr, const void* src, uint64_t size);
  void read(uint64_t addr, void* dst, uint64_t size);

  // Create or refresh one read-only replica via the owner -> gpu channel.
  void replicate(size_t idx, int gpu, CrossAdapterChannel& ch);

  const std::vector<Page>& pages() const { return pages_; }
  const std::vector<Gpu*>& gpus() const { return gpus_; }
  uint64_t size() const { return end_; }
  uint64_t page_bytes() const { return page_bytes_; }
  SpaceStats stats() const;
  void release();

 private:
  std::vector<Gpu*> gpus_;
  uint64_t page_bytes_;
  uint64_t end_ = 0;
  std::vector<Page> pages_;
  std::vector<uint64_t> used_, limits_;
};

}  // namespace vyr
