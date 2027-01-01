// VyrGPU - physical GPU abstraction on top of D3D12.
//
// Each physical adapter is driven through the vendor's official D3D12 user
// mode driver. VyrGPU never talks to the hardware directly: it only orchestrates
// several unmodified D3D12 devices.
#pragma once

#include "core/common.h"
#include "core/pci.h"

#include <memory>
#include <mutex>

namespace vyr {

// Internal counters reserve UINT64_MAX for device removal.
void wait_for_fence(ID3D12Fence* fence, uint64_t value);

// A D3D12 command queue plus a monotonically increasing fence.
class Queue {
 public:
  Queue(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, const wchar_t* name);
  ~Queue();
  Queue(const Queue&) = delete;
  Queue& operator=(const Queue&) = delete;

  ID3D12CommandQueue* get() const { return queue_.Get(); }
  D3D12_COMMAND_LIST_TYPE type() const { return type_; }
  ID3D12Fence* fence() const { return fence_.Get(); }

  uint64_t signal();
  void wait_cpu(uint64_t value);
  void flush() { wait_cpu(signal()); }
  bool completed(uint64_t value) const;
  // GPU-side wait on another fence (may belong to another queue of the same device).
  void wait_gpu(ID3D12Fence* f, uint64_t v) { VYR_CHECK(queue_->Wait(f, v)); }
  uint64_t timestamp_frequency() const;

 private:
  ComPtr<ID3D12CommandQueue> queue_;
  ComPtr<ID3D12Fence> fence_;
  D3D12_COMMAND_LIST_TYPE type_;
  uint64_t next_ = 1;
  std::mutex mu_;
};

// Simple command recording context bound to one queue: record, submit, wait.
class CmdContext {
 public:
  CmdContext(ID3D12Device* device, Queue& queue);
  ID3D12GraphicsCommandList* list() const { return list_.Get(); }
  ID3D12GraphicsCommandList* operator->() const { return list_.Get(); }
  // Closes and submits; returns fence value. The context is re-opened only
  // once the previous submission has completed (see begin()).
  uint64_t submit();
  void begin();  // waits for previous submission then resets allocator/list
  void submit_and_wait() { queue_.wait_cpu(submit()); }
  Queue& queue() { return queue_; }

 private:
  Queue& queue_;
  ComPtr<ID3D12CommandAllocator> alloc_;
  ComPtr<ID3D12GraphicsCommandList> list_;
  uint64_t last_ = 0;
  bool open_ = true;
};

struct MemoryInfo {
  uint64_t local_budget = 0, local_usage = 0;        // dedicated video memory segment
  uint64_t nonlocal_budget = 0, nonlocal_usage = 0;  // system memory visible to the GPU
};

class Gpu {
 public:
  Gpu(int index, ComPtr<IDXGIAdapter4> adapter);

  int index() const { return index_; }
  const std::string& name() const { return name_; }
  ID3D12Device* device() const { return device_.Get(); }
  IDXGIAdapter4* adapter() const { return adapter_.Get(); }
  const DXGI_ADAPTER_DESC3& desc() const { return desc_; }
  LUID luid() const { return desc_.AdapterLuid; }
  uint64_t dedicated_vram() const { return desc_.DedicatedVideoMemory; }
  const PciInfo& pci() const { return pci_; }
  PciInfo& pci() { return pci_; }
  bool is_uma() const { return uma_; }

  Queue& direct() { return *direct_; }
  Queue& compute() { return *compute_; }
  Queue& copy() { return *copy_; }

  MemoryInfo memory_info() const;

  ComPtr<ID3D12Resource> create_buffer(uint64_t size, D3D12_HEAP_TYPE heap,
                                       D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
                                       D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON,
                                       HRESULT* out_hr = nullptr);
  // Buffer guaranteed to live in system memory (CUSTOM heap, L0 pool,
  // write-back CPU pages). Used to measure true host<->device PCIe traffic:
  // drivers may place UPLOAD heaps in CPU-visible VRAM (resizable BAR).
  ComPtr<ID3D12Resource> create_sysmem_buffer(uint64_t size);

 private:
  int index_;
  std::string name_;
  ComPtr<IDXGIAdapter4> adapter_;
  DXGI_ADAPTER_DESC3 desc_{};
  ComPtr<ID3D12Device> device_;
  PciInfo pci_;
  bool uma_ = false;
  std::unique_ptr<Queue> direct_, compute_, copy_;
};

// Enumerates every hardware D3D12 adapter (software adapters are skipped),
// ordered by DXGI preference for high performance.
// UMA adapters (integrated GPUs sharing system memory) are skipped unless
// include_uma is set: they add no physical VRAM to the aggregate.
std::vector<std::unique_ptr<Gpu>> enumerate_gpus(bool verbose = true, bool include_uma = false);

// Benchmark hygiene: refuses to measure while another process keeps a GPU
// busy (e.g. a game), unless allow_busy. Waits up to wait_s for idle.
bool ensure_gpus_idle(const std::vector<std::unique_ptr<Gpu>>& gpus, bool allow_busy, double wait_s = 30.0,
                      int threshold_pct = 15);

D3D12_RESOURCE_DESC buffer_desc(uint64_t size, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE);
D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after);
D3D12_RESOURCE_BARRIER uav_barrier(ID3D12Resource* r = nullptr);

}  // namespace vyr
