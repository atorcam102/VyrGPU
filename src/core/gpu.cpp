#include "core/gpu.h"

namespace vyr {

// ---------------------------------------------------------------------------
Queue::Queue(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, const wchar_t* name) : type_(type) {
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = type;
  VYR_CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)));
  VYR_CHECK(queue_->SetName(name));
  VYR_CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)));
}

Queue::~Queue() {
  if (fence_ && queue_) {
    try { flush(); } catch (...) {}
  }
}

uint64_t Queue::signal() {
  std::lock_guard<std::mutex> lk(mu_);
  if (next_ == UINT64_MAX) fail("Queue::signal: exhausted fence values");
  uint64_t v = next_;
  VYR_CHECK(queue_->Signal(fence_.Get(), v));
  ++next_;
  return v;
}

static bool fence_reached(ID3D12Fence* fence, uint64_t value) {
  const uint64_t done = fence->GetCompletedValue();
  if (done == UINT64_MAX) fail("Device removed while checking GPU completion");
  return done >= value;
}

void wait_for_fence(ID3D12Fence* fence, uint64_t value) {
  if (value == UINT64_MAX) fail("Invalid GPU fence target");
  if (fence_reached(fence, value)) return;
  // A null event blocks this caller without sharing an event or holding
  // the mutex that another thread needs to issue the matching signal.
  VYR_CHECK(fence->SetEventOnCompletion(value, nullptr));
  if (!fence_reached(fence, value)) fail("GPU fence wait returned before completion");
}

bool Queue::completed(uint64_t value) const {
  return fence_reached(fence_.Get(), value);
}

void Queue::wait_cpu(uint64_t value) {
  wait_for_fence(fence_.Get(), value);
}

uint64_t Queue::timestamp_frequency() const {
  UINT64 f = 0;
  VYR_CHECK(queue_->GetTimestampFrequency(&f));
  return f;
}

// ---------------------------------------------------------------------------
CmdContext::CmdContext(ID3D12Device* device, Queue& queue) : queue_(queue) {
  VYR_CHECK(device->CreateCommandAllocator(queue.type(), IID_PPV_ARGS(&alloc_)));
  VYR_CHECK(device->CreateCommandList(0, queue.type(), alloc_.Get(), nullptr, IID_PPV_ARGS(&list_)));
}

uint64_t CmdContext::submit() {
  if (!open_) fail("CmdContext::submit called on closed list");
  VYR_CHECK(list_->Close());
  ID3D12CommandList* lists[] = {list_.Get()};
  queue_.get()->ExecuteCommandLists(1, lists);
  last_ = queue_.signal();
  open_ = false;
  return last_;
}

void CmdContext::begin() {
  if (open_) return;
  queue_.wait_cpu(last_);
  VYR_CHECK(alloc_->Reset());
  VYR_CHECK(list_->Reset(alloc_.Get(), nullptr));
  open_ = true;
}

// ---------------------------------------------------------------------------
Gpu::Gpu(int index, ComPtr<IDXGIAdapter4> adapter) : index_(index), adapter_(std::move(adapter)) {
  VYR_CHECK(adapter_->GetDesc3(&desc_));
  name_ = narrow(desc_.Description);
  VYR_CHECK(D3D12CreateDevice(adapter_.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)));
  direct_ = std::make_unique<Queue>(device_.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT, L"vyr.direct");
  compute_ = std::make_unique<Queue>(device_.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE, L"vyr.compute");
  copy_ = std::make_unique<Queue>(device_.Get(), D3D12_COMMAND_LIST_TYPE_COPY, L"vyr.copy");
  pci_ = query_pci_info(desc_.AdapterLuid, desc_.VendorId);
  D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
  if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)))) uma_ = arch.UMA;
}

ComPtr<ID3D12Resource> Gpu::create_sysmem_buffer(uint64_t size) {
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_CUSTOM;
  hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
  hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
  auto rd = buffer_desc(size);
  ComPtr<ID3D12Resource> r;
  VYR_CHECK(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                             IID_PPV_ARGS(&r)));
  return r;
}

MemoryInfo Gpu::memory_info() const {
  DXGI_QUERY_VIDEO_MEMORY_INFO l{}, n{};
  VYR_CHECK(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &l));
  VYR_CHECK(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &n));
  return {l.Budget, l.CurrentUsage, n.Budget, n.CurrentUsage};
}

ComPtr<ID3D12Resource> Gpu::create_buffer(uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                                          D3D12_RESOURCE_STATES state, HRESULT* out_hr) {
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = heap;
  auto rd = buffer_desc(size, flags);
  if (heap == D3D12_HEAP_TYPE_UPLOAD) state = D3D12_RESOURCE_STATE_GENERIC_READ;
  if (heap == D3D12_HEAP_TYPE_READBACK) state = D3D12_RESOURCE_STATE_COPY_DEST;
  ComPtr<ID3D12Resource> r;
  HRESULT hr = device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r));
  if (out_hr) { *out_hr = hr; return SUCCEEDED(hr) ? r : nullptr; }
  VYR_CHECK(hr);
  return r;
}

// ---------------------------------------------------------------------------
std::vector<std::unique_ptr<Gpu>> enumerate_gpus(bool verbose, bool include_uma) {
  ComPtr<IDXGIFactory6> factory;
  VYR_CHECK(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
  std::vector<std::unique_ptr<Gpu>> out;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter4> a;
    HRESULT hr = factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a));
    if (hr == DXGI_ERROR_NOT_FOUND) break;
    VYR_CHECK(hr);
    DXGI_ADAPTER_DESC3 d{};
    VYR_CHECK(a->GetDesc3(&d));
    if (d.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE) continue;
    if (FAILED(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr))) continue;
    auto g = std::make_unique<Gpu>(static_cast<int>(out.size()), a);
    if (g->is_uma() && !include_uma) {
      if (verbose) std::printf("[skip] %s (UMA adapter, no dedicated VRAM)\n", g->name().c_str());
      continue;
    }
    out.push_back(std::move(g));
    if (verbose) {
      auto& g = *out.back();
      std::printf("[gpu%d] %s  VRAM %s  PCIe %s\n", g.index(), g.name().c_str(),
                  fmt_bytes(g.dedicated_vram()).c_str(), g.pci().link_string().c_str());
    }
  }
  return out;
}

bool ensure_gpus_idle(const std::vector<std::unique_ptr<Gpu>>& gpus, bool allow_busy, double wait_s, int threshold) {
  double t0 = now_sec();
  for (;;) {
    bool idle = true;
    std::string report;
    for (auto& g : gpus) {
      int u = gpu_utilization(g->pci(), g->desc().VendorId);
      report += "gpu" + std::to_string(g->index()) + "=" + (u < 0 ? std::string("?") : std::to_string(u) + "%") + " ";
      if (u > threshold) idle = false;
    }
    if (idle) {
      std::printf("GPU utilisation before measuring: %s(idle)\n", report.c_str());
      return true;
    }
    if (allow_busy) {
      std::printf("WARNING: GPUs busy (%s) - results will be contaminated (--allow-busy)\n", report.c_str());
      return true;
    }
    if (now_sec() - t0 > wait_s) {
      std::fprintf(stderr, "GPUs busy with other processes (%s): refusing to benchmark. Close the GPU workload or pass --allow-busy.\n",
                   report.c_str());
      return false;
    }
    Sleep(1000);
  }
}

D3D12_RESOURCE_DESC buffer_desc(uint64_t size, D3D12_RESOURCE_FLAGS flags) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = size;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_UNKNOWN;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  d.Flags = flags;
  return d;
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  return b;
}

D3D12_RESOURCE_BARRIER uav_barrier(ID3D12Resource* r) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.UAV.pResource = r;
  return b;
}

}  // namespace vyr
