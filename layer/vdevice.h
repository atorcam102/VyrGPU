// VyrGPU layer - virtual D3D12 objects backed by one object per physical GPU.
#pragma once

#include "vyr_layer.h"

#include <intrin.h>
#include <shared_mutex>
#include <unordered_set>

namespace vyrl {

class VDevice;

// COM base: refcount, QueryInterface over a list of IIDs, ID3D12Object.
template <class I>
class VBase : public I {
 public:
  virtual ~VBase() = default;
  __declspec(noinline) HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
    if (!ppv) return E_POINTER;
    if (riid == IID_IVyrObject || riid == __uuidof(IUnknown) || supports(riid)) {
      *ppv = static_cast<I*>(this);
      AddRef();
      return S_OK;
    }
    if (IUnknown* phys = runtime_delegate(); phys && is_runtime_caller(_ReturnAddress())) {
      log_runtime_delegation(typeid(*this).name(), riid);
      return phys->QueryInterface(riid, ppv);
    }
    *ppv = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++ref_; }
  ULONG STDMETHODCALLTYPE Release() override {
    ULONG r = --ref_;
    if (r == 0) delete this;
    return r;
  }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID g, UINT* s, void* d) override { return pd_.get(g, s, d); }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID g, UINT s, const void* d) override { return pd_.set(g, s, d); }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID g, const IUnknown* p) override {
    return pd_.set_interface(g, p);
  }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR n) override {
    name_ = n ? n : L"";
    on_name();
    return S_OK;
  }

 protected:
  virtual bool supports(REFIID riid) = 0;
  virtual void on_name() {}
  // Physical GPU0 object answering runtime-internal interfaces (see vyr_layer.h).
  virtual IUnknown* runtime_delegate() { return nullptr; }
  std::atomic<ULONG> ref_{1};
  PrivateData pd_;
  std::wstring name_;
};

// Device child: keeps the virtual device alive.
template <class I>
class VChild : public VBase<I> {
 public:
  explicit VChild(VDevice* d);
  ~VChild() override;
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID riid, void** ppv) override;
  VDevice* vdev() const { return dev_; }

 protected:
  VDevice* dev_;
};

// Applies the debug name to every physical object as "<name> [gpuN]".
template <class T>
void name_all(const std::wstring& n, T* const* objs, int count) {
  for (int g = 0; g < count; ++g)
    if (objs[g]) objs[g]->SetName((n + L" [vyr gpu" + std::to_wstring(g) + L"]").c_str());
}

// ---------------------------------------------------------------------------
class VResource : public VChild<ID3D12Resource2> {
 public:
  VResource(VDevice* d, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& hp, D3D12_HEAP_FLAGS hf);
  ~VResource() override;
  HRESULT finish_init();  // registers VA, maps CPU-visible memory

  HRESULT STDMETHODCALLTYPE Map(UINT sub, const D3D12_RANGE* read, void** data) override;
  void STDMETHODCALLTYPE Unmap(UINT sub, const D3D12_RANGE* written) override;
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return va_[0]; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override;
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override;
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES* p, D3D12_HEAP_FLAGS* f) override;
  // ID3D12Resource1 / ID3D12Resource2
  HRESULT STDMETHODCALLTYPE GetProtectedResourceSession(REFIID riid, void** pp) override;
  D3D12_RESOURCE_DESC1 STDMETHODCALLTYPE GetDesc1() override;

  // Physical side
  ComPtr<ID3D12Resource> r[kMaxGpus];
  D3D12_GPU_VIRTUAL_ADDRESS va_[kMaxGpus] = {};
  D3D12_RESOURCE_DESC desc_;
  D3D12_HEAP_PROPERTIES heap_props_;
  D3D12_HEAP_FLAGS heap_flags_;
  bool upload_ = false, readback_ = false;
  void* mapped_[kMaxGpus] = {};
  uint8_t* shadow_ = nullptr;
  size_t shadow_size_ = 0;
  std::mutex shadow_mu_;
  // Only store boundaries where the writer changes. Before the first
  // boundary the source is GPU0. Protected by shadow_mu_.
  std::map<UINT64, int> readback_owners_;
  struct WriteRange {
    UINT64 offset, bytes;
    UINT64 row_pitch = 0, slice_pitch = 0;
    UINT rows = 1, slices = 1;
    bool fits(UINT64 capacity) const;
  };
  HRESULT mark_readback(const WriteRange& range, int gpu);
  bool swapchain_buffer_ = false;
  bool has_backbuffer_clients() const { return ref_.load() > 1; }  // one reference belongs to the swap chain
  // Real swap chain buffer when GPU0 renders into a VyrGPU-owned offscreen
  // copy (parallel presentation path); null when r[0] is the real buffer.
  ComPtr<ID3D12Resource> real_bb_;

  // Copies dirty shadow pages (write watch) to every physical copy.
  HRESULT sync_upload(uint64_t& bytes);

 protected:
  IUnknown* runtime_delegate() override { return r[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12Resource) || riid == __uuidof(ID3D12Resource1) || riid == __uuidof(ID3D12Resource2) ||
           riid == __uuidof(ID3D12Pageable) || riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
  void on_name() override;
};

class VHeap : public VChild<ID3D12Heap1> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12Heap> h[kMaxGpus];
  D3D12_HEAP_DESC desc_{};
  D3D12_HEAP_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
  HRESULT STDMETHODCALLTYPE GetProtectedResourceSession(REFIID, void** pp) override {
    if (pp) *pp = nullptr;
    return DXGI_ERROR_NOT_FOUND;  // protected sessions are not supported by VyrGPU
  }

 protected:
  IUnknown* runtime_delegate() override { return h[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12Heap) || riid == __uuidof(ID3D12Heap1) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

class VDescHeap : public VChild<ID3D12DescriptorHeap> {
 public:
  using VChild::VChild;
  ~VDescHeap() override;
  ComPtr<ID3D12DescriptorHeap> h[kMaxGpus];
  D3D12_DESCRIPTOR_HEAP_DESC desc_{};
  SIZE_T cpu_[kMaxGpus] = {};
  UINT64 gpu_[kMaxGpus] = {};
  UINT inc_[kMaxGpus] = {};
  D3D12_DESCRIPTOR_HEAP_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
  D3D12_CPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetCPUDescriptorHandleForHeapStart() override { return {cpu_[0]}; }
  D3D12_GPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetGPUDescriptorHandleForHeapStart() override { return {gpu_[0]}; }

 protected:
  IUnknown* runtime_delegate() override { return h[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12DescriptorHeap) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

class VRootSig : public VChild<ID3D12RootSignature> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12RootSignature> r[kMaxGpus];

 protected:
  IUnknown* runtime_delegate() override { return r[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12RootSignature) || riid == __uuidof(ID3D12DeviceChild) ||
           riid == __uuidof(ID3D12Object);
  }
};

class VPipeline : public VChild<ID3D12PipelineState> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12PipelineState> p[kMaxGpus];
  HRESULT STDMETHODCALLTYPE GetCachedBlob(ID3DBlob** b) override { return p[0]->GetCachedBlob(b); }

 protected:
  IUnknown* runtime_delegate() override { return p[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12PipelineState) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

class VAllocator : public VChild<ID3D12CommandAllocator> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12CommandAllocator> a[kMaxGpus];
  HRESULT STDMETHODCALLTYPE Reset() override;

 protected:
  IUnknown* runtime_delegate() override { return a[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12CommandAllocator) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

class VQueryHeap : public VChild<ID3D12QueryHeap> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12QueryHeap> q[kMaxGpus];
  // GPUs that received the latest submitted EndQuery for each index.
  std::vector<uint32_t> submitted_on;

 protected:
  IUnknown* runtime_delegate() override { return q[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12QueryHeap) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

class VCmdSig : public VChild<ID3D12CommandSignature> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12CommandSignature> s[kMaxGpus];

 protected:
  IUnknown* runtime_delegate() override { return s[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12CommandSignature) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

// Virtual fence: one physical fence per GPU, all advanced in lock step by
// virtual queue signals; the completed value is the minimum over GPUs.
class VFence : public VChild<ID3D12Fence1> {
 public:
  using VChild::VChild;
  ComPtr<ID3D12Fence> f[kMaxGpus];
  D3D12_FENCE_FLAGS flags_ = D3D12_FENCE_FLAG_NONE;
  D3D12_FENCE_FLAGS STDMETHODCALLTYPE GetCreationFlags() override { return flags_; }
  UINT64 STDMETHODCALLTYPE GetCompletedValue() override;
  HRESULT STDMETHODCALLTYPE SetEventOnCompletion(UINT64 v, HANDLE e) override;
  HRESULT STDMETHODCALLTYPE Signal(UINT64 v) override;

 protected:
  IUnknown* runtime_delegate() override { return f[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12Fence) || riid == __uuidof(ID3D12Fence1) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
};

class VSwapChain;

class VQueue : public VChild<ID3D12CommandQueue> {
 public:
  VQueue(VDevice* d, const D3D12_COMMAND_QUEUE_DESC& desc);
  ComPtr<ID3D12CommandQueue> q[kMaxGpus];
  D3D12_COMMAND_QUEUE_DESC desc_;
  // Presentation support (set when a swap chain is created on this queue).
  ComPtr<ID3D12CommandQueue> present_q;  // direct queue on GPU0 owning the real swap chain
  bool separate_present = false;          // present_q != q[0]: GPU0 renders offscreen
  ComPtr<ID3D12Fence> progress;  // GPU0 render queue -> dedicated present queue
  UINT64 progress_v = 0;
  std::mutex mu;

  // Per-GPU frame timing for adaptive AFR: a timestamp before the frame's
  // first submission and one after its last work (including the
  // cross-adapter copy for secondary GPUs), resolved to a readback ring.
  static constexpr int kTimerRing = 8;
  struct FrameTimer {
    ComPtr<ID3D12QueryHeap> heap;
    ComPtr<ID3D12Resource> rb;
    UINT64* rbp = nullptr;
    ComPtr<ID3D12CommandAllocator> alloc[kTimerRing * 2];
    ComPtr<ID3D12GraphicsCommandList> list[kTimerRing * 2];
    ComPtr<ID3D12Fence> fence;
    UINT64 fence_v = 0;
    UINT64 slot_fence[kTimerRing] = {};
    bool slot_pending[kTimerRing] = {};
    double freq = 0;
    int open_slot = -1;
    uint64_t next = 0;
  };
  FrameTimer timer[kMaxGpus];

  // AFR replay of data-moving commands on the GPUs that did not execute a
  // submission (see VList::replay_). Pooled lists, recycled by fence value.
  struct ReplaySlot {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    UINT64 done_at = 0;
  };
  std::vector<ReplaySlot> replay_pool[kMaxGpus];
  ComPtr<ID3D12Fence> replay_fence[kMaxGpus];
  UINT64 replay_v[kMaxGpus] = {};
  // ExecuteCommandLists has no error return. A partial submission must
  // prevent subsequent fence signals from reporting success on this queue.
  HRESULT submission_error = S_OK;  // protected by mu
  HRESULT replay_data(int g, UINT n, ID3D12CommandList* const* lists);
  bool timers_ready = false;  // timer operations run under mu
  void timer_begin(int g);
  void timer_end(int g);
  void timer_poll();

  void STDMETHODCALLTYPE UpdateTileMappings(ID3D12Resource*, UINT, const D3D12_TILED_RESOURCE_COORDINATE*,
                                            const D3D12_TILE_REGION_SIZE*, ID3D12Heap*, UINT,
                                            const D3D12_TILE_RANGE_FLAGS*, const UINT*, const UINT*,
                                            D3D12_TILE_MAPPING_FLAGS) override;
  void STDMETHODCALLTYPE CopyTileMappings(ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*, ID3D12Resource*,
                                          const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*,
                                          D3D12_TILE_MAPPING_FLAGS) override;
  void STDMETHODCALLTYPE ExecuteCommandLists(UINT n, ID3D12CommandList* const* lists) override;
  void STDMETHODCALLTYPE SetMarker(UINT m, const void* d, UINT s) override;
  void STDMETHODCALLTYPE BeginEvent(UINT m, const void* d, UINT s) override;
  void STDMETHODCALLTYPE EndEvent() override;
  HRESULT STDMETHODCALLTYPE Signal(ID3D12Fence* f, UINT64 v) override;
  HRESULT STDMETHODCALLTYPE Wait(ID3D12Fence* f, UINT64 v) override;
  HRESULT STDMETHODCALLTYPE GetTimestampFrequency(UINT64* f) override { return q[0]->GetTimestampFrequency(f); }
  HRESULT STDMETHODCALLTYPE GetClockCalibration(UINT64* g, UINT64* c) override { return q[0]->GetClockCalibration(g, c); }
  D3D12_COMMAND_QUEUE_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }

  HRESULT enable_presentation();
  HRESULT order_present();  // caller holds mu

 protected:
  IUnknown* runtime_delegate() override { return q[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12CommandQueue) || riid == __uuidof(ID3D12Pageable) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
  void on_name() override;
};

// ---------------------------------------------------------------------------
class VDevice : public VBase<ID3D12Device14> {
 public:
  explicit VDevice(std::vector<ComPtr<ID3D12Device>> devs);
  ~VDevice() override;

  int n() const { return n_; }
  ID3D12Device* d(int g) const { return dev_[g].Get(); }
  // Highest ID3D12DeviceN version exposed by every physical device.
  int version() const { return max_ver_; }
  // Physical device g as ID3D12DeviceN (null if that version is unavailable).
  template <class T>
  T* dv(int v, int g) const { return static_cast<T*>(ver_[v][g].Get()); }

  // ---- translation ------------------------------------------------------
  void register_va(VResource* r);
  void unregister_va(VResource* r);
  HRESULT mark_address_writer(D3D12_GPU_VIRTUAL_ADDRESS va0, int writer);
  D3D12_GPU_VIRTUAL_ADDRESS xlate_va(D3D12_GPU_VIRTUAL_ADDRESS va0, int g);
  void register_heap(VDescHeap* h);
  void unregister_heap(VDescHeap* h);
  D3D12_CPU_DESCRIPTOR_HANDLE xlate_cpu(D3D12_CPU_DESCRIPTOR_HANDLE h0, int g);
  D3D12_GPU_DESCRIPTOR_HANDLE xlate_gpu(D3D12_GPU_DESCRIPTOR_HANDLE h0, int g);

  // ---- upload shadows -----------------------------------------------------
  void register_upload(VResource* r);
  void unregister_upload(VResource* r);
  HRESULT sync_uploads();

  // ---- frame scheduling ---------------------------------------------------
  // Bitmask of physical GPUs that execute the next submission.
  uint32_t targets();
  HRESULT route_queries(UINT count, ID3D12CommandList* const* lists, bool readback_only, uint32_t& mask);
  uint32_t all_gpus() const { return (1u << n_) - 1; }
  int frame_gpu();
  void advance_frame(int gpu_used);
  // Adaptive AFR: measured GPU time of one frame on GPU g (seconds).
  void report_frame_cost(int g, double seconds);
  // Timestamps cost two extra submissions per frame: after warm-up only one
  // frame in eight is timed.
  bool timing_wanted() const {
    std::lock_guard lk(afr_mu_);
    for (int i = 0; i < n_; ++i)
      if (samples_[i] < 4) return true;
    return frame_ % 8 == 0;
  }
  bool presented_once() const { return presented_once_; }
  uint64_t frame() const { return frame_; }

  // ---- ID3D12Device -------------------------------------------------------
  UINT STDMETHODCALLTYPE GetNodeCount() override { return 1; }
  HRESULT STDMETHODCALLTYPE CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateCommandList(UINT, D3D12_COMMAND_LIST_TYPE, ID3D12CommandAllocator*,
                                              ID3D12PipelineState*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CheckFeatureSupport(D3D12_FEATURE, void*, UINT) override;
  HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID, void**) override;
  UINT STDMETHODCALLTYPE GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE t) override {
    return dev_[0]->GetDescriptorHandleIncrementSize(t);
  }
  HRESULT STDMETHODCALLTYPE CreateRootSignature(UINT, const void*, SIZE_T, REFIID, void**) override;
  void STDMETHODCALLTYPE CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE CreateShaderResourceView(ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE CreateUnorderedAccessView(ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*,
                                                   D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE CreateRenderTargetView(ID3D12Resource*, const D3D12_RENDER_TARGET_VIEW_DESC*,
                                                D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE CreateDepthStencilView(ID3D12Resource*, const D3D12_DEPTH_STENCIL_VIEW_DESC*,
                                                D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE CreateSampler(const D3D12_SAMPLER_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE CopyDescriptors(UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, UINT,
                                         const D3D12_CPU_DESCRIPTOR_HANDLE*, const UINT*, D3D12_DESCRIPTOR_HEAP_TYPE) override;
  void STDMETHODCALLTYPE CopyDescriptorsSimple(UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
                                               D3D12_DESCRIPTOR_HEAP_TYPE) override;
  D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo(UINT, UINT, const D3D12_RESOURCE_DESC*) override;
  D3D12_HEAP_PROPERTIES STDMETHODCALLTYPE GetCustomHeapProperties(UINT, D3D12_HEAP_TYPE) override;
  HRESULT STDMETHODCALLTYPE CreateCommittedResource(const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*,
                                                    D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateHeap(const D3D12_HEAP_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreatePlacedResource(ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES,
                                                 const D3D12_CLEAR_VALUE*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateReservedResource(const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*,
                                                   REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateSharedHandle(ID3D12DeviceChild*, const SECURITY_ATTRIBUTES*, DWORD, LPCWSTR, HANDLE*) override;
  HRESULT STDMETHODCALLTYPE OpenSharedHandle(HANDLE, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE OpenSharedHandleByName(LPCWSTR, DWORD, HANDLE*) override;
  HRESULT STDMETHODCALLTYPE MakeResident(UINT, ID3D12Pageable* const*) override;
  HRESULT STDMETHODCALLTYPE Evict(UINT, ID3D12Pageable* const*) override;
  HRESULT STDMETHODCALLTYPE CreateFence(UINT64, D3D12_FENCE_FLAGS, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE GetDeviceRemovedReason() override;
  void STDMETHODCALLTYPE GetCopyableFootprints(const D3D12_RESOURCE_DESC*, UINT, UINT, UINT64,
                                               D3D12_PLACED_SUBRESOURCE_FOOTPRINT*, UINT*, UINT64*, UINT64*) override;
  HRESULT STDMETHODCALLTYPE CreateQueryHeap(const D3D12_QUERY_HEAP_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE SetStablePowerState(BOOL) override;
  HRESULT STDMETHODCALLTYPE CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC*, ID3D12RootSignature*, REFIID,
                                                   void**) override;
  void STDMETHODCALLTYPE GetResourceTiling(ID3D12Resource*, UINT*, D3D12_PACKED_MIP_INFO*, D3D12_TILE_SHAPE*, UINT*, UINT,
                                           D3D12_SUBRESOURCE_TILING*) override;
  LUID STDMETHODCALLTYPE GetAdapterLuid() override;

  // ---- ID3D12Device1 .. ID3D12Device14 (vdevice_ext.cpp) -----------------------
  HRESULT STDMETHODCALLTYPE CreatePipelineLibrary(const void*, SIZE_T, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE SetEventOnMultipleFenceCompletion(ID3D12Fence* const*, const UINT64*, UINT,
                                                              D3D12_MULTIPLE_FENCE_WAIT_FLAGS, HANDLE) override;
  HRESULT STDMETHODCALLTYPE SetResidencyPriority(UINT, ID3D12Pageable* const*, const D3D12_RESIDENCY_PRIORITY*) override;
  HRESULT STDMETHODCALLTYPE CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE OpenExistingHeapFromAddress(const void*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE OpenExistingHeapFromFileMapping(HANDLE, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE EnqueueMakeResident(D3D12_RESIDENCY_FLAGS, UINT, ID3D12Pageable* const*, ID3D12Fence*,
                                                UINT64) override;
  HRESULT STDMETHODCALLTYPE CreateCommandList1(UINT, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_FLAGS, REFIID,
                                               void**) override;
  HRESULT STDMETHODCALLTYPE CreateProtectedResourceSession(const D3D12_PROTECTED_RESOURCE_SESSION_DESC*, REFIID,
                                                           void**) override;
  HRESULT STDMETHODCALLTYPE CreateCommittedResource1(const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*,
                                                     D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*,
                                                     ID3D12ProtectedResourceSession*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateHeap1(const D3D12_HEAP_DESC*, ID3D12ProtectedResourceSession*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateReservedResource1(const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*,
                                                    ID3D12ProtectedResourceSession*, REFIID, void**) override;
  D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo1(UINT, UINT, const D3D12_RESOURCE_DESC*,
                                                                              D3D12_RESOURCE_ALLOCATION_INFO1*) override;
  HRESULT STDMETHODCALLTYPE CreateLifetimeTracker(ID3D12LifetimeOwner*, REFIID, void**) override;
  void STDMETHODCALLTYPE RemoveDevice() override;
  HRESULT STDMETHODCALLTYPE EnumerateMetaCommands(UINT*, D3D12_META_COMMAND_DESC*) override;
  HRESULT STDMETHODCALLTYPE EnumerateMetaCommandParameters(REFGUID, D3D12_META_COMMAND_PARAMETER_STAGE, UINT*, UINT*,
                                                           D3D12_META_COMMAND_PARAMETER_DESC*) override;
  HRESULT STDMETHODCALLTYPE CreateMetaCommand(REFGUID, UINT, const void*, SIZE_T, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateStateObject(const D3D12_STATE_OBJECT_DESC*, REFIID, void**) override;
  void STDMETHODCALLTYPE GetRaytracingAccelerationStructurePrebuildInfo(
      const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS*,
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO*) override;
  D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS STDMETHODCALLTYPE CheckDriverMatchingIdentifier(
      D3D12_SERIALIZED_DATA_TYPE, const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER*) override;
  HRESULT STDMETHODCALLTYPE SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE, D3D12_MEASUREMENTS_ACTION, HANDLE,
                                                        BOOL*) override;
  HRESULT STDMETHODCALLTYPE AddToStateObject(const D3D12_STATE_OBJECT_DESC*, ID3D12StateObject*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateProtectedResourceSession1(const D3D12_PROTECTED_RESOURCE_SESSION_DESC1*, REFIID,
                                                            void**) override;
  D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo2(UINT, UINT, const D3D12_RESOURCE_DESC1*,
                                                                              D3D12_RESOURCE_ALLOCATION_INFO1*) override;
  HRESULT STDMETHODCALLTYPE CreateCommittedResource2(const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC1*,
                                                     D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*,
                                                     ID3D12ProtectedResourceSession*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreatePlacedResource1(ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC1*, D3D12_RESOURCE_STATES,
                                                  const D3D12_CLEAR_VALUE*, REFIID, void**) override;
  void STDMETHODCALLTYPE CreateSamplerFeedbackUnorderedAccessView(ID3D12Resource*, ID3D12Resource*,
                                                                  D3D12_CPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE GetCopyableFootprints1(const D3D12_RESOURCE_DESC1*, UINT, UINT, UINT64,
                                                D3D12_PLACED_SUBRESOURCE_FOOTPRINT*, UINT*, UINT64*, UINT64*) override;
  HRESULT STDMETHODCALLTYPE CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAGS, D3D12_SHADER_CACHE_CONTROL_FLAGS) override;
  HRESULT STDMETHODCALLTYPE CreateCommandQueue1(const D3D12_COMMAND_QUEUE_DESC*, REFIID, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateCommittedResource3(const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC1*,
                                                     D3D12_BARRIER_LAYOUT, const D3D12_CLEAR_VALUE*,
                                                     ID3D12ProtectedResourceSession*, UINT32, const DXGI_FORMAT*, REFIID,
                                                     void**) override;
  HRESULT STDMETHODCALLTYPE CreatePlacedResource2(ID3D12Heap*, UINT64, const D3D12_RESOURCE_DESC1*, D3D12_BARRIER_LAYOUT,
                                                  const D3D12_CLEAR_VALUE*, UINT32, const DXGI_FORMAT*, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateReservedResource2(const D3D12_RESOURCE_DESC*, D3D12_BARRIER_LAYOUT, const D3D12_CLEAR_VALUE*,
                                                    ID3D12ProtectedResourceSession*, UINT32, const DXGI_FORMAT*, REFIID,
                                                    void**) override;
  void STDMETHODCALLTYPE CreateSampler2(const D3D12_SAMPLER_DESC2*, D3D12_CPU_DESCRIPTOR_HANDLE) override;
  D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo3(UINT, UINT, const D3D12_RESOURCE_DESC1*,
                                                                              const UINT32*, const DXGI_FORMAT* const*,
                                                                              D3D12_RESOURCE_ALLOCATION_INFO1*) override;
  HRESULT STDMETHODCALLTYPE OpenExistingHeapFromAddress1(const void*, SIZE_T, REFIID, void**) override;
  HRESULT STDMETHODCALLTYPE CreateRootSignatureFromSubobjectInLibrary(UINT, const void*, SIZE_T, LPCWSTR, REFIID,
                                                                      void**) override;

  // Shared tail of every resource creation path.
  HRESULT finish_resource(VResource* o, HRESULT hr, REFIID riid, void** ppv);

  // Logs removal reason and DRED data (breadcrumbs, page fault) per GPU.
  void report_removal(const char* where);

  // Creates the GPU-g copy of a swap chain back buffer (GPU0 uses the real one).
  HRESULT wrap_backbuffer(ComPtr<ID3D12Resource> real, bool offscreen_gpu0, VResource** out);

 protected:
  IUnknown* runtime_delegate() override { return dev_[0].Get(); }
  bool supports(REFIID riid) override;

 private:
  int n_;
  int max_ver_ = 0;
  std::vector<ComPtr<ID3D12Device>> dev_;
  ComPtr<IUnknown> ver_[15][kMaxGpus];
  std::shared_mutex va_mu_, heap_mu_;
  std::multimap<UINT64, VResource*> va_map_;
  UINT64 largest_buffer_ = 0;
  template <class Visit>
  void visit_address(D3D12_GPU_VIRTUAL_ADDRESS va0, Visit visit);
  std::map<SIZE_T, VDescHeap*> cpu_map_;
  std::map<UINT64, VDescHeap*> gpu_map_;
  std::mutex upload_mu_;
  std::mutex query_mu_;
  std::unordered_set<VResource*> uploads_;
  std::atomic<uint64_t> frame_{0};
  std::atomic<bool> presented_once_{false};
  // A device can have multiple queues, each with its own submission lock.
  mutable std::mutex afr_mu_;
  double cost_[kMaxGpus] = {};
  int samples_[kMaxGpus] = {};
  double acc_[kMaxGpus] = {};
  int cur_gpu_ = 0;
  // Throughput feedback: secondary shares are scaled by alpha_, tuned by
  // hill climbing on the measured present rate (captures in-order
  // presentation, frame-latency limits and link costs that per-GPU GPU
  // timestamps cannot see).
  double alpha_ = 1.0, best_alpha_ = 1.0, best_fps_ = 0, step_ = 0.15;
  int dir_ = -1;
  uint64_t win_frames_ = 0;
  double win_t0_ = 0;
  std::atomic<uint32_t> logged_unsupported_{0};
};

// Unwrap helpers (application objects are always VyrGPU wrappers).
template <class V, class I>
inline V* V_(I* p) {
  return static_cast<V*>(p);
}

// ---------------------------------------------------------------------------
template <class I>
VChild<I>::VChild(VDevice* d) : dev_(d) {
  dev_->AddRef();
}
template <class I>
VChild<I>::~VChild() {
  dev_->Release();
}
template <class I>
HRESULT VChild<I>::GetDevice(REFIID riid, void** ppv) {
  return dev_->QueryInterface(riid, ppv);
}

// factory: when the application uses ID3D12DeviceFactory, the physical
// devices are created through it (same Agility SDK runtime as the app).
HRESULT create_vdevice(IUnknown* vadapter, D3D_FEATURE_LEVEL fl, REFIID riid, void** ppv,
                       ID3D12DeviceFactory* factory = nullptr);
// Replaces the D3D12GetInterface result *pp by a VyrGPU wrapper for
// CLSID_D3D12SDKConfiguration and CLSID_D3D12DeviceFactory.
HRESULT wrap_d3d12_interface(REFCLSID clsid, REFIID riid, void** pp);

}  // namespace vyrl
