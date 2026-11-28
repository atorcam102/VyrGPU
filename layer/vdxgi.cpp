// VyrGPU layer - DXGI virtualisation: factory, "VyrGPU Virtual Graphics
// Adapter" and swap chain with cross-adapter frame compositing.
#include "vdevice.h"

#include <intrin.h>

#include <cstring>

namespace vyrl {

template <class I>
class DBase : public I {
 public:
  virtual ~DBase() = default;
  __declspec(noinline) HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
    if (!ppv) return E_POINTER;
    if (riid == IID_IVyrObject || riid == __uuidof(IUnknown) || riid == __uuidof(IDXGIObject) || supports(riid)) {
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
    if (!r) delete this;
    return r;
  }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID g, UINT s, const void* d) override { return pd_.set(g, s, d); }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID g, const IUnknown* p) override { return pd_.set_interface(g, p); }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID g, UINT* s, void* d) override { return pd_.get(g, s, d); }

 protected:
  virtual bool supports(REFIID riid) = 0;
  virtual IUnknown* runtime_delegate() { return nullptr; }
  std::atomic<ULONG> ref_{1};
  PrivateData pd_;
};

// ===========================================================================
class VAdapter : public DBase<IDXGIAdapter4> {
 public:
  explicit VAdapter(IDXGIFactory* parent) : parent_(parent) {}
  HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** pp) override { return parent_->QueryInterface(riid, pp); }
  HRESULT STDMETHODCALLTYPE EnumOutputs(UINT o, IDXGIOutput** pp) override { return primary()->EnumOutputs(o, pp); }
  HRESULT STDMETHODCALLTYPE GetDesc(DXGI_ADAPTER_DESC* d) override {
    DXGI_ADAPTER_DESC3 d3;
    GetDesc3(&d3);
    std::memcpy(d->Description, d3.Description, sizeof(d->Description));
    d->VendorId = d3.VendorId;
    d->DeviceId = d3.DeviceId;
    d->SubSysId = d3.SubSysId;
    d->Revision = d3.Revision;
    d->DedicatedVideoMemory = d3.DedicatedVideoMemory;
    d->DedicatedSystemMemory = d3.DedicatedSystemMemory;
    d->SharedSystemMemory = d3.SharedSystemMemory;
    d->AdapterLuid = d3.AdapterLuid;
    return S_OK;
  }
  HRESULT STDMETHODCALLTYPE CheckInterfaceSupport(REFGUID g, LARGE_INTEGER* v) override {
    return primary()->CheckInterfaceSupport(g, v);
  }
  HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_ADAPTER_DESC1* d) override {
    DXGI_ADAPTER_DESC d0;
    GetDesc(&d0);
    std::memcpy(d, &d0, sizeof(d0));
    d->Flags = 0;
    return S_OK;
  }
  HRESULT STDMETHODCALLTYPE GetDesc2(DXGI_ADAPTER_DESC2* d) override {
    DXGI_ADAPTER_DESC3 d3;
    GetDesc3(&d3);
    std::memcpy(d->Description, d3.Description, sizeof(d->Description));
    d->VendorId = d3.VendorId;
    d->DeviceId = d3.DeviceId;
    d->SubSysId = d3.SubSysId;
    d->Revision = d3.Revision;
    d->DedicatedVideoMemory = d3.DedicatedVideoMemory;
    d->DedicatedSystemMemory = d3.DedicatedSystemMemory;
    d->SharedSystemMemory = d3.SharedSystemMemory;
    d->AdapterLuid = d3.AdapterLuid;
    d->Flags = 0;
    d->GraphicsPreemptionGranularity = d3.GraphicsPreemptionGranularity;
    d->ComputePreemptionGranularity = d3.ComputePreemptionGranularity;
    return S_OK;
  }
  HRESULT STDMETHODCALLTYPE RegisterHardwareContentProtectionTeardownStatusEvent(HANDLE e, DWORD* c) override {
    return primary()->RegisterHardwareContentProtectionTeardownStatusEvent(e, c);
  }
  void STDMETHODCALLTYPE UnregisterHardwareContentProtectionTeardownStatus(DWORD c) override {
    primary()->UnregisterHardwareContentProtectionTeardownStatus(c);
  }
  HRESULT STDMETHODCALLTYPE QueryVideoMemoryInfo(UINT node, DXGI_MEMORY_SEGMENT_GROUP grp,
                                                 DXGI_QUERY_VIDEO_MEMORY_INFO* info) override {
    // The virtual adapter's memory is the sum of every physical GPU.
    DXGI_QUERY_VIDEO_MEMORY_INFO sum{};
    for (auto& a : physical().adapters) {
      DXGI_QUERY_VIDEO_MEMORY_INFO i{};
      if (SUCCEEDED(a->QueryVideoMemoryInfo(node, grp, &i))) {
        sum.Budget += i.Budget;
        sum.CurrentUsage += i.CurrentUsage;
        sum.AvailableForReservation += i.AvailableForReservation;
        sum.CurrentReservation += i.CurrentReservation;
      }
    }
    *info = sum;
    return S_OK;
  }
  HRESULT STDMETHODCALLTYPE SetVideoMemoryReservation(UINT node, DXGI_MEMORY_SEGMENT_GROUP grp, UINT64 r) override {
    // QueryVideoMemoryInfo reports the sum of every GPU, so applications ask
    // for up to the summed AvailableForReservation (Unreal Engine 5 does).
    // Split the request in proportion to each GPU's own reservable memory;
    // sending it all to GPU0 exceeds GPU0's limit and fails with E_INVALIDARG.
    auto& as = physical().adapters;
    std::vector<UINT64> avail(as.size(), 0);
    UINT64 total = 0;
    for (size_t i = 0; i < as.size(); ++i) {
      DXGI_QUERY_VIDEO_MEMORY_INFO q{};
      if (SUCCEEDED(as[i]->QueryVideoMemoryInfo(node, grp, &q))) avail[i] = q.AvailableForReservation;
      total += avail[i];
    }
    if (r > total) return E_INVALIDARG;
    UINT64 left = r;
    for (size_t i = 0; i < as.size(); ++i) {
      UINT64 part = i + 1 == as.size() ? left : total ? UINT64(double(r) * double(avail[i]) / double(total)) : 0;
      part = std::min({part, avail[i], left});
      HRESULT hr = as[i]->SetVideoMemoryReservation(node, grp, part);
      if (FAILED(hr)) return hr;
      left -= part;
    }
    return S_OK;
  }
  HRESULT STDMETHODCALLTYPE RegisterVideoMemoryBudgetChangeNotificationEvent(HANDLE e, DWORD* c) override {
    return primary()->RegisterVideoMemoryBudgetChangeNotificationEvent(e, c);
  }
  void STDMETHODCALLTYPE UnregisterVideoMemoryBudgetChangeNotification(DWORD c) override {
    primary()->UnregisterVideoMemoryBudgetChangeNotification(c);
  }
  HRESULT STDMETHODCALLTYPE GetDesc3(DXGI_ADAPTER_DESC3* d) override {
    auto& ps = physical();
    *d = ps.descs[0];
    wcscpy_s(d->Description, L"VyrGPU Virtual Graphics Adapter");
    d->VendorId = 0x5659;  // not a PCI vendor: applications take generic code paths
    d->DeviceId = 0x0001;
    d->SubSysId = 0;
    d->Revision = 1;
    d->DedicatedVideoMemory = 0;
    for (auto& x : ps.descs) d->DedicatedVideoMemory += x.DedicatedVideoMemory;
    d->AdapterLuid = ps.virtual_luid;
    d->Flags = DXGI_ADAPTER_FLAG3_NONE;
    return S_OK;
  }

 protected:
  IUnknown* runtime_delegate() override { return physical().adapters[0].Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(IDXGIAdapter) || riid == __uuidof(IDXGIAdapter1) || riid == __uuidof(IDXGIAdapter2) ||
           riid == __uuidof(IDXGIAdapter3) || riid == __uuidof(IDXGIAdapter4);
  }

 private:
  IDXGIAdapter4* primary() { return physical().adapters[0].Get(); }
  ComPtr<IDXGIFactory> parent_;
};

// ===========================================================================
// Native mode: a physical adapter whose GetParent returns the counting
// factory. Engines such as Unreal create their swap chains through
// adapter->GetParent(); without this wrapper those swap chains bypass the
// layer and native frames are not counted.
class PassAdapter : public DBase<IDXGIAdapter4> {
 public:
  PassAdapter(ComPtr<IDXGIAdapter4> r, IDXGIFactory* parent) : r_(r), parent_(parent) {}
  IDXGIAdapter4* real() { return r_.Get(); }
  HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** pp) override { return parent_->QueryInterface(riid, pp); }
  HRESULT STDMETHODCALLTYPE EnumOutputs(UINT o, IDXGIOutput** pp) override { return r_->EnumOutputs(o, pp); }
  HRESULT STDMETHODCALLTYPE GetDesc(DXGI_ADAPTER_DESC* d) override { return r_->GetDesc(d); }
  HRESULT STDMETHODCALLTYPE CheckInterfaceSupport(REFGUID g, LARGE_INTEGER* v) override {
    return r_->CheckInterfaceSupport(g, v);
  }
  HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_ADAPTER_DESC1* d) override { return r_->GetDesc1(d); }
  HRESULT STDMETHODCALLTYPE GetDesc2(DXGI_ADAPTER_DESC2* d) override { return r_->GetDesc2(d); }
  HRESULT STDMETHODCALLTYPE RegisterHardwareContentProtectionTeardownStatusEvent(HANDLE e, DWORD* c) override {
    return r_->RegisterHardwareContentProtectionTeardownStatusEvent(e, c);
  }
  void STDMETHODCALLTYPE UnregisterHardwareContentProtectionTeardownStatus(DWORD c) override {
    r_->UnregisterHardwareContentProtectionTeardownStatus(c);
  }
  HRESULT STDMETHODCALLTYPE QueryVideoMemoryInfo(UINT n, DXGI_MEMORY_SEGMENT_GROUP g,
                                                 DXGI_QUERY_VIDEO_MEMORY_INFO* i) override {
    return r_->QueryVideoMemoryInfo(n, g, i);
  }
  HRESULT STDMETHODCALLTYPE SetVideoMemoryReservation(UINT n, DXGI_MEMORY_SEGMENT_GROUP g, UINT64 v) override {
    return r_->SetVideoMemoryReservation(n, g, v);
  }
  HRESULT STDMETHODCALLTYPE RegisterVideoMemoryBudgetChangeNotificationEvent(HANDLE e, DWORD* c) override {
    return r_->RegisterVideoMemoryBudgetChangeNotificationEvent(e, c);
  }
  void STDMETHODCALLTYPE UnregisterVideoMemoryBudgetChangeNotification(DWORD c) override {
    r_->UnregisterVideoMemoryBudgetChangeNotification(c);
  }
  HRESULT STDMETHODCALLTYPE GetDesc3(DXGI_ADAPTER_DESC3* d) override { return r_->GetDesc3(d); }

 protected:
  IUnknown* runtime_delegate() override { return r_.Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(IDXGIAdapter) || riid == __uuidof(IDXGIAdapter1) || riid == __uuidof(IDXGIAdapter2) ||
           riid == __uuidof(IDXGIAdapter3) || riid == __uuidof(IDXGIAdapter4);
  }

 private:
  ComPtr<IDXGIAdapter4> r_;
  ComPtr<IDXGIFactory> parent_;
};

IUnknown* native_adapter_of(IUnknown* a) {
  // dynamic_cast only on VyrGPU wrappers: RTTI lookup on a foreign COM object reads its vtable and crashes.
  auto* p = a && is_vyr(a) ? dynamic_cast<PassAdapter*>(a) : nullptr;
  return p ? p->real() : a;
}

// ===========================================================================
// VYR_TEARING benchmark knob. Without tearing, a flip-model swap chain caps
// the frame rate at the display refresh, which hides any difference between
// configurations. DXGI requires ALLOW_TEARING at creation and on every
// ResizeBuffers, and rejects DXGI_PRESENT_ALLOW_TEARING in exclusive
// full-screen mode and with a non-zero sync interval.
struct Tearing {
  bool on = false;
  BOOL exclusive = FALSE;
  explicit Tearing(IDXGISwapChain1* sc) {
    DXGI_SWAP_CHAIN_DESC1 d{};
    if (config().tearing && SUCCEEDED(sc->GetDesc1(&d))) on = (d.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0;
  }
  UINT resize_flags(UINT fl) const { return on ? fl | DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : fl; }
  UINT present_flags(UINT sync, UINT fl) {
    if (sync != last_sync) {
      // A frame-rate cap is often the application's own sync interval; logging
      // it explains measurements that stop at the display refresh.
      VLOG("present sync interval %u, flags 0x%x, tearing %d", sync, fl, int(on && sync == 0 && !exclusive));
      last_sync = sync;
    }
    return on && sync == 0 && !exclusive ? fl | DXGI_PRESENT_ALLOW_TEARING : fl;
  }
  UINT last_sync = ~0u;
};

static bool tearing_wanted(IDXGIFactory5* f, DXGI_SWAP_EFFECT e) {
  if (!config().tearing) return false;
  if (e != DXGI_SWAP_EFFECT_FLIP_DISCARD && e != DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL) return false;
  BOOL ok = FALSE;
  return SUCCEEDED(f->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &ok, sizeof(ok))) && ok;
}

// ===========================================================================
class VSwapChain : public DBase<IDXGISwapChain4> {
 public:
  VSwapChain(ComPtr<IDXGISwapChain4> real, VQueue* q, IDXGIFactory* f)
      : real_(real), q_(q), factory_(f), tear_(real.Get()) {
    q_->AddRef();
    dev_ = q_->vdev();
    dev_->AddRef();
    DXGI_SWAP_CHAIN_DESC1 d{};
    real_->GetDesc1(&d);
    bufs_.assign(d.BufferCount, nullptr);
    VLOG("swap chain created: %ux%u, %u buffers, format %d, tearing %d", d.Width, d.Height, d.BufferCount,
         int(d.Format), int(tear_.on));
  }
  ~VSwapChain() override {
    drain();
    release_buffers();
    q_->Release();
    dev_->Release();
  }

  // ---- IDXGIObject / DeviceSubObject
  HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** pp) override { return factory_->QueryInterface(riid, pp); }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID riid, void** pp) override { return q_->QueryInterface(riid, pp); }

  // ---- IDXGISwapChain
  HRESULT STDMETHODCALLTYPE Present(UINT sync, UINT flags) override {
    if (flags & DXGI_PRESENT_TEST) return real_->Present(sync, flags);
    int g = before_present();
    maybe_capture(g);
    note_present();
    HRESULT hr = real_->Present(sync, tear_.present_flags(sync, flags));
    if (FAILED(hr)) dev_->report_removal("Present");
    dev_->advance_frame(g);
    return hr;
  }
  HRESULT STDMETHODCALLTYPE GetBuffer(UINT i, REFIID riid, void** pp) override {
    if (i >= bufs_.size()) return DXGI_ERROR_INVALID_CALL;
    if (!bufs_[i]) {
      ComPtr<ID3D12Resource> r;
      HRESULT hr = real_->GetBuffer(i, IID_PPV_ARGS(&r));
      if (FAILED(hr)) return hr;
      bufs_[i] = dev_->wrap_backbuffer(r, q_->separate_present);
    }
    return bufs_[i]->QueryInterface(riid, pp);
  }
  HRESULT STDMETHODCALLTYPE SetFullscreenState(BOOL f, IDXGIOutput* o) override {
    HRESULT hr = real_->SetFullscreenState(f, o);
    if (SUCCEEDED(hr)) tear_.exclusive = f;
    return hr;
  }
  HRESULT STDMETHODCALLTYPE GetFullscreenState(BOOL* f, IDXGIOutput** o) override { return real_->GetFullscreenState(f, o); }
  HRESULT STDMETHODCALLTYPE GetDesc(DXGI_SWAP_CHAIN_DESC* d) override { return real_->GetDesc(d); }
  HRESULT STDMETHODCALLTYPE ResizeBuffers(UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl) override {
    drain();
    release_buffers();
    HRESULT hr = real_->ResizeBuffers(n, w, h, f, tear_.resize_flags(fl));
    reset_after_resize();
    return hr;
  }
  HRESULT STDMETHODCALLTYPE ResizeTarget(const DXGI_MODE_DESC* p) override { return real_->ResizeTarget(p); }
  HRESULT STDMETHODCALLTYPE GetContainingOutput(IDXGIOutput** o) override { return real_->GetContainingOutput(o); }
  HRESULT STDMETHODCALLTYPE GetFrameStatistics(DXGI_FRAME_STATISTICS* s) override { return real_->GetFrameStatistics(s); }
  HRESULT STDMETHODCALLTYPE GetLastPresentCount(UINT* c) override { return real_->GetLastPresentCount(c); }
  // ---- IDXGISwapChain1
  HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_SWAP_CHAIN_DESC1* d) override { return real_->GetDesc1(d); }
  HRESULT STDMETHODCALLTYPE GetFullscreenDesc(DXGI_SWAP_CHAIN_FULLSCREEN_DESC* d) override {
    return real_->GetFullscreenDesc(d);
  }
  HRESULT STDMETHODCALLTYPE GetHwnd(HWND* h) override { return real_->GetHwnd(h); }
  HRESULT STDMETHODCALLTYPE GetCoreWindow(REFIID r, void** p) override { return real_->GetCoreWindow(r, p); }
  HRESULT STDMETHODCALLTYPE Present1(UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p) override {
    if (flags & DXGI_PRESENT_TEST) return real_->Present1(sync, flags, p);
    int g = before_present();
    maybe_capture(g);
    note_present();
    HRESULT hr = real_->Present1(sync, tear_.present_flags(sync, flags), p);
    dev_->advance_frame(g);
    return hr;
  }
  BOOL STDMETHODCALLTYPE IsTemporaryMonoSupported() override { return real_->IsTemporaryMonoSupported(); }
  HRESULT STDMETHODCALLTYPE GetRestrictToOutput(IDXGIOutput** o) override { return real_->GetRestrictToOutput(o); }
  HRESULT STDMETHODCALLTYPE SetBackgroundColor(const DXGI_RGBA* c) override { return real_->SetBackgroundColor(c); }
  HRESULT STDMETHODCALLTYPE GetBackgroundColor(DXGI_RGBA* c) override { return real_->GetBackgroundColor(c); }
  HRESULT STDMETHODCALLTYPE SetRotation(DXGI_MODE_ROTATION r) override { return real_->SetRotation(r); }
  HRESULT STDMETHODCALLTYPE GetRotation(DXGI_MODE_ROTATION* r) override { return real_->GetRotation(r); }
  // ---- IDXGISwapChain2
  HRESULT STDMETHODCALLTYPE SetSourceSize(UINT w, UINT h) override { return real_->SetSourceSize(w, h); }
  HRESULT STDMETHODCALLTYPE GetSourceSize(UINT* w, UINT* h) override { return real_->GetSourceSize(w, h); }
  HRESULT STDMETHODCALLTYPE SetMaximumFrameLatency(UINT l) override { return real_->SetMaximumFrameLatency(l); }
  HRESULT STDMETHODCALLTYPE GetMaximumFrameLatency(UINT* l) override { return real_->GetMaximumFrameLatency(l); }
  HANDLE STDMETHODCALLTYPE GetFrameLatencyWaitableObject() override { return real_->GetFrameLatencyWaitableObject(); }
  HRESULT STDMETHODCALLTYPE SetMatrixTransform(const DXGI_MATRIX_3X2_F* m) override { return real_->SetMatrixTransform(m); }
  HRESULT STDMETHODCALLTYPE GetMatrixTransform(DXGI_MATRIX_3X2_F* m) override { return real_->GetMatrixTransform(m); }
  // ---- IDXGISwapChain3
  UINT STDMETHODCALLTYPE GetCurrentBackBufferIndex() override { return real_->GetCurrentBackBufferIndex(); }
  HRESULT STDMETHODCALLTYPE CheckColorSpaceSupport(DXGI_COLOR_SPACE_TYPE c, UINT* s) override {
    return real_->CheckColorSpaceSupport(c, s);
  }
  HRESULT STDMETHODCALLTYPE SetColorSpace1(DXGI_COLOR_SPACE_TYPE c) override { return real_->SetColorSpace1(c); }
  HRESULT STDMETHODCALLTYPE ResizeBuffers1(UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl, const UINT* masks,
                                           IUnknown* const* queues) override {
    drain();
    release_buffers();
    UINT count = n ? n : UINT(bufs_.size());
    std::vector<IUnknown*> pq(count, q_->present_q.Get());
    std::vector<UINT> pm(count, 1);
    HRESULT hr = real_->ResizeBuffers1(n, w, h, f, tear_.resize_flags(fl), masks ? pm.data() : nullptr,
                                       queues ? pq.data() : nullptr);
    reset_after_resize();
    return hr;
  }
  // ---- IDXGISwapChain4
  HRESULT STDMETHODCALLTYPE SetHDRMetaData(DXGI_HDR_METADATA_TYPE t, UINT s, void* m) override {
    return real_->SetHDRMetaData(t, s, m);
  }

 protected:
  IUnknown* runtime_delegate() override { return real_.Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(IDXGIDeviceSubObject) || riid == __uuidof(IDXGISwapChain) ||
           riid == __uuidof(IDXGISwapChain1) || riid == __uuidof(IDXGISwapChain2) || riid == __uuidof(IDXGISwapChain3) ||
           riid == __uuidof(IDXGISwapChain4);
  }

 private:
  // Composite path state for one secondary GPU.
  struct Slot {
    ComPtr<ID3D12Resource> buf_src, buf_dst;  // same cross-adapter memory seen from GPU g and GPU0
    ComPtr<ID3D12CommandAllocator> alloc_src, alloc_dst;
    ComPtr<ID3D12GraphicsCommandList> list_src, list_dst;
    UINT64 last_use = 0;
  };
  struct Link {
    bool ready = false;
    ComPtr<ID3D12Heap> heap0, heapg;
    Slot slots[2];
    ComPtr<ID3D12Fence> x_g, x_0;        // GPU g -> GPU0 "copied to staging"
    ComPtr<ID3D12Fence> done_0, done_g;  // GPU0 -> GPU g "staging consumed"
    UINT64 xv = 0, dv = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT64 k = 0;
  };

  void release_buffers() {
    for (auto*& b : bufs_)
      if (b) { b->Release(); b = nullptr; }
  }
  void reset_after_resize() {
    DXGI_SWAP_CHAIN_DESC1 d{};
    real_->GetDesc1(&d);
    bufs_.assign(d.BufferCount, nullptr);
    for (auto& l : links_) l = Link{};
  }
  void drain() {
    // Wait for every physical queue (and the present queue) to go idle.
    for (int g = 0; g < dev_->n(); ++g) wait_queue(dev_->d(g), q_->q[g].Get());
    if (q_->present_q) wait_queue(dev_->d(0), q_->present_q.Get());
  }
  static void wait_queue(ID3D12Device* d, ID3D12CommandQueue* q) {
    ComPtr<ID3D12Fence> f;
    d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f));
    q->Signal(f.Get(), 1);
    HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    f->SetEventOnCompletion(1, e);
    WaitForSingleObject(e, INFINITE);
    CloseHandle(e);
  }

  bool init_link(int g, ID3D12Resource* bb0) {
    Link& L = links_[g];
    if (L.ready) return true;
    ID3D12Device* d0 = dev_->d(0);
    ID3D12Device* dg = dev_->d(g);
    D3D12_RESOURCE_DESC bd = bb0->GetDesc();
    UINT64 total = 0;
    d0->GetCopyableFootprints(&bd, 0, 1, 0, &L.fp, nullptr, nullptr, &total);
    UINT64 slot = (total + 65535) & ~65535ull;
    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = slot * 2;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER;
    if (FAILED(d0->CreateHeap(&hd, IID_PPV_ARGS(&L.heap0)))) return false;
    HANDLE h = nullptr;
    d0->CreateSharedHandle(L.heap0.Get(), nullptr, GENERIC_ALL, nullptr, &h);
    HRESULT hr = dg->OpenSharedHandle(h, IID_PPV_ARGS(&L.heapg));
    CloseHandle(h);
    if (FAILED(hr)) return false;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = slot;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    for (int s = 0; s < 2; ++s) {
      Slot& S = L.slots[s];
      d0->CreatePlacedResource(L.heap0.Get(), s * slot, &rd, D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr, IID_PPV_ARGS(&S.buf_dst));
      dg->CreatePlacedResource(L.heapg.Get(), s * slot, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&S.buf_src));
      dg->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&S.alloc_src));
      dg->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, S.alloc_src.Get(), nullptr, IID_PPV_ARGS(&S.list_src));
      S.list_src->Close();
      d0->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&S.alloc_dst));
      d0->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, S.alloc_dst.Get(), nullptr, IID_PPV_ARGS(&S.list_dst));
      S.list_dst->Close();
    }
    auto share = [&](ID3D12Device* a, ID3D12Device* b, ComPtr<ID3D12Fence>& fa, ComPtr<ID3D12Fence>& fb) {
      a->CreateFence(0, D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER, IID_PPV_ARGS(&fa));
      HANDLE fh = nullptr;
      a->CreateSharedHandle(fa.Get(), nullptr, GENERIC_ALL, nullptr, &fh);
      b->OpenSharedHandle(fh, IID_PPV_ARGS(&fb));
      CloseHandle(fh);
    };
    share(dg, d0, L.x_g, L.x_0);
    share(d0, dg, L.done_0, L.done_g);
    L.ready = L.x_0 && L.done_g;
    VLOG("cross-adapter composite link GPU%d -> GPU0 ready (%llu bytes per frame)", g, (unsigned long long)total);
    return L.ready;
  }

  static D3D12_RESOURCE_BARRIER tr(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition.pResource = r;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    x.Transition.Subresource = 0;
    return x;
  }

  // Returns the GPU that rendered the frame being presented, after queuing
  // whatever is needed so the image is in GPU0's real back buffer.
  int before_present() {
    std::lock_guard<std::mutex> lk(q_->mu);
    uint32_t mask = dev_->targets();
    int g = 0;
    if (!(mask & 1u)) {
      for (int i = 1; i < dev_->n(); ++i)
        if (mask & (1u << i)) { g = i; break; }
    }
    UINT idx = real_->GetCurrentBackBufferIndex();
    q_->timer_poll();
    if (g == 0) {
      q_->timer_end(0);
      // Present queue waits for GPU0's frame work.
      q_->q[0]->Signal(q_->progress[0].Get(), ++q_->progress_v[0]);
      q_->present_q->Wait(q_->progress[0].Get(), q_->progress_v[0]);
      if (q_->separate_present && bufs_[idx]) local_copy(bufs_[idx]);
      return 0;
    }
    ComPtr<ID3D12Resource> tmp;
    if (!bufs_[idx]) {
      // The app never fetched this buffer through us; nothing to composite.
      return g;
    }
    VResource* bb = bufs_[idx];
    if (!init_link(g, bb->real_bb_ ? bb->real_bb_.Get() : bb->r[0].Get())) {
      VLOG("composite link init failed; frame presented from GPU0 copy");
      return g;
    }
    Link& L = links_[g];
    Slot& S = L.slots[L.k++ % 2];
    // Slot reuse: make sure GPU0 consumed it (normally long done).
    if (S.last_use && L.done_0->GetCompletedValue() < S.last_use) {
      HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      L.done_0->SetEventOnCompletion(S.last_use, e);
      WaitForSingleObject(e, INFINITE);
      CloseHandle(e);
    }
    // GPU g: back buffer -> cross-adapter staging (row-major footprint).
    S.alloc_src->Reset();
    S.list_src->Reset(S.alloc_src.Get(), nullptr);
    auto b1 = tr(bb->r[g].Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    S.list_src->ResourceBarrier(1, &b1);
    D3D12_TEXTURE_COPY_LOCATION dst{S.buf_src.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = L.fp;
    D3D12_TEXTURE_COPY_LOCATION src{bb->r[g].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    S.list_src->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    auto b2 = tr(bb->r[g].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
    S.list_src->ResourceBarrier(1, &b2);
    S.list_src->Close();
    ID3D12CommandList* ls[] = {S.list_src.Get()};
    q_->q[g]->ExecuteCommandLists(1, ls);
    q_->timer_end(g);  // frame cost on GPU g includes the cross-adapter copy
    q_->q[g]->Signal(L.x_g.Get(), ++L.xv);
    // GPU0 present queue: staging -> real back buffer, then Present.
    q_->present_q->Wait(L.x_0.Get(), L.xv);
    S.alloc_dst->Reset();
    S.list_dst->Reset(S.alloc_dst.Get(), nullptr);
    ID3D12Resource* target = bb->real_bb_ ? bb->real_bb_.Get() : bb->r[0].Get();
    auto b3 = tr(target, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
    S.list_dst->ResourceBarrier(1, &b3);
    D3D12_TEXTURE_COPY_LOCATION d0{target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    d0.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION s0{S.buf_dst.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    s0.PlacedFootprint = L.fp;
    S.list_dst->CopyTextureRegion(&d0, 0, 0, 0, &s0, nullptr);
    auto b4 = tr(target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    S.list_dst->ResourceBarrier(1, &b4);
    S.list_dst->Close();
    ID3D12CommandList* ld[] = {S.list_dst.Get()};
    q_->present_q->ExecuteCommandLists(1, ld);
    q_->present_q->Signal(L.done_0.Get(), ++L.dv);
    S.last_use = L.dv;
    stats().composite_copies++;
    return g;
  }

  // GPU0 offscreen copy -> real back buffer on the present queue.
  struct LocalSlot {
    ComPtr<ID3D12CommandAllocator> a;
    ComPtr<ID3D12GraphicsCommandList> l;
    UINT64 last = 0;
  };
  LocalSlot local_[4];
  UINT64 local_k_ = 0, local_v_ = 0;
  ComPtr<ID3D12Fence> local_fence_;
  void local_copy(VResource* bb) {
    ID3D12Device* d0 = dev_->d(0);
    if (!local_fence_) {
      d0->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&local_fence_));
      for (auto& s : local_) {
        d0->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&s.a));
        d0->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s.a.Get(), nullptr, IID_PPV_ARGS(&s.l));
        s.l->Close();
      }
    }
    LocalSlot& s = local_[local_k_++ % 4];
    if (s.last && local_fence_->GetCompletedValue() < s.last) {
      HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      local_fence_->SetEventOnCompletion(s.last, e);
      WaitForSingleObject(e, INFINITE);
      CloseHandle(e);
    }
    s.a->Reset();
    s.l->Reset(s.a.Get(), nullptr);
    D3D12_RESOURCE_BARRIER b[2] = {tr(bb->r[0].Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                   tr(bb->real_bb_.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)};
    s.l->ResourceBarrier(2, b);
    s.l->CopyResource(bb->real_bb_.Get(), bb->r[0].Get());
    D3D12_RESOURCE_BARRIER c[2] = {tr(bb->r[0].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT),
                                   tr(bb->real_bb_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)};
    s.l->ResourceBarrier(2, c);
    s.l->Close();
    ID3D12CommandList* ls[] = {s.l.Get()};
    q_->present_q->ExecuteCommandLists(1, ls);
    q_->present_q->Signal(local_fence_.Get(), ++local_v_);
    s.last = local_v_;
  }

  // Verification: copy the image about to be presented to the CPU, hash it
  // and write a BMP next to the executable.
  void maybe_capture(int g) {
    if (config().capture_frame < 0 || (long long)dev_->frame() != config().capture_frame) return;
    UINT idx = real_->GetCurrentBackBufferIndex();
    if (!bufs_[idx]) return;
    ID3D12Resource* bb = bufs_[idx]->real_bb_ ? bufs_[idx]->real_bb_.Get() : bufs_[idx]->r[0].Get();
    ID3D12Device* d0 = dev_->d(0);
    D3D12_RESOURCE_DESC bd = bb->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT64 total = 0;
    d0->GetCopyableFootprints(&bd, 0, 1, 0, &fp, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = total;
    rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    ComPtr<ID3D12CommandAllocator> a;
    ComPtr<ID3D12GraphicsCommandList> l;
    ComPtr<ID3D12Fence> f;
    if (FAILED(d0->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                           IID_PPV_ARGS(&rb))))
      return;
    d0->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a));
    d0->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l));
    auto b1 = tr(bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l->ResourceBarrier(1, &b1);
    D3D12_TEXTURE_COPY_LOCATION dst{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{bb, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    auto b2 = tr(bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
    l->ResourceBarrier(1, &b2);
    l->Close();
    ID3D12CommandList* ls[] = {l.Get()};
    q_->present_q->ExecuteCommandLists(1, ls);
    d0->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f));
    q_->present_q->Signal(f.Get(), 1);
    HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    f->SetEventOnCompletion(1, e);
    WaitForSingleObject(e, INFINITE);
    CloseHandle(e);
    BYTE* m = nullptr;
    D3D12_RANGE r{0, SIZE_T(total)};
    if (FAILED(rb->Map(0, &r, reinterpret_cast<void**>(&m)))) return;
    const UINT W = UINT(bd.Width), H = bd.Height;
    unsigned long long hash = 0;
    std::vector<BYTE> img(size_t(W) * H * 4);
    for (UINT y = 0; y < H; ++y)
      for (UINT x = 0; x < W; ++x) {
        const BYTE* s = m + y * fp.Footprint.RowPitch + x * 4;
        BYTE* d = &img[(size_t(H - 1 - y) * W + x) * 4];
        d[0] = s[2]; d[1] = s[1]; d[2] = s[0]; d[3] = 255;
        hash = hash * 1099511628211ull ^ (s[0] | (s[1] << 8) | (s[2] << 16));
      }
    rb->Unmap(0, nullptr);
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring path = exe;
    path = path.substr(0, path.find_last_of(L"\\/") + 1) + L"vyrgpu_capture.bmp";
    FILE* fo = _wfopen(path.c_str(), L"wb");
    if (fo) {
      BITMAPFILEHEADER bh{0x4D42, DWORD(54 + img.size()), 0, 0, 54};
      BITMAPINFOHEADER bi{40, LONG(W), LONG(H), 1, 32, BI_RGB, DWORD(img.size()), 0, 0, 0, 0};
      fwrite(&bh, sizeof(bh), 1, fo);
      fwrite(&bi, sizeof(bi), 1, fo);
      fwrite(img.data(), 1, img.size(), fo);
      fclose(fo);
    }
    stats().capture_frame = (long long)dev_->frame();
    stats().capture_gpu = g;
    stats().capture_hash = hash;
    VLOG("captured presented frame %lld rendered by GPU%d: hash %016llx (format %d, %ux%u)", (long long)dev_->frame(), g,
         hash, int(bd.Format), W, H);
  }

  ComPtr<IDXGISwapChain4> real_;
  VQueue* q_;
  VDevice* dev_;
  ComPtr<IDXGIFactory> factory_;
  Tearing tear_;
  std::vector<VResource*> bufs_;
  Link links_[kMaxGpus];
};

// ===========================================================================
// Pass-through swap chain (native mode): forwards everything, counts frames.
class PassSwapChain : public DBase<IDXGISwapChain4> {
 public:
  PassSwapChain(ComPtr<IDXGISwapChain4> r, IDXGIFactory* f) : r_(r), f_(f), tear_(r.Get()) {
    VLOG("native swap chain wrapped for frame counting, tearing %d", int(tear_.on));
  }
  HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** pp) override { return f_->QueryInterface(riid, pp); }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID riid, void** pp) override { return r_->GetDevice(riid, pp); }
  HRESULT STDMETHODCALLTYPE Present(UINT s, UINT f) override {
    if (!(f & DXGI_PRESENT_TEST)) { note_present(); stats().frames++; stats().frames_on[0]++; }
    return r_->Present(s, tear_.present_flags(s, f));
  }
  HRESULT STDMETHODCALLTYPE GetBuffer(UINT i, REFIID riid, void** pp) override { return r_->GetBuffer(i, riid, pp); }
  HRESULT STDMETHODCALLTYPE SetFullscreenState(BOOL f, IDXGIOutput* o) override {
    HRESULT hr = r_->SetFullscreenState(f, o);
    if (SUCCEEDED(hr)) tear_.exclusive = f;
    return hr;
  }
  HRESULT STDMETHODCALLTYPE GetFullscreenState(BOOL* f, IDXGIOutput** o) override { return r_->GetFullscreenState(f, o); }
  HRESULT STDMETHODCALLTYPE GetDesc(DXGI_SWAP_CHAIN_DESC* d) override { return r_->GetDesc(d); }
  HRESULT STDMETHODCALLTYPE ResizeBuffers(UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl) override {
    return r_->ResizeBuffers(n, w, h, f, tear_.resize_flags(fl));
  }
  HRESULT STDMETHODCALLTYPE ResizeTarget(const DXGI_MODE_DESC* p) override { return r_->ResizeTarget(p); }
  HRESULT STDMETHODCALLTYPE GetContainingOutput(IDXGIOutput** o) override { return r_->GetContainingOutput(o); }
  HRESULT STDMETHODCALLTYPE GetFrameStatistics(DXGI_FRAME_STATISTICS* s) override { return r_->GetFrameStatistics(s); }
  HRESULT STDMETHODCALLTYPE GetLastPresentCount(UINT* c) override { return r_->GetLastPresentCount(c); }
  HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_SWAP_CHAIN_DESC1* d) override { return r_->GetDesc1(d); }
  HRESULT STDMETHODCALLTYPE GetFullscreenDesc(DXGI_SWAP_CHAIN_FULLSCREEN_DESC* d) override { return r_->GetFullscreenDesc(d); }
  HRESULT STDMETHODCALLTYPE GetHwnd(HWND* h) override { return r_->GetHwnd(h); }
  HRESULT STDMETHODCALLTYPE GetCoreWindow(REFIID r, void** p) override { return r_->GetCoreWindow(r, p); }
  HRESULT STDMETHODCALLTYPE Present1(UINT s, UINT f, const DXGI_PRESENT_PARAMETERS* p) override {
    if (!(f & DXGI_PRESENT_TEST)) { note_present(); stats().frames++; stats().frames_on[0]++; }
    return r_->Present1(s, tear_.present_flags(s, f), p);
  }
  BOOL STDMETHODCALLTYPE IsTemporaryMonoSupported() override { return r_->IsTemporaryMonoSupported(); }
  HRESULT STDMETHODCALLTYPE GetRestrictToOutput(IDXGIOutput** o) override { return r_->GetRestrictToOutput(o); }
  HRESULT STDMETHODCALLTYPE SetBackgroundColor(const DXGI_RGBA* c) override { return r_->SetBackgroundColor(c); }
  HRESULT STDMETHODCALLTYPE GetBackgroundColor(DXGI_RGBA* c) override { return r_->GetBackgroundColor(c); }
  HRESULT STDMETHODCALLTYPE SetRotation(DXGI_MODE_ROTATION r) override { return r_->SetRotation(r); }
  HRESULT STDMETHODCALLTYPE GetRotation(DXGI_MODE_ROTATION* r) override { return r_->GetRotation(r); }
  HRESULT STDMETHODCALLTYPE SetSourceSize(UINT w, UINT h) override { return r_->SetSourceSize(w, h); }
  HRESULT STDMETHODCALLTYPE GetSourceSize(UINT* w, UINT* h) override { return r_->GetSourceSize(w, h); }
  HRESULT STDMETHODCALLTYPE SetMaximumFrameLatency(UINT l) override { return r_->SetMaximumFrameLatency(l); }
  HRESULT STDMETHODCALLTYPE GetMaximumFrameLatency(UINT* l) override { return r_->GetMaximumFrameLatency(l); }
  HANDLE STDMETHODCALLTYPE GetFrameLatencyWaitableObject() override { return r_->GetFrameLatencyWaitableObject(); }
  HRESULT STDMETHODCALLTYPE SetMatrixTransform(const DXGI_MATRIX_3X2_F* m) override { return r_->SetMatrixTransform(m); }
  HRESULT STDMETHODCALLTYPE GetMatrixTransform(DXGI_MATRIX_3X2_F* m) override { return r_->GetMatrixTransform(m); }
  UINT STDMETHODCALLTYPE GetCurrentBackBufferIndex() override { return r_->GetCurrentBackBufferIndex(); }
  HRESULT STDMETHODCALLTYPE CheckColorSpaceSupport(DXGI_COLOR_SPACE_TYPE c, UINT* s) override {
    return r_->CheckColorSpaceSupport(c, s);
  }
  HRESULT STDMETHODCALLTYPE SetColorSpace1(DXGI_COLOR_SPACE_TYPE c) override { return r_->SetColorSpace1(c); }
  HRESULT STDMETHODCALLTYPE ResizeBuffers1(UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl, const UINT* m,
                                           IUnknown* const* q) override {
    return r_->ResizeBuffers1(n, w, h, f, tear_.resize_flags(fl), m, q);
  }
  HRESULT STDMETHODCALLTYPE SetHDRMetaData(DXGI_HDR_METADATA_TYPE t, UINT s, void* m) override {
    return r_->SetHDRMetaData(t, s, m);
  }

 protected:
  IUnknown* runtime_delegate() override { return r_.Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(IDXGIDeviceSubObject) || riid == __uuidof(IDXGISwapChain) ||
           riid == __uuidof(IDXGISwapChain1) || riid == __uuidof(IDXGISwapChain2) || riid == __uuidof(IDXGISwapChain3) ||
           riid == __uuidof(IDXGISwapChain4);
  }

 private:
  ComPtr<IDXGISwapChain4> r_;
  ComPtr<IDXGIFactory> f_;
  Tearing tear_;
};

// ===========================================================================
class VFactory : public DBase<IDXGIFactory7> {
 public:
  explicit VFactory(ComPtr<IDXGIFactory7> real) : real_(real) {}

  HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** pp) override { return real_->GetParent(riid, pp); }

  HRESULT STDMETHODCALLTYPE EnumAdapters(UINT i, IDXGIAdapter** pp) override {
    ComPtr<IDXGIAdapter1> a;
    HRESULT hr = EnumAdapters1(i, &a);
    if (FAILED(hr)) return hr;
    *pp = a.Detach();
    return S_OK;
  }
  HRESULT STDMETHODCALLTYPE MakeWindowAssociation(HWND h, UINT f) override { return real_->MakeWindowAssociation(h, f); }
  HRESULT STDMETHODCALLTYPE GetWindowAssociation(HWND* h) override { return real_->GetWindowAssociation(h); }
  HRESULT STDMETHODCALLTYPE CreateSwapChain(IUnknown* dev, DXGI_SWAP_CHAIN_DESC* desc_in, IDXGISwapChain** pp) override {
    if (!desc_in) return DXGI_ERROR_INVALID_CALL;
    VQueue* vq = as_vqueue(dev);
    DXGI_SWAP_CHAIN_DESC dd = *desc_in;
    if (wraps(vq) && tearing_wanted(real_.Get(), dd.SwapEffect)) dd.Flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    DXGI_SWAP_CHAIN_DESC* desc = &dd;
    if (!vq) return pass(real_->CreateSwapChain(dev, desc, pp), reinterpret_cast<void**>(pp), __uuidof(IDXGISwapChain));
    vq->enable_presentation();
    ComPtr<IDXGISwapChain> sc;
    HRESULT hr = real_->CreateSwapChain(vq->present_q.Get(), desc, &sc);
    if (FAILED(hr)) return hr;
    return wrap(sc.Get(), vq, reinterpret_cast<void**>(pp), __uuidof(IDXGISwapChain));
  }
  HRESULT STDMETHODCALLTYPE CreateSoftwareAdapter(HMODULE m, IDXGIAdapter** pp) override {
    return real_->CreateSoftwareAdapter(m, pp);
  }
  HRESULT STDMETHODCALLTYPE EnumAdapters1(UINT i, IDXGIAdapter1** pp) override {
    if (!pp) return E_POINTER;
    if (has_virtual() && i == 0) {
      *pp = new VAdapter(this);
      return S_OK;
    }
    if (config().hide_physical && has_virtual()) return DXGI_ERROR_NOT_FOUND;
    HRESULT hr = real_->EnumAdapters1(has_virtual() ? i - 1 : i, pp);
    return SUCCEEDED(hr) ? pass_adapter(reinterpret_cast<void**>(pp), __uuidof(IDXGIAdapter1)) : hr;
  }
  BOOL STDMETHODCALLTYPE IsCurrent() override { return real_->IsCurrent(); }
  BOOL STDMETHODCALLTYPE IsWindowedStereoEnabled() override { return real_->IsWindowedStereoEnabled(); }
  HRESULT STDMETHODCALLTYPE CreateSwapChainForHwnd(IUnknown* dev, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1* d_in,
                                                   const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fs, IDXGIOutput* o,
                                                   IDXGISwapChain1** pp) override {
    if (!d_in) return DXGI_ERROR_INVALID_CALL;
    VQueue* vq = as_vqueue(dev);
    DXGI_SWAP_CHAIN_DESC1 dd = *d_in;
    if (wraps(vq) && tearing_wanted(real_.Get(), dd.SwapEffect)) dd.Flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    const DXGI_SWAP_CHAIN_DESC1* d = &dd;
    if (!vq) return pass(real_->CreateSwapChainForHwnd(dev, hwnd, d, fs, o, pp), reinterpret_cast<void**>(pp),
                         __uuidof(IDXGISwapChain1));
    vq->enable_presentation();
    ComPtr<IDXGISwapChain1> sc;
    HRESULT hr = real_->CreateSwapChainForHwnd(vq->present_q.Get(), hwnd, d, fs, o, &sc);
    if (FAILED(hr)) return hr;
    return wrap(sc.Get(), vq, reinterpret_cast<void**>(pp), __uuidof(IDXGISwapChain1));
  }
  HRESULT STDMETHODCALLTYPE CreateSwapChainForCoreWindow(IUnknown* dev, IUnknown* w, const DXGI_SWAP_CHAIN_DESC1* d,
                                                         IDXGIOutput* o, IDXGISwapChain1** pp) override {
    VQueue* vq = as_vqueue(dev);
    if (!vq) return pass(real_->CreateSwapChainForCoreWindow(dev, w, d, o, pp), reinterpret_cast<void**>(pp),
                         __uuidof(IDXGISwapChain1));
    vq->enable_presentation();
    ComPtr<IDXGISwapChain1> sc;
    HRESULT hr = real_->CreateSwapChainForCoreWindow(vq->present_q.Get(), w, d, o, &sc);
    if (FAILED(hr)) return hr;
    return wrap(sc.Get(), vq, reinterpret_cast<void**>(pp), __uuidof(IDXGISwapChain1));
  }
  HRESULT STDMETHODCALLTYPE GetSharedResourceAdapterLuid(HANDLE h, LUID* l) override {
    return real_->GetSharedResourceAdapterLuid(h, l);
  }
  HRESULT STDMETHODCALLTYPE RegisterStereoStatusWindow(HWND h, UINT m, DWORD* c) override {
    return real_->RegisterStereoStatusWindow(h, m, c);
  }
  HRESULT STDMETHODCALLTYPE RegisterStereoStatusEvent(HANDLE e, DWORD* c) override {
    return real_->RegisterStereoStatusEvent(e, c);
  }
  void STDMETHODCALLTYPE UnregisterStereoStatus(DWORD c) override { real_->UnregisterStereoStatus(c); }
  HRESULT STDMETHODCALLTYPE RegisterOcclusionStatusWindow(HWND h, UINT m, DWORD* c) override {
    return real_->RegisterOcclusionStatusWindow(h, m, c);
  }
  HRESULT STDMETHODCALLTYPE RegisterOcclusionStatusEvent(HANDLE e, DWORD* c) override {
    return real_->RegisterOcclusionStatusEvent(e, c);
  }
  void STDMETHODCALLTYPE UnregisterOcclusionStatus(DWORD c) override { real_->UnregisterOcclusionStatus(c); }
  HRESULT STDMETHODCALLTYPE CreateSwapChainForComposition(IUnknown* dev, const DXGI_SWAP_CHAIN_DESC1* d, IDXGIOutput* o,
                                                          IDXGISwapChain1** pp) override {
    VQueue* vq = as_vqueue(dev);
    if (!vq) return pass(real_->CreateSwapChainForComposition(dev, d, o, pp), reinterpret_cast<void**>(pp),
                         __uuidof(IDXGISwapChain1));
    vq->enable_presentation();
    ComPtr<IDXGISwapChain1> sc;
    HRESULT hr = real_->CreateSwapChainForComposition(vq->present_q.Get(), d, o, &sc);
    if (FAILED(hr)) return hr;
    return wrap(sc.Get(), vq, reinterpret_cast<void**>(pp), __uuidof(IDXGISwapChain1));
  }
  UINT STDMETHODCALLTYPE GetCreationFlags() override { return real_->GetCreationFlags(); }
  HRESULT STDMETHODCALLTYPE EnumAdapterByLuid(LUID l, REFIID riid, void** pp) override {
    auto& ps = physical();
    if (has_virtual() && l.LowPart == ps.virtual_luid.LowPart && l.HighPart == ps.virtual_luid.HighPart) {
      ComPtr<IDXGIAdapter4> a;
      a.Attach(new VAdapter(this));
      return a->QueryInterface(riid, pp);
    }
    HRESULT hr = real_->EnumAdapterByLuid(l, riid, pp);
    return SUCCEEDED(hr) ? pass_adapter(pp, riid) : hr;
  }
  HRESULT STDMETHODCALLTYPE EnumWarpAdapter(REFIID riid, void** pp) override { return real_->EnumWarpAdapter(riid, pp); }
  HRESULT STDMETHODCALLTYPE CheckFeatureSupport(DXGI_FEATURE f, void* d, UINT s) override {
    return real_->CheckFeatureSupport(f, d, s);
  }
  HRESULT STDMETHODCALLTYPE EnumAdapterByGpuPreference(UINT i, DXGI_GPU_PREFERENCE p, REFIID riid, void** pp) override {
    if (has_virtual() && i == 0) {
      ComPtr<IDXGIAdapter4> a;
      a.Attach(new VAdapter(this));
      return a->QueryInterface(riid, pp);
    }
    if (config().hide_physical && has_virtual()) return DXGI_ERROR_NOT_FOUND;
    HRESULT hr = real_->EnumAdapterByGpuPreference(has_virtual() ? i - 1 : i, p, riid, pp);
    return SUCCEEDED(hr) ? pass_adapter(pp, riid) : hr;
  }
  HRESULT STDMETHODCALLTYPE RegisterAdaptersChangedEvent(HANDLE e, DWORD* c) override {
    return real_->RegisterAdaptersChangedEvent(e, c);
  }
  HRESULT STDMETHODCALLTYPE UnregisterAdaptersChangedEvent(DWORD c) override { return real_->UnregisterAdaptersChangedEvent(c); }

 protected:
  IUnknown* runtime_delegate() override { return real_.Get(); }
  bool supports(REFIID riid) override {
    return riid == __uuidof(IDXGIFactory) || riid == __uuidof(IDXGIFactory1) || riid == __uuidof(IDXGIFactory2) ||
           riid == __uuidof(IDXGIFactory3) || riid == __uuidof(IDXGIFactory4) || riid == __uuidof(IDXGIFactory5) ||
           riid == __uuidof(IDXGIFactory6) || riid == __uuidof(IDXGIFactory7);
  }

 private:
  static bool has_virtual() { return config().mode != Mode::Native && !physical().adapters.empty(); }
  static VQueue* as_vqueue(IUnknown* dev) {
    if (!is_vyr(dev)) return nullptr;
    ComPtr<ID3D12CommandQueue> q;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&q)))) return nullptr;
    return static_cast<VQueue*>(q.Get());
  }
  // Tearing is added only to swap chains the layer wraps, because the
  // wrapper must also add the flag to the application's ResizeBuffers calls.
  static bool wraps(VQueue* vq) { return vq || config().mode == Mode::Native; }
  // Native mode: replaces the returned physical adapter (*pp, interface riid)
  // by a PassAdapter, so that swap chains created through GetParent are seen.
  HRESULT pass_adapter(void** pp, REFIID riid) {
    if (config().mode != Mode::Native || !pp || !*pp) return S_OK;
    IUnknown* real = static_cast<IUnknown*>(*pp);
    ComPtr<IDXGIAdapter4> a4;
    if (FAILED(real->QueryInterface(IID_PPV_ARGS(&a4)))) return S_OK;
    auto* w = new PassAdapter(a4, this);
    HRESULT hr = w->QueryInterface(riid, pp);
    w->Release();
    if (FAILED(hr)) {
      *pp = real;  // keep the physical adapter rather than fail the call
      return S_OK;
    }
    real->Release();
    return S_OK;
  }
  // Native mode: wrap the real swap chain only to count presented frames.
  HRESULT pass(HRESULT hr, void** pp, REFIID riid) {
    if (FAILED(hr) || config().mode != Mode::Native || !pp || !*pp) return hr;
    IUnknown* real = static_cast<IUnknown*>(*pp);
    ComPtr<IDXGISwapChain4> s4;
    if (FAILED(real->QueryInterface(IID_PPV_ARGS(&s4)))) return hr;
    auto* w = new PassSwapChain(s4, this);
    HRESULT h2 = w->QueryInterface(riid, pp);
    w->Release();
    real->Release();
    return h2;
  }
  HRESULT wrap(IUnknown* sc, VQueue* vq, void** pp, REFIID riid) {
    ComPtr<IDXGISwapChain4> s4;
    HRESULT hr = sc->QueryInterface(IID_PPV_ARGS(&s4));
    if (FAILED(hr)) return hr;
    auto* v = new VSwapChain(s4, vq, this);
    hr = v->QueryInterface(riid, pp);
    v->Release();
    return hr;
  }
  ComPtr<IDXGIFactory7> real_;
};

HRESULT wrap_factory(IUnknown* real, REFIID riid, void** pp) {
  ComPtr<IDXGIFactory7> f7;
  HRESULT hr = real->QueryInterface(IID_PPV_ARGS(&f7));
  if (FAILED(hr)) return real->QueryInterface(riid, pp);
  auto* v = new VFactory(f7);
  hr = v->QueryInterface(riid, pp);
  v->Release();
  return hr;
}

}  // namespace vyrl
