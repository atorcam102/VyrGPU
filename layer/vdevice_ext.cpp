// VyrGPU layer - ID3D12Device1 .. ID3D12Device14 on the virtual device.
//
// Everything that can be mirrored on every physical GPU is implemented by
// calling the same method on each physical device with translated objects.
// Features VyrGPU cannot mirror yet (raytracing state objects, meta commands,
// protected sessions, shader cache sessions, pipeline libraries, tiled
// resources, sampler feedback) return DXGI_ERROR_UNSUPPORTED and are also
// reported as unsupported by CheckFeatureSupport, so applications take
// their documented fallback paths.
#include "vdevice.h"

#include "vlist.h"

#include <algorithm>
#include <cstring>
#include <memory>

namespace vyrl {

#define FOR_G for (int g = 0; g < n_; ++g)

static const IID* kDeviceIID[15] = {
    &__uuidof(ID3D12Device),   &__uuidof(ID3D12Device1),  &__uuidof(ID3D12Device2),  &__uuidof(ID3D12Device3),
    &__uuidof(ID3D12Device4),  &__uuidof(ID3D12Device5),  &__uuidof(ID3D12Device6),  &__uuidof(ID3D12Device7),
    &__uuidof(ID3D12Device8),  &__uuidof(ID3D12Device9),  &__uuidof(ID3D12Device10), &__uuidof(ID3D12Device11),
    &__uuidof(ID3D12Device12), &__uuidof(ID3D12Device13), &__uuidof(ID3D12Device14)};

void init_device_versions(int n, const std::vector<ComPtr<ID3D12Device>>& dev, ComPtr<IUnknown> (&ver)[15][kMaxGpus],
                          int& max_ver) {
  max_ver = 0;
  for (int v = 0; v < 15; ++v) {
    bool all = true;
    for (int g = 0; g < n; ++g) {
      if (FAILED(dev[g]->QueryInterface(*kDeviceIID[v], reinterpret_cast<void**>(ver[v][g].GetAddressOf())))) all = false;
    }
    if (all) max_ver = v;
  }
}

bool VDevice::supports(REFIID riid) {
  if (riid == __uuidof(ID3D12Object)) return true;
  for (int v = 0; v <= max_ver_; ++v)
    if (riid == *kDeviceIID[v]) return true;
  return false;
}

static ID3D12Resource* R(ID3D12Resource* r, int g) { return r ? V_<VResource>(r)->r[g].Get() : nullptr; }

static void unsupported(const char* what) {
  static std::atomic<int> n{0};
  if (n++ < 64) VLOG("%s is not supported by the VyrGPU prototype (reported as unsupported)", what);
}

HRESULT VDevice::finish_resource(VResource* o, HRESULT hr, REFIID riid, void** ppv) {
  if (ppv) *ppv = nullptr;
  if (SUCCEEDED(hr) && ppv) {
    o->desc_ = o->r[0]->GetDesc();
    hr = o->finish_init();
    if (SUCCEEDED(hr)) hr = o->QueryInterface(riid, ppv);
  }
  o->Release();
  return !ppv && SUCCEEDED(hr) ? S_FALSE : hr;
}

template <class V>
static HRESULT finish_obj(V* o, HRESULT hr, REFIID riid, void** ppv) {
  if (FAILED(hr) || !ppv) {
    o->Release();
    return FAILED(hr) ? hr : S_FALSE;
  }
  hr = o->QueryInterface(riid, ppv);
  o->Release();
  return hr;
}

// ---- ID3D12Device1 --------------------------------------------------------
HRESULT VDevice::CreatePipelineLibrary(const void*, SIZE_T, REFIID, void** pp) { /* VYR_STUB */
  // Documented failure mode: applications must handle DXGI_ERROR_UNSUPPORTED.
  if (pp) *pp = nullptr;
  unsupported("CreatePipelineLibrary");
  return DXGI_ERROR_UNSUPPORTED;
}

namespace {
struct MultiFenceWait {
  std::vector<HANDLE> events;
  std::vector<UINT> owner;
  std::vector<UINT> remaining;
  HANDLE user = nullptr;

  ~MultiFenceWait() {
    for (HANDLE h : events)
      if (h) CloseHandle(h);
    if (user) CloseHandle(user);
  }

  HRESULT wait() {
    if (remaining.empty()) {
      // Manual-reset events stay signaled while subsequent groups finish.
      for (size_t i = 0; i < events.size(); i += MAXIMUM_WAIT_OBJECTS) {
        DWORD n = DWORD(std::min<size_t>(MAXIMUM_WAIT_OBJECTS, events.size() - i));
        if (WaitForMultipleObjects(n, events.data() + i, TRUE, INFINITE) == WAIT_FAILED)
          return HRESULT_FROM_WIN32(GetLastError());
      }
      return S_OK;
    }

    // ANY is satisfied by every member of one logical fence. Retire each
    // completed event so a partially complete fence cannot wake us in a loop.
    size_t active = events.size();
    while (active) {
      for (size_t i = 0; i < active; i += MAXIMUM_WAIT_OBJECTS) {
        DWORD n = DWORD(std::min<size_t>(MAXIMUM_WAIT_OBJECTS, active - i));
        // With more than one group, give later groups a chance to win.
        DWORD ms = active <= MAXIMUM_WAIT_OBJECTS ? INFINITE : (i == 0 ? 5 : 0);
        DWORD result = WaitForMultipleObjects(n, events.data() + i, FALSE, ms);
        if (result == WAIT_FAILED) return HRESULT_FROM_WIN32(GetLastError());
        if (result == WAIT_TIMEOUT) continue;
        size_t k = i + (result - WAIT_OBJECT_0);
        if (--remaining[owner[k]] == 0) return S_OK;
        --active;
        std::swap(events[k], events[active]);
        std::swap(owner[k], owner[active]);
        break;
      }
    }
    return E_FAIL;
  }
};

void CALLBACK wait_multi_cb(PTP_CALLBACK_INSTANCE instance, void* ctx) {
  std::unique_ptr<MultiFenceWait> m(static_cast<MultiFenceWait*>(ctx));
  CallbackMayRunLong(instance);
  HRESULT hr = m->wait();
  if (FAILED(hr)) VLOG("asynchronous fence wait failed: 0x%08lx", (unsigned long)hr);
  else if (!SetEvent(m->user)) VLOG("could not signal fence event: %lu", GetLastError());
}
}  // namespace

HRESULT VDevice::SetEventOnMultipleFenceCompletion(ID3D12Fence* const* fences, const UINT64* values, UINT n,
                                                   D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE e) {
  if (!n || !fences || !values || (flags != D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL &&
                                  flags != D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY)) return E_INVALIDARG;
  const bool any = flags == D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY;
  bool ready = !any;
  for (UINT i = 0; i < n; ++i) {
    if (!fences[i]) return E_INVALIDARG;
    bool complete = fences[i]->GetCompletedValue() >= values[i];
    ready = any ? ready || complete : ready && complete;
  }
  if (ready) return (!e || SetEvent(e)) ? S_OK : HRESULT_FROM_WIN32(GetLastError());

  std::unique_ptr<MultiFenceWait> m;
  try {
    m = std::make_unique<MultiFenceWait>();
    m->events.resize(size_t(n) * n_);
    if (any) {
      m->owner.resize(m->events.size());
      m->remaining.assign(n, n_);
    }
  } catch (const std::bad_alloc&) {
    return E_OUTOFMEMORY;
  }
  // The caller can close its handle as soon as registration returns. Keep
  // a private reference so a later callback cannot signal a recycled handle.
  if (e && !DuplicateHandle(GetCurrentProcess(), e, GetCurrentProcess(), &m->user, 0, FALSE, DUPLICATE_SAME_ACCESS))
    return HRESULT_FROM_WIN32(GetLastError());
  for (UINT i = 0; i < n; ++i) {
    VFence* vf = V_<VFence>(fences[i]);
    FOR_G {
      size_t k = size_t(i) * n_ + g;
      HANDLE h = m->events[k] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
      if (!h) return HRESULT_FROM_WIN32(GetLastError());
      HRESULT hr = vf->f[g]->SetEventOnCompletion(values[i], h);
      if (FAILED(hr)) return hr;
      if (any) m->owner[k] = i;
    }
  }
  if (!e) return m->wait();
  // Never block the submitting thread on a failed registration. It might
  // be the very thread that must signal the fence.
  MultiFenceWait* work = m.release();
  if (!TrySubmitThreadpoolCallback(wait_multi_cb, work, nullptr)) {
    HRESULT hr = HRESULT_FROM_WIN32(GetLastError());
    delete work;
    return hr;
  }
  return S_OK;
}

static ID3D12Pageable* phys_pageable_ext(ID3D12Pageable* p, int g) {
  if (auto* r = dynamic_cast<VResource*>(p)) return r->r[g].Get();
  if (auto* h = dynamic_cast<VHeap*>(p)) return h->h[g].Get();
  if (auto* d = dynamic_cast<VDescHeap*>(p)) return d->h[g].Get();
  if (auto* q = dynamic_cast<VQueryHeap*>(p)) return q->q[g].Get();
  return nullptr;
}

HRESULT VDevice::SetResidencyPriority(UINT n, ID3D12Pageable* const* objs, const D3D12_RESIDENCY_PRIORITY* pr) {
  HRESULT hr = S_OK;
  FOR_G {
    auto* d1 = dv<ID3D12Device1>(1, g);
    std::vector<ID3D12Pageable*> t;
    std::vector<D3D12_RESIDENCY_PRIORITY> p;
    for (UINT i = 0; i < n; ++i)
      if (auto* x = phys_pageable_ext(objs[i], g)) t.push_back(x), p.push_back(pr[i]);
    if (!t.empty()) {
      HRESULT h = d1->SetResidencyPriority(UINT(t.size()), t.data(), p.data());
      if (FAILED(h)) hr = h;
    }
  }
  return hr;
}

// ---- ID3D12Device2: pipeline state streams --------------------------------
namespace {
template <class T>
struct alignas(void*) SO {
  D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
  T value;
};
// Size of each subobject in a stream, indexed by D3D12_PIPELINE_STATE_SUBOBJECT_TYPE.
size_t subobject_size(UINT t) {
  switch (t) {
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: return sizeof(SO<ID3D12RootSignature*>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS:
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: return sizeof(SO<D3D12_SHADER_BYTECODE>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: return sizeof(SO<D3D12_STREAM_OUTPUT_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: return sizeof(SO<D3D12_BLEND_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK: return sizeof(SO<UINT>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: return sizeof(SO<D3D12_RASTERIZER_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: return sizeof(SO<D3D12_DEPTH_STENCIL_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: return sizeof(SO<D3D12_INPUT_LAYOUT_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE: return sizeof(SO<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY: return sizeof(SO<D3D12_PRIMITIVE_TOPOLOGY_TYPE>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: return sizeof(SO<D3D12_RT_FORMAT_ARRAY>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT: return sizeof(SO<DXGI_FORMAT>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: return sizeof(SO<DXGI_SAMPLE_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK: return sizeof(SO<UINT>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO: return sizeof(SO<D3D12_CACHED_PIPELINE_STATE>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS: return sizeof(SO<D3D12_PIPELINE_STATE_FLAGS>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: return sizeof(SO<D3D12_DEPTH_STENCIL_DESC1>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: return sizeof(SO<D3D12_VIEW_INSTANCING_DESC>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: return sizeof(SO<D3D12_DEPTH_STENCIL_DESC2>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1: return sizeof(SO<D3D12_RASTERIZER_DESC1>);
    case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2: return sizeof(SO<D3D12_RASTERIZER_DESC2>);
    default: return 0;
  }
}
}  // namespace

HRESULT VDevice::CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID riid, void** ppv) {
  auto* o = new VPipeline(this);
  HRESULT hr = S_OK;
  std::vector<uint8_t> stream(static_cast<const uint8_t*>(desc->pPipelineStateSubobjectStream),
                              static_cast<const uint8_t*>(desc->pPipelineStateSubobjectStream) + desc->SizeInBytes);
  FOR_G {
    if (FAILED(hr)) break;
    // Patch the per-device parts of the stream: root signature, cached PSO.
    std::vector<uint8_t> s = stream;
    for (size_t off = 0; off < s.size();) {
      UINT type = *reinterpret_cast<UINT*>(&s[off]);
      size_t sz = subobject_size(type);
      if (!sz) {
        VLOG("CreatePipelineState: unknown subobject type %u", type);
        hr = E_INVALIDARG;
        break;
      }
      if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE) {
        auto* so = reinterpret_cast<SO<ID3D12RootSignature*>*>(&s[off]);
        if (so->value) so->value = V_<VRootSig>(so->value)->r[g].Get();
      } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO && g > 0) {
        reinterpret_cast<SO<D3D12_CACHED_PIPELINE_STATE>*>(&s[off])->value = {};
      }
      off += sz;
    }
    if (FAILED(hr)) break;
    D3D12_PIPELINE_STATE_STREAM_DESC d{s.size(), s.data()};
    hr = dv<ID3D12Device2>(2, g)->CreatePipelineState(&d, IID_PPV_ARGS(&o->p[g]));
  }
  return finish_obj(o, hr, riid, ppv);
}

// ---- ID3D12Device3 --------------------------------------------------------
HRESULT VDevice::OpenExistingHeapFromAddress(const void* addr, REFIID riid, void** ppv) {
  auto* o = new VHeap(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device3>(3, g)->OpenExistingHeapFromAddress(addr, IID_PPV_ARGS(&o->h[g]));
  if (SUCCEEDED(hr)) o->desc_ = o->h[0]->GetDesc();
  return finish_obj(o, hr, riid, ppv);
}

HRESULT VDevice::OpenExistingHeapFromFileMapping(HANDLE m, REFIID riid, void** ppv) {
  auto* o = new VHeap(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device3>(3, g)->OpenExistingHeapFromFileMapping(m, IID_PPV_ARGS(&o->h[g]));
  if (SUCCEEDED(hr)) o->desc_ = o->h[0]->GetDesc();
  return finish_obj(o, hr, riid, ppv);
}

HRESULT VDevice::EnqueueMakeResident(D3D12_RESIDENCY_FLAGS flags, UINT n, ID3D12Pageable* const* objs, ID3D12Fence* f,
                                     UINT64 v) {
  HRESULT hr = S_OK;
  FOR_G {
    std::vector<ID3D12Pageable*> t;
    for (UINT i = 0; i < n; ++i)
      if (auto* x = phys_pageable_ext(objs[i], g)) t.push_back(x);
    HRESULT h = dv<ID3D12Device3>(3, g)->EnqueueMakeResident(flags, UINT(t.size()), t.data(), V_<VFence>(f)->f[g].Get(), v);
    if (FAILED(h)) hr = h;
  }
  return hr;
}

// ---- ID3D12Device4 --------------------------------------------------------
HRESULT VDevice::CreateCommandList1(UINT mask, D3D12_COMMAND_LIST_TYPE t, D3D12_COMMAND_LIST_FLAGS flags, REFIID riid,
                                    void** ppv) {
  auto* o = new VList(this, t);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device4>(4, g)->CreateCommandList1(mask, t, flags, IID_PPV_ARGS(&o->l[g]));
  if (SUCCEEDED(hr)) o->init_versions();
  return finish_obj(o, hr, riid, ppv);
}

HRESULT VDevice::CreateProtectedResourceSession(const D3D12_PROTECTED_RESOURCE_SESSION_DESC*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  unsupported("CreateProtectedResourceSession");
  return DXGI_ERROR_UNSUPPORTED;
}

HRESULT VDevice::CreateCommittedResource1(const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC* d,
                                          D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE* cv,
                                          ID3D12ProtectedResourceSession* ps, REFIID riid, void** ppv) {
  if (ps) { unsupported("protected resources"); return DXGI_ERROR_UNSUPPORTED; }
  auto* o = new VResource(this, *d, *hp, hf);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device4>(4, g)->CreateCommittedResource1(hp, hf, d, st, cv, nullptr,
                                                                                 IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

HRESULT VDevice::CreateHeap1(const D3D12_HEAP_DESC* d, ID3D12ProtectedResourceSession* ps, REFIID riid, void** ppv) {
  if (ps) { unsupported("protected heaps"); return DXGI_ERROR_UNSUPPORTED; }
  return CreateHeap(d, riid, ppv);
}

HRESULT VDevice::CreateReservedResource1(const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*,
                                         ID3D12ProtectedResourceSession*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  unsupported("CreateReservedResource1 (tiled resources)");
  return DXGI_ERROR_UNSUPPORTED;
}

// Different resources in the same request can be largest on different
// GPUs. Pack the per-resource maxima in input order, including tail padding.
// This also gives callers that omit the optional output array the same size.
template <class Desc, class Query>
static D3D12_RESOURCE_ALLOCATION_INFO allocation_layout(int members, UINT count, const Desc* descriptions,
                                                        D3D12_RESOURCE_ALLOCATION_INFO1* out, Query query) {
  if (!count || !descriptions) return {UINT64_MAX, 0};
  UINT64 end = 0, alignment = 1;
  for (UINT i = 0; i < count; ++i) {
    UINT64 size = 0, align = 1;
    for (int g = 0; g < members; ++g) {
      auto r = query(g, i);
      if (r.SizeInBytes == UINT64_MAX || !r.Alignment || (r.Alignment & (r.Alignment - 1)))
        return {UINT64_MAX, r.Alignment};
      size = std::max(size, r.SizeInBytes);
      align = std::max(align, r.Alignment);
    }
    alignment = std::max(alignment, align);
    if (end > UINT64_MAX - (align - 1)) return {UINT64_MAX, alignment};
    UINT64 offset = (end + (align - 1)) & ~(align - 1);
    if (size > UINT64_MAX - offset) return {UINT64_MAX, alignment};
    if (out) out[i] = {offset, align, size};
    end = offset + size;
  }
  if (end > UINT64_MAX - (alignment - 1)) return {UINT64_MAX, alignment};
  return {(end + (alignment - 1)) & ~(alignment - 1), alignment};
}

D3D12_RESOURCE_ALLOCATION_INFO VDevice::GetResourceAllocationInfo(UINT mask, UINT n, const D3D12_RESOURCE_DESC* d) {
  return allocation_layout(n_, n, d, nullptr, [&](int g, UINT i) {
    return dev_[g]->GetResourceAllocationInfo(mask, 1, d + i);
  });
}

D3D12_RESOURCE_ALLOCATION_INFO VDevice::GetResourceAllocationInfo1(UINT mask, UINT n, const D3D12_RESOURCE_DESC* d,
                                                                   D3D12_RESOURCE_ALLOCATION_INFO1* info) {
  return allocation_layout(n_, n, d, info, [&](int g, UINT i) {
    return dv<ID3D12Device4>(4, g)->GetResourceAllocationInfo1(mask, 1, d + i, nullptr);
  });
}

// ---- ID3D12Device5 --------------------------------------------------------
HRESULT VDevice::CreateLifetimeTracker(ID3D12LifetimeOwner*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  unsupported("CreateLifetimeTracker");
  return DXGI_ERROR_UNSUPPORTED;
}
void VDevice::RemoveDevice() { FOR_G dv<ID3D12Device5>(5, g)->RemoveDevice(); }
HRESULT VDevice::EnumerateMetaCommands(UINT* n, D3D12_META_COMMAND_DESC*) { /* VYR_STUB */
  if (n) *n = 0;  // no meta commands are exposed by the virtual device
  return S_OK;
}
HRESULT VDevice::EnumerateMetaCommandParameters(REFGUID, D3D12_META_COMMAND_PARAMETER_STAGE, UINT*, UINT*,
                                                D3D12_META_COMMAND_PARAMETER_DESC*) { /* VYR_STUB */
  return DXGI_ERROR_UNSUPPORTED;
}
HRESULT VDevice::CreateMetaCommand(REFGUID, UINT, const void*, SIZE_T, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  return DXGI_ERROR_UNSUPPORTED;
}
HRESULT VDevice::CreateStateObject(const D3D12_STATE_OBJECT_DESC*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  unsupported("CreateStateObject (raytracing / work graphs)");
  return DXGI_ERROR_UNSUPPORTED;
}
void VDevice::GetRaytracingAccelerationStructurePrebuildInfo(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS*,
                                                             D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* info) { /* VYR_STUB */
  if (info) *info = {};
  unsupported("raytracing acceleration structures");
}
D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS VDevice::CheckDriverMatchingIdentifier(
    D3D12_SERIALIZED_DATA_TYPE, const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER*) { /* VYR_STUB */
  return D3D12_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED;
}

// ---- ID3D12Device6 / 7 ----------------------------------------------------
HRESULT VDevice::SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE m, D3D12_MEASUREMENTS_ACTION a, HANDLE e,
                                             BOOL* more) {
  HRESULT hr = S_OK;
  FOR_G {
    HRESULT h = dv<ID3D12Device6>(6, g)->SetBackgroundProcessingMode(m, a, g == 0 ? e : nullptr, g == 0 ? more : nullptr);
    if (FAILED(h)) hr = h;
  }
  return hr;
}
HRESULT VDevice::AddToStateObject(const D3D12_STATE_OBJECT_DESC*, ID3D12StateObject*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  return DXGI_ERROR_UNSUPPORTED;
}
HRESULT VDevice::CreateProtectedResourceSession1(const D3D12_PROTECTED_RESOURCE_SESSION_DESC1*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  return DXGI_ERROR_UNSUPPORTED;
}

// ---- ID3D12Device8 --------------------------------------------------------
D3D12_RESOURCE_ALLOCATION_INFO VDevice::GetResourceAllocationInfo2(UINT mask, UINT n, const D3D12_RESOURCE_DESC1* d,
                                                                   D3D12_RESOURCE_ALLOCATION_INFO1* info) {
  return allocation_layout(n_, n, d, info, [&](int g, UINT i) {
    return dv<ID3D12Device8>(8, g)->GetResourceAllocationInfo2(mask, 1, d + i, nullptr);
  });
}

static D3D12_RESOURCE_DESC to_desc0(const D3D12_RESOURCE_DESC1& d) {
  D3D12_RESOURCE_DESC r{};
  r.Dimension = d.Dimension;
  r.Alignment = d.Alignment;
  r.Width = d.Width;
  r.Height = d.Height;
  r.DepthOrArraySize = d.DepthOrArraySize;
  r.MipLevels = d.MipLevels;
  r.Format = d.Format;
  r.SampleDesc = d.SampleDesc;
  r.Layout = d.Layout;
  r.Flags = d.Flags;
  return r;
}

HRESULT VDevice::CreateCommittedResource2(const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC1* d,
                                          D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE* cv,
                                          ID3D12ProtectedResourceSession* ps, REFIID riid, void** ppv) {
  if (ps) { unsupported("protected resources"); return DXGI_ERROR_UNSUPPORTED; }
  auto* o = new VResource(this, to_desc0(*d), *hp, hf);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device8>(8, g)->CreateCommittedResource2(hp, hf, d, st, cv, nullptr,
                                                                                 IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

HRESULT VDevice::CreatePlacedResource1(ID3D12Heap* heap, UINT64 off, const D3D12_RESOURCE_DESC1* d, D3D12_RESOURCE_STATES st,
                                       const D3D12_CLEAR_VALUE* cv, REFIID riid, void** ppv) {
  VHeap* vh = V_<VHeap>(heap);
  auto* o = new VResource(this, to_desc0(*d), vh->desc_.Properties, vh->desc_.Flags);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device8>(8, g)->CreatePlacedResource1(vh->h[g].Get(), off, d, st, cv,
                                                                              IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

void VDevice::CreateSamplerFeedbackUnorderedAccessView(ID3D12Resource*, ID3D12Resource*, D3D12_CPU_DESCRIPTOR_HANDLE) { /* VYR_STUB */
  unsupported("sampler feedback");
}

void VDevice::GetCopyableFootprints1(const D3D12_RESOURCE_DESC1* d, UINT first, UINT num, UINT64 base,
                                     D3D12_PLACED_SUBRESOURCE_FOOTPRINT* l, UINT* rows, UINT64* rs, UINT64* total) {
  dv<ID3D12Device8>(8, 0)->GetCopyableFootprints1(d, first, num, base, l, rows, rs, total);
}

// ---- ID3D12Device9 --------------------------------------------------------
HRESULT VDevice::CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  unsupported("CreateShaderCacheSession");
  return DXGI_ERROR_UNSUPPORTED;
}
HRESULT VDevice::ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAGS k, D3D12_SHADER_CACHE_CONTROL_FLAGS c) {
  HRESULT hr = S_OK;
  FOR_G {
    HRESULT h = dv<ID3D12Device9>(9, g)->ShaderCacheControl(k, c);
    if (FAILED(h)) hr = h;
  }
  return hr;
}
HRESULT VDevice::CreateCommandQueue1(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID creator, REFIID riid, void** ppv) {
  auto* o = new VQueue(this, *desc);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device9>(9, g)->CreateCommandQueue1(desc, creator, IID_PPV_ARGS(&o->q[g]));
  return finish_obj(o, hr, riid, ppv);
}

// ---- ID3D12Device10 -------------------------------------------------------
HRESULT VDevice::CreateCommittedResource3(const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC1* d,
                                          D3D12_BARRIER_LAYOUT layout, const D3D12_CLEAR_VALUE* cv,
                                          ID3D12ProtectedResourceSession* ps, UINT32 nf, const DXGI_FORMAT* fmts,
                                          REFIID riid, void** ppv) {
  if (ps) { unsupported("protected resources"); return DXGI_ERROR_UNSUPPORTED; }
  auto* o = new VResource(this, to_desc0(*d), *hp, hf);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device10>(10, g)->CreateCommittedResource3(hp, hf, d, layout, cv, nullptr, nf, fmts,
                                                                                   IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

HRESULT VDevice::CreatePlacedResource2(ID3D12Heap* heap, UINT64 off, const D3D12_RESOURCE_DESC1* d, D3D12_BARRIER_LAYOUT layout,
                                       const D3D12_CLEAR_VALUE* cv, UINT32 nf, const DXGI_FORMAT* fmts, REFIID riid,
                                       void** ppv) {
  VHeap* vh = V_<VHeap>(heap);
  auto* o = new VResource(this, to_desc0(*d), vh->desc_.Properties, vh->desc_.Flags);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device10>(10, g)->CreatePlacedResource2(vh->h[g].Get(), off, d, layout, cv, nf, fmts,
                                                                                IID_PPV_ARGS(&o->r[g]));
  return finish_resource(o, hr, riid, ppv);
}

HRESULT VDevice::CreateReservedResource2(const D3D12_RESOURCE_DESC*, D3D12_BARRIER_LAYOUT, const D3D12_CLEAR_VALUE*,
                                         ID3D12ProtectedResourceSession*, UINT32, const DXGI_FORMAT*, REFIID, void** pp) { /* VYR_STUB */
  if (pp) *pp = nullptr;
  unsupported("CreateReservedResource2 (tiled resources)");
  return DXGI_ERROR_UNSUPPORTED;
}

// ---- ID3D12Device11 / 12 / 13 / 14 ------------------------------------------
void VDevice::CreateSampler2(const D3D12_SAMPLER_DESC2* d, D3D12_CPU_DESCRIPTOR_HANDLE h) {
  FOR_G dv<ID3D12Device11>(11, g)->CreateSampler2(d, xlate_cpu(h, g));
}

D3D12_RESOURCE_ALLOCATION_INFO VDevice::GetResourceAllocationInfo3(UINT mask, UINT n, const D3D12_RESOURCE_DESC1* d,
                                                                   const UINT32* nf, const DXGI_FORMAT* const* fmts,
                                                                   D3D12_RESOURCE_ALLOCATION_INFO1* info) {
  return allocation_layout(n_, n, d, info, [&](int g, UINT i) {
    return dv<ID3D12Device12>(12, g)->GetResourceAllocationInfo3(mask, 1, d + i, nf ? nf + i : nullptr,
                                                                fmts ? fmts + i : nullptr, nullptr);
  });
}

HRESULT VDevice::OpenExistingHeapFromAddress1(const void* addr, SIZE_T size, REFIID riid, void** ppv) {
  auto* o = new VHeap(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device13>(13, g)->OpenExistingHeapFromAddress1(addr, size, IID_PPV_ARGS(&o->h[g]));
  if (SUCCEEDED(hr)) o->desc_ = o->h[0]->GetDesc();
  return finish_obj(o, hr, riid, ppv);
}

HRESULT VDevice::CreateRootSignatureFromSubobjectInLibrary(UINT mask, const void* blob, SIZE_T len, LPCWSTR name,
                                                           REFIID riid, void** ppv) {
  auto* o = new VRootSig(this);
  HRESULT hr = S_OK;
  FOR_G if (SUCCEEDED(hr)) hr = dv<ID3D12Device14>(14, g)->CreateRootSignatureFromSubobjectInLibrary(
                               mask, blob, len, name, IID_PPV_ARGS(&o->r[g]));
  return finish_obj(o, hr, riid, ppv);
}

// ---- ID3D12Resource1/2 on VResource ------------------------------------------
HRESULT VResource::GetProtectedResourceSession(REFIID, void** pp) {
  if (pp) *pp = nullptr;
  return DXGI_ERROR_NOT_FOUND;
}

D3D12_RESOURCE_DESC1 VResource::GetDesc1() {
  ComPtr<ID3D12Resource2> r2;
  if (SUCCEEDED(r[0].As(&r2))) return r2->GetDesc1();
  D3D12_RESOURCE_DESC1 d{};
  d.Dimension = desc_.Dimension;
  d.Alignment = desc_.Alignment;
  d.Width = desc_.Width;
  d.Height = desc_.Height;
  d.DepthOrArraySize = desc_.DepthOrArraySize;
  d.MipLevels = desc_.MipLevels;
  d.Format = desc_.Format;
  d.SampleDesc = desc_.SampleDesc;
  d.Layout = desc_.Layout;
  d.Flags = desc_.Flags;
  return d;
}

}  // namespace vyrl
