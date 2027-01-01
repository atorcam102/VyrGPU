// VyrGPU layer - ID3D12GraphicsCommandList1 .. 10 on the virtual command list.
// Every method is recorded on each physical list with translated resources,
// descriptor handles and GPU virtual addresses. Raytracing, meta commands,
// protected sessions and work graphs are reported unsupported by
// CheckFeatureSupport; if an application records them anyway the call is
// dropped and logged.
#include "vlist.h"

#include <algorithm>
#include <iterator>
#include <vector>

namespace vyrl {

#define FOR_G for (int g = 0; g < dev_->n(); ++g)

static const IID* kListIID[11] = {
    &__uuidof(ID3D12GraphicsCommandList),  &__uuidof(ID3D12GraphicsCommandList1), &__uuidof(ID3D12GraphicsCommandList2),
    &__uuidof(ID3D12GraphicsCommandList3), &__uuidof(ID3D12GraphicsCommandList4), &__uuidof(ID3D12GraphicsCommandList5),
    &__uuidof(ID3D12GraphicsCommandList6), &__uuidof(ID3D12GraphicsCommandList7), &__uuidof(ID3D12GraphicsCommandList8),
    &__uuidof(ID3D12GraphicsCommandList9), &__uuidof(ID3D12GraphicsCommandList10)};

void VList::init_versions() {
  ver_ = 0;
  for (int v = 0; v < 11; ++v) {
    bool all = true;
    FOR_G if (FAILED(l[g]->QueryInterface(*kListIID[v], reinterpret_cast<void**>(lv_[v][g].ReleaseAndGetAddressOf()))))
        all = false;
    if (all) ver_ = v;
  }
}

bool VList::supports(REFIID riid) {
  if (riid == __uuidof(ID3D12CommandList) || riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object))
    return true;
  for (int v = 0; v <= ver_; ++v)
    if (riid == *kListIID[v]) return true;
  return false;
}

static ID3D12Resource* R(ID3D12Resource* r, int g) { return r ? V_<VResource>(r)->r[g].Get() : nullptr; }

static void dropped(const char* what) {
  static std::atomic<int> n{0};
  if (n++ < 64) VLOG("command '%s' is not supported by the VyrGPU prototype and was dropped", what);
}

// ---- 1 ----------------------------------------------------------------------
void VList::AtomicCopyBufferUINT(ID3D12Resource* dst, UINT64 doff, ID3D12Resource* src, UINT64 soff, UINT n,
                                 ID3D12Resource* const* deps, const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
  atomic_copy(false, dst, doff, src, soff, n, deps, ranges);
}
void VList::AtomicCopyBufferUINT64(ID3D12Resource* dst, UINT64 doff, ID3D12Resource* src, UINT64 soff, UINT n,
                                   ID3D12Resource* const* deps, const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
  atomic_copy(true, dst, doff, src, soff, n, deps, ranges);
}
void VList::atomic_copy(bool wide, ID3D12Resource* dst, UINT64 doff, ID3D12Resource* src, UINT64 soff,
                        UINT n, ID3D12Resource* const* deps, const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) try {
  has_copy_ = true;
  note_readback(dst, {doff, wide ? sizeof(UINT64) : sizeof(UINT)});
  auto copy = wide ? &ID3D12GraphicsCommandList1::AtomicCopyBufferUINT64
                   : &ID3D12GraphicsCommandList1::AtomicCopyBufferUINT;
  std::vector<D3D12_SUBRESOURCE_RANGE_UINT64> saved;
  if (replay_wanted() && n) saved.assign(ranges, ranges + n);
  std::vector<ID3D12Resource*> resources(n);
  FOR_G {
    auto* d = R(dst, g);
    auto* s = R(src, g);
    for (UINT i = 0; i < n; ++i) resources[i] = R(deps[i], g);
    (lv<ID3D12GraphicsCommandList1>(1, g)->*copy)(d, doff, s, soff, n, resources.data(), ranges);
    if (replay_wanted()) replay_[g].push_back([=](ID3D12GraphicsCommandList* c) {
      ComPtr<ID3D12GraphicsCommandList1> c1;
      HRESULT hr = c->QueryInterface(IID_PPV_ARGS(&c1));
      if (SUCCEEDED(hr)) (c1.Get()->*copy)(d, doff, s, soff, n, resources.data(), saved.data());
      return hr;
    });
  }
} catch (const std::bad_alloc&) {
  recording_error_ = E_OUTOFMEMORY;
}
void VList::OMSetDepthBounds(FLOAT a, FLOAT b) { FOR_G lv<ID3D12GraphicsCommandList1>(1, g)->OMSetDepthBounds(a, b); }
void VList::SetSamplePositions(UINT s, UINT p, D3D12_SAMPLE_POSITION* pos) {
  FOR_G lv<ID3D12GraphicsCommandList1>(1, g)->SetSamplePositions(s, p, pos);
}
void VList::ResolveSubresourceRegion(ID3D12Resource* d, UINT ds, UINT x, UINT y, ID3D12Resource* s, UINT ss, D3D12_RECT* r,
                                     DXGI_FORMAT f, D3D12_RESOLVE_MODE m) {
  gpu_work_ = true;
  FOR_G lv<ID3D12GraphicsCommandList1>(1, g)->ResolveSubresourceRegion(R(d, g), ds, x, y, R(s, g), ss, r, f, m);
}
void VList::SetViewInstanceMask(UINT m) { FOR_G lv<ID3D12GraphicsCommandList1>(1, g)->SetViewInstanceMask(m); }

// ---- 2, 3 -------------------------------------------------------------------
void VList::WriteBufferImmediate(UINT n, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* p,
                                 const D3D12_WRITEBUFFERIMMEDIATE_MODE* m) try {
  if (!n) return;
  has_copy_ = true;
  // Keep the address, not a pointer to a possibly short-lived alias.
  for (UINT i = 0; i < n; ++i) immediate_writes.push_back(p[i].Dest);
  std::vector<D3D12_WRITEBUFFERIMMEDIATE_MODE> modes;
  if (m && replay_wanted()) modes.assign(m, m + n);
  std::vector<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> t(p, p + n);
  FOR_G {
    for (UINT i = 0; i < n; ++i) t[i].Dest = dev_->xlate_va(p[i].Dest, g);
    lv<ID3D12GraphicsCommandList2>(2, g)->WriteBufferImmediate(n, t.data(), m);
    if (replay_wanted()) replay_[g].push_back([=](ID3D12GraphicsCommandList* c) {
      ComPtr<ID3D12GraphicsCommandList2> c2;
      HRESULT hr = c->QueryInterface(IID_PPV_ARGS(&c2));
      if (SUCCEEDED(hr)) c2->WriteBufferImmediate(n, t.data(), modes.empty() ? nullptr : modes.data());
      return hr;
    });
  }
} catch (const std::bad_alloc&) {
  recording_error_ = E_OUTOFMEMORY;
}
void VList::SetProtectedResourceSession(ID3D12ProtectedResourceSession* s) {
  if (s) { dropped("SetProtectedResourceSession"); return; }
  FOR_G lv<ID3D12GraphicsCommandList3>(3, g)->SetProtectedResourceSession(nullptr);
}

// ---- 4: render passes (implemented), raytracing / meta commands (dropped) ----
void VList::BeginRenderPass(UINT n, const D3D12_RENDER_PASS_RENDER_TARGET_DESC* rts,
                            const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC* ds, D3D12_RENDER_PASS_FLAGS flags) {
  gpu_work_ = true;
  D3D12_RENDER_PASS_RENDER_TARGET_DESC t[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT];
  if (n > std::size(t) || (n && !rts)) { recording_error_ = E_INVALIDARG; return; }
  if (n) std::copy_n(rts, n, t);
  FOR_G {
    for (UINT i = 0; i < n; ++i) {
      t[i].cpuDescriptor = dev_->xlate_cpu(rts[i].cpuDescriptor, g);
      auto& e = t[i].EndingAccess;
      if (e.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
        e.Resolve.pSrcResource = R(rts[i].EndingAccess.Resolve.pSrcResource, g);
        e.Resolve.pDstResource = R(rts[i].EndingAccess.Resolve.pDstResource, g);
      }
    }
    D3D12_RENDER_PASS_DEPTH_STENCIL_DESC d;
    if (ds) {
      d = *ds;
      d.cpuDescriptor = dev_->xlate_cpu(ds->cpuDescriptor, g);
      if (d.DepthEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
        d.DepthEndingAccess.Resolve.pSrcResource = R(ds->DepthEndingAccess.Resolve.pSrcResource, g);
        d.DepthEndingAccess.Resolve.pDstResource = R(ds->DepthEndingAccess.Resolve.pDstResource, g);
      }
      if (d.StencilEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
        d.StencilEndingAccess.Resolve.pSrcResource = R(ds->StencilEndingAccess.Resolve.pSrcResource, g);
        d.StencilEndingAccess.Resolve.pDstResource = R(ds->StencilEndingAccess.Resolve.pDstResource, g);
      }
    }
    lv<ID3D12GraphicsCommandList4>(4, g)->BeginRenderPass(n, n ? t : nullptr, ds ? &d : nullptr, flags);
  }
}
void VList::EndRenderPass() { FOR_G lv<ID3D12GraphicsCommandList4>(4, g)->EndRenderPass(); }
void VList::InitializeMetaCommand(ID3D12MetaCommand*, const void*, SIZE_T) { /* VYR_STUB */ dropped("InitializeMetaCommand"); }
void VList::ExecuteMetaCommand(ID3D12MetaCommand*, const void*, SIZE_T) { /* VYR_STUB */ dropped("ExecuteMetaCommand"); }
void VList::BuildRaytracingAccelerationStructure(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*, UINT,
                                                 const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*) { /* VYR_STUB */
  dropped("BuildRaytracingAccelerationStructure");
}
void VList::EmitRaytracingAccelerationStructurePostbuildInfo(const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*,
                                                             UINT, const D3D12_GPU_VIRTUAL_ADDRESS*) { /* VYR_STUB */
  dropped("EmitRaytracingAccelerationStructurePostbuildInfo");
}
void VList::CopyRaytracingAccelerationStructure(D3D12_GPU_VIRTUAL_ADDRESS, D3D12_GPU_VIRTUAL_ADDRESS,
                                                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) { /* VYR_STUB */
  dropped("CopyRaytracingAccelerationStructure");
}
void VList::SetPipelineState1(ID3D12StateObject*) { /* VYR_STUB */ dropped("SetPipelineState1"); }
void VList::DispatchRays(const D3D12_DISPATCH_RAYS_DESC*) { /* VYR_STUB */ dropped("DispatchRays"); }

// ---- 5, 6: variable rate shading, mesh shaders --------------------------------
void VList::RSSetShadingRate(D3D12_SHADING_RATE r, const D3D12_SHADING_RATE_COMBINER* c) {
  FOR_G lv<ID3D12GraphicsCommandList5>(5, g)->RSSetShadingRate(r, c);
}
void VList::RSSetShadingRateImage(ID3D12Resource* img) {
  FOR_G lv<ID3D12GraphicsCommandList5>(5, g)->RSSetShadingRateImage(R(img, g));
}
void VList::DispatchMesh(UINT x, UINT y, UINT z) { gpu_work_ = true; FOR_G lv<ID3D12GraphicsCommandList6>(6, g)->DispatchMesh(x, y, z); }

// ---- 7: enhanced barriers ----------------------------------------------------
void VList::Barrier(UINT32 n, const D3D12_BARRIER_GROUP* groups) try {
  if (!n) return;
  std::vector<D3D12_BARRIER_GROUP> t(groups, groups + n);
  std::vector<std::vector<D3D12_TEXTURE_BARRIER>> tex(n);
  std::vector<std::vector<D3D12_BUFFER_BARRIER>> buf(n);
  FOR_G {
    for (UINT32 i = 0; i < n; ++i) {
      const auto& src = groups[i];
      if (src.Type == D3D12_BARRIER_TYPE_TEXTURE) {
        tex[i].assign(src.pTextureBarriers, src.pTextureBarriers + src.NumBarriers);
        for (auto& b : tex[i]) b.pResource = R(b.pResource, g);
        t[i].pTextureBarriers = tex[i].data();
      } else if (src.Type == D3D12_BARRIER_TYPE_BUFFER) {
        buf[i].assign(src.pBufferBarriers, src.pBufferBarriers + src.NumBarriers);
        for (auto& b : buf[i]) b.pResource = R(b.pResource, g);
        t[i].pBufferBarriers = buf[i].data();
      }
    }
    lv<ID3D12GraphicsCommandList7>(7, g)->Barrier(n, t.data());
    if (replay_wanted()) {
      // Self-contained copy: the application's barrier arrays are gone at replay time.
      struct Rec {
        std::vector<D3D12_BARRIER_GROUP> grp;
        std::vector<std::vector<D3D12_TEXTURE_BARRIER>> tex;
        std::vector<std::vector<D3D12_BUFFER_BARRIER>> buf;
        std::vector<std::vector<D3D12_GLOBAL_BARRIER>> glob;
      };
      auto r = std::make_shared<Rec>();
      r->grp = t;
      r->tex = tex;
      r->buf = buf;
      r->glob.resize(n);
      for (UINT32 i = 0; i < n; ++i) {
        if (t[i].Type == D3D12_BARRIER_TYPE_TEXTURE) {
          r->grp[i].pTextureBarriers = r->tex[i].data();
        } else if (t[i].Type == D3D12_BARRIER_TYPE_BUFFER) {
          r->grp[i].pBufferBarriers = r->buf[i].data();
        } else {
          r->glob[i].assign(groups[i].pGlobalBarriers, groups[i].pGlobalBarriers + groups[i].NumBarriers);
          r->grp[i].pGlobalBarriers = r->glob[i].data();
        }
      }
      replay_[g].push_back([r](ID3D12GraphicsCommandList* c) {
        ComPtr<ID3D12GraphicsCommandList7> c7;
        HRESULT hr = c->QueryInterface(IID_PPV_ARGS(&c7));
        if (SUCCEEDED(hr)) c7->Barrier(UINT32(r->grp.size()), r->grp.data());
        return hr;
      });
    }
  }
} catch (const std::bad_alloc&) {
  recording_error_ = E_OUTOFMEMORY;
}

// ---- 8, 9 ---------------------------------------------------------------------
void VList::OMSetFrontAndBackStencilRef(UINT f, UINT b) {
  FOR_G lv<ID3D12GraphicsCommandList8>(8, g)->OMSetFrontAndBackStencilRef(f, b);
}
void VList::RSSetDepthBias(FLOAT a, FLOAT b, FLOAT c) { FOR_G lv<ID3D12GraphicsCommandList9>(9, g)->RSSetDepthBias(a, b, c); }
void VList::IASetIndexBufferStripCutValue(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE v) {
  FOR_G lv<ID3D12GraphicsCommandList9>(9, g)->IASetIndexBufferStripCutValue(v);
}

// ---- 10: work graphs (dropped) ---------------------------------------------------
void VList::SetProgram(const D3D12_SET_PROGRAM_DESC*) { /* VYR_STUB */ dropped("SetProgram (work graphs)"); }
void VList::DispatchGraph(const D3D12_DISPATCH_GRAPH_DESC*) { /* VYR_STUB */ dropped("DispatchGraph (work graphs)"); }

}  // namespace vyrl
