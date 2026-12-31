#include "vlist.h"

#include <vector>

namespace vyrl {

#define FOR_G for (int g = 0; g < dev_->n(); ++g)

static inline ID3D12Resource* R(ID3D12Resource* r, int g) { return r ? V_<VResource>(r)->r[g].Get() : nullptr; }
static inline ID3D12PipelineState* P(ID3D12PipelineState* p, int g) { return p ? V_<VPipeline>(p)->p[g].Get() : nullptr; }
static inline ID3D12RootSignature* RS(ID3D12RootSignature* p, int g) { return p ? V_<VRootSig>(p)->r[g].Get() : nullptr; }

void VList::on_name() {
  ID3D12GraphicsCommandList* a[kMaxGpus];
  FOR_G a[g] = l[g].Get();
  name_all(name_, a, dev_->n());
}

void VList::note_readback(ID3D12Resource* r) {
  if (r && V_<VResource>(r)->readback_) readback_writes.push_back(V_<VResource>(r));
}

HRESULT VList::Close() {
  HRESULT hr = recording_failed_ ? E_OUTOFMEMORY : S_OK;
  FOR_G {
    HRESULT h = l[g]->Close();
    if (FAILED(h)) hr = h;
  }
  return hr;
}

HRESULT VList::Reset(ID3D12CommandAllocator* a, ID3D12PipelineState* p) {
  readback_writes.clear();
  immediate_writes.clear();
  queries_.clear();
  recording_failed_ = false;
  gpu_work_ = false;
  has_copy_ = false;
  for (auto& r : replay_) r.clear();
  HRESULT hr = S_OK;
  FOR_G {
    HRESULT h = l[g]->Reset(V_<VAllocator>(a)->a[g].Get(), P(p, g));
    if (FAILED(h)) hr = h;
  }
  return hr;
}

void VList::ClearState(ID3D12PipelineState* p) { FOR_G l[g]->ClearState(P(p, g)); }
void VList::DrawInstanced(UINT a, UINT b, UINT c, UINT d) { gpu_work_ = true; FOR_G l[g]->DrawInstanced(a, b, c, d); }
void VList::DrawIndexedInstanced(UINT a, UINT b, UINT c, INT d, UINT e) { gpu_work_ = true; FOR_G l[g]->DrawIndexedInstanced(a, b, c, d, e); }
void VList::Dispatch(UINT x, UINT y, UINT z) { gpu_work_ = true; FOR_G l[g]->Dispatch(x, y, z); }

void VList::CopyBufferRegion(ID3D12Resource* dst, UINT64 doff, ID3D12Resource* src, UINT64 soff, UINT64 n) {
  has_copy_ = true;
  note_readback(dst);
  const bool rec = replay_wanted();
  FOR_G {
    ID3D12Resource *d = R(dst, g), *s = R(src, g);
    l[g]->CopyBufferRegion(d, doff, s, soff, n);
    if (rec) replay_[g].push_back([=](ID3D12GraphicsCommandList* c) {
      c->CopyBufferRegion(d, doff, s, soff, n);
      return S_OK;
    });
  }
}

void VList::CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
                              const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) {
  has_copy_ = true;
  note_readback(dst->pResource);
  const bool rec = replay_wanted();
  const bool has_box = box != nullptr;
  const D3D12_BOX bx = box ? *box : D3D12_BOX{};
  FOR_G {
    D3D12_TEXTURE_COPY_LOCATION d = *dst, s = *src;
    d.pResource = R(dst->pResource, g);
    s.pResource = R(src->pResource, g);
    l[g]->CopyTextureRegion(&d, x, y, z, &s, box);
    if (rec) replay_[g].push_back([=](ID3D12GraphicsCommandList* c) {
      c->CopyTextureRegion(&d, x, y, z, &s, has_box ? &bx : nullptr);
      return S_OK;
    });
  }
}

void VList::CopyResource(ID3D12Resource* dst, ID3D12Resource* src) {
  has_copy_ = true;
  note_readback(dst);
  const bool rec = replay_wanted();
  FOR_G {
    ID3D12Resource *d = R(dst, g), *s = R(src, g);
    l[g]->CopyResource(d, s);
    if (rec) replay_[g].push_back([=](ID3D12GraphicsCommandList* c) {
      c->CopyResource(d, s);
      return S_OK;
    });
  }
}

void VList::CopyTiles(ID3D12Resource* t, const D3D12_TILED_RESOURCE_COORDINATE* c, const D3D12_TILE_REGION_SIZE* s,
                      ID3D12Resource* b, UINT64 o, D3D12_TILE_COPY_FLAGS f) {
  FOR_G l[g]->CopyTiles(R(t, g), c, s, R(b, g), o, f);
}

void VList::ResolveSubresource(ID3D12Resource* d, UINT ds, ID3D12Resource* s, UINT ss, DXGI_FORMAT f) {
  gpu_work_ = true;
  FOR_G l[g]->ResolveSubresource(R(d, g), ds, R(s, g), ss, f);
}

void VList::IASetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY t) { FOR_G l[g]->IASetPrimitiveTopology(t); }
void VList::RSSetViewports(UINT n, const D3D12_VIEWPORT* v) { FOR_G l[g]->RSSetViewports(n, v); }
void VList::RSSetScissorRects(UINT n, const D3D12_RECT* r) { FOR_G l[g]->RSSetScissorRects(n, r); }
void VList::OMSetBlendFactor(const FLOAT f[4]) { FOR_G l[g]->OMSetBlendFactor(f); }
void VList::OMSetStencilRef(UINT s) { FOR_G l[g]->OMSetStencilRef(s); }
void VList::SetPipelineState(ID3D12PipelineState* p) { FOR_G l[g]->SetPipelineState(P(p, g)); }

void VList::ResourceBarrier(UINT n, const D3D12_RESOURCE_BARRIER* b) {
  std::vector<D3D12_RESOURCE_BARRIER> t(b, b + n);
  FOR_G {
    for (UINT i = 0; i < n; ++i) {
      switch (b[i].Type) {
        case D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: t[i].Transition.pResource = R(b[i].Transition.pResource, g); break;
        case D3D12_RESOURCE_BARRIER_TYPE_ALIASING:
          t[i].Aliasing.pResourceBefore = R(b[i].Aliasing.pResourceBefore, g);
          t[i].Aliasing.pResourceAfter = R(b[i].Aliasing.pResourceAfter, g);
          break;
        case D3D12_RESOURCE_BARRIER_TYPE_UAV: t[i].UAV.pResource = R(b[i].UAV.pResource, g); break;
      }
    }
    l[g]->ResourceBarrier(n, t.data());
    if (replay_wanted()) replay_[g].push_back([v = t](ID3D12GraphicsCommandList* c) {
      c->ResourceBarrier(UINT(v.size()), v.data());
      return S_OK;
    });
  }
}

void VList::ExecuteBundle(ID3D12GraphicsCommandList* b) { gpu_work_ = true; FOR_G l[g]->ExecuteBundle(V_<VList>(b)->l[g].Get()); }

void VList::SetDescriptorHeaps(UINT n, ID3D12DescriptorHeap* const* h) {
  ID3D12DescriptorHeap* t[8];
  FOR_G {
    for (UINT i = 0; i < n && i < 8; ++i) t[i] = h[i] ? V_<VDescHeap>(h[i])->h[g].Get() : nullptr;
    l[g]->SetDescriptorHeaps(n, t);
  }
}

void VList::SetComputeRootSignature(ID3D12RootSignature* r) { FOR_G l[g]->SetComputeRootSignature(RS(r, g)); }
void VList::SetGraphicsRootSignature(ID3D12RootSignature* r) { FOR_G l[g]->SetGraphicsRootSignature(RS(r, g)); }
void VList::SetComputeRootDescriptorTable(UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) {
  FOR_G l[g]->SetComputeRootDescriptorTable(i, dev_->xlate_gpu(h, g));
}
void VList::SetGraphicsRootDescriptorTable(UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) {
  FOR_G l[g]->SetGraphicsRootDescriptorTable(i, dev_->xlate_gpu(h, g));
}
void VList::SetComputeRoot32BitConstant(UINT i, UINT v, UINT o) { FOR_G l[g]->SetComputeRoot32BitConstant(i, v, o); }
void VList::SetGraphicsRoot32BitConstant(UINT i, UINT v, UINT o) { FOR_G l[g]->SetGraphicsRoot32BitConstant(i, v, o); }
void VList::SetComputeRoot32BitConstants(UINT i, UINT n, const void* d, UINT o) {
  FOR_G l[g]->SetComputeRoot32BitConstants(i, n, d, o);
}
void VList::SetGraphicsRoot32BitConstants(UINT i, UINT n, const void* d, UINT o) {
  FOR_G l[g]->SetGraphicsRoot32BitConstants(i, n, d, o);
}
void VList::SetComputeRootConstantBufferView(UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
  FOR_G l[g]->SetComputeRootConstantBufferView(i, dev_->xlate_va(a, g));
}
void VList::SetGraphicsRootConstantBufferView(UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
  FOR_G l[g]->SetGraphicsRootConstantBufferView(i, dev_->xlate_va(a, g));
}
void VList::SetComputeRootShaderResourceView(UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
  FOR_G l[g]->SetComputeRootShaderResourceView(i, dev_->xlate_va(a, g));
}
void VList::SetGraphicsRootShaderResourceView(UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
  FOR_G l[g]->SetGraphicsRootShaderResourceView(i, dev_->xlate_va(a, g));
}
void VList::SetComputeRootUnorderedAccessView(UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
  FOR_G l[g]->SetComputeRootUnorderedAccessView(i, dev_->xlate_va(a, g));
}
void VList::SetGraphicsRootUnorderedAccessView(UINT i, D3D12_GPU_VIRTUAL_ADDRESS a) {
  FOR_G l[g]->SetGraphicsRootUnorderedAccessView(i, dev_->xlate_va(a, g));
}

void VList::IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* v) {
  FOR_G {
    if (!v) { l[g]->IASetIndexBuffer(nullptr); continue; }
    D3D12_INDEX_BUFFER_VIEW t = *v;
    t.BufferLocation = dev_->xlate_va(v->BufferLocation, g);
    l[g]->IASetIndexBuffer(&t);
  }
}

void VList::IASetVertexBuffers(UINT s, UINT n, const D3D12_VERTEX_BUFFER_VIEW* v) {
  std::vector<D3D12_VERTEX_BUFFER_VIEW> t(v ? v : nullptr, v ? v + n : nullptr);
  FOR_G {
    if (!v) { l[g]->IASetVertexBuffers(s, n, nullptr); continue; }
    for (UINT i = 0; i < n; ++i) t[i].BufferLocation = dev_->xlate_va(v[i].BufferLocation, g);
    l[g]->IASetVertexBuffers(s, n, t.data());
  }
}

void VList::SOSetTargets(UINT s, UINT n, const D3D12_STREAM_OUTPUT_BUFFER_VIEW* v) {
  std::vector<D3D12_STREAM_OUTPUT_BUFFER_VIEW> t(v ? v : nullptr, v ? v + n : nullptr);
  FOR_G {
    if (!v) { l[g]->SOSetTargets(s, n, nullptr); continue; }
    for (UINT i = 0; i < n; ++i) {
      t[i].BufferLocation = dev_->xlate_va(v[i].BufferLocation, g);
      t[i].BufferFilledSizeLocation = dev_->xlate_va(v[i].BufferFilledSizeLocation, g);
    }
    l[g]->SOSetTargets(s, n, t.data());
  }
}

void VList::OMSetRenderTargets(UINT n, const D3D12_CPU_DESCRIPTOR_HANDLE* rt, BOOL single,
                               const D3D12_CPU_DESCRIPTOR_HANDLE* ds) {
  D3D12_CPU_DESCRIPTOR_HANDLE t[8];
  FOR_G {
    UINT cnt = single ? (n ? 1 : 0) : n;
    for (UINT i = 0; i < cnt && i < 8; ++i) t[i] = dev_->xlate_cpu(rt[i], g);
    D3D12_CPU_DESCRIPTOR_HANDLE d;
    if (ds) d = dev_->xlate_cpu(*ds, g);
    l[g]->OMSetRenderTargets(n, rt ? t : nullptr, single, ds ? &d : nullptr);
  }
}

void VList::ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE h, D3D12_CLEAR_FLAGS f, FLOAT d, UINT8 s, UINT n,
                                  const D3D12_RECT* r) {
  gpu_work_ = true;
  FOR_G l[g]->ClearDepthStencilView(dev_->xlate_cpu(h, g), f, d, s, n, r);
}
void VList::ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE h, const FLOAT c[4], UINT n, const D3D12_RECT* r) {
  gpu_work_ = true;
  FOR_G l[g]->ClearRenderTargetView(dev_->xlate_cpu(h, g), c, n, r);
}
void VList::ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE gh, D3D12_CPU_DESCRIPTOR_HANDLE ch,
                                         ID3D12Resource* r, const UINT v[4], UINT n, const D3D12_RECT* rc) {
  gpu_work_ = true;
  FOR_G l[g]->ClearUnorderedAccessViewUint(dev_->xlate_gpu(gh, g), dev_->xlate_cpu(ch, g), R(r, g), v, n, rc);
}
void VList::ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE gh, D3D12_CPU_DESCRIPTOR_HANDLE ch,
                                          ID3D12Resource* r, const FLOAT v[4], UINT n, const D3D12_RECT* rc) {
  gpu_work_ = true;
  FOR_G l[g]->ClearUnorderedAccessViewFloat(dev_->xlate_gpu(gh, g), dev_->xlate_cpu(ch, g), R(r, g), v, n, rc);
}
void VList::DiscardResource(ID3D12Resource* r, const D3D12_DISCARD_REGION* d) { FOR_G l[g]->DiscardResource(R(r, g), d); }

void VList::track_query(VQueryHeap* heap, UINT first, UINT count, bool resolve) {
  if (!replay_wanted()) return;
  try {
    queries_.push_back({heap, first, count, resolve});
  } catch (const std::bad_alloc&) {
    recording_failed_ = true;
  }
}
void VList::BeginQuery(ID3D12QueryHeap* q, D3D12_QUERY_TYPE t, UINT i) {
  gpu_work_ = true;
  FOR_G l[g]->BeginQuery(V_<VQueryHeap>(q)->q[g].Get(), t, i);
}
void VList::EndQuery(ID3D12QueryHeap* q, D3D12_QUERY_TYPE t, UINT i) {
  gpu_work_ = true;
  track_query(V_<VQueryHeap>(q), i, 1, false);
  FOR_G l[g]->EndQuery(V_<VQueryHeap>(q)->q[g].Get(), t, i);
}
void VList::ResolveQueryData(ID3D12QueryHeap* q, D3D12_QUERY_TYPE t, UINT s, UINT n, ID3D12Resource* d, UINT64 o) {
  if (!V_<VResource>(d)->readback_) gpu_work_ = true;
  track_query(V_<VQueryHeap>(q), s, n, true);
  note_readback(d);
  FOR_G l[g]->ResolveQueryData(V_<VQueryHeap>(q)->q[g].Get(), t, s, n, R(d, g), o);
}
void VList::SetPredication(ID3D12Resource* b, UINT64 o, D3D12_PREDICATION_OP op) { FOR_G l[g]->SetPredication(R(b, g), o, op); }
void VList::SetMarker(UINT m, const void* d, UINT s) { FOR_G l[g]->SetMarker(m, d, s); }
void VList::BeginEvent(UINT m, const void* d, UINT s) { FOR_G l[g]->BeginEvent(m, d, s); }
void VList::EndEvent() { FOR_G l[g]->EndEvent(); }
void VList::ExecuteIndirect(ID3D12CommandSignature* s, UINT max, ID3D12Resource* a, UINT64 ao, ID3D12Resource* c,
                            UINT64 co) {
  gpu_work_ = true;
  FOR_G l[g]->ExecuteIndirect(V_<VCmdSig>(s)->s[g].Get(), max, R(a, g), ao, R(c, g), co);
}

}  // namespace vyrl
