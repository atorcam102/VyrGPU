// VyrGPU layer - virtual graphics command list: every call is recorded into
// one physical command list per GPU, with resources, descriptor handles and
// GPU virtual addresses translated to that GPU's objects.
#pragma once

#include "vdevice.h"

#include <functional>

namespace vyrl {

class VList : public VChild<ID3D12GraphicsCommandList10> {
 public:
  VList(VDevice* d, D3D12_COMMAND_LIST_TYPE t) : VChild(d), type_(t) {}
  ComPtr<ID3D12GraphicsCommandList> l[kMaxGpus];
  // Physical list g as ID3D12GraphicsCommandListN, cached at creation.
  ComPtr<IUnknown> lv_[11][kMaxGpus];
  int ver_ = 0;  // highest version available on every physical list
  void init_versions();
  template <class T>
  T* lv(int v, int g) const { return static_cast<T*>(lv_[v][g].Get()); }
  D3D12_COMMAND_LIST_TYPE type_;
  struct ReadbackWrite {
    VResource* resource;
    VResource::WriteRange range;
  };
  std::vector<ReadbackWrite> readback_writes;
  std::vector<D3D12_GPU_VIRTUAL_ADDRESS> immediate_writes;
  struct QueryUse {
    VQueryHeap* heap;
    UINT first, count;
    bool resolve;
  };
  std::vector<QueryUse> queries_;
  HRESULT recording_error_ = S_OK;
  void track_query(VQueryHeap* heap, UINT first, UINT count, bool resolve);
  // Set by any command that renders, computes, clears or resolves. A list
  // without such work only moves data (texture/buffer uploads, copies,
  // barriers) and is executed on every GPU in AFR: the data it writes is
  // used by later frames, which may run on another GPU.
  bool gpu_work_ = false;
  bool has_copy_ = false;
  // AFR: this list's data-moving commands (copies and barriers), already
  // translated for each GPU. When the list executes on one GPU only, the
  // other GPUs replay them, so data the application uploads in that frame
  // (vertex buffers, texture atlases) also reaches the GPUs that render later
  // frames. Draws and dispatches are never replayed.
  std::vector<std::function<HRESULT(ID3D12GraphicsCommandList*)>> replay_[kMaxGpus];
  bool replay_wanted() const { return config().mode == Mode::AFR && dev_->n() > 1; }

  D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE GetType() override { return type_; }
  HRESULT STDMETHODCALLTYPE Close() override;
  HRESULT STDMETHODCALLTYPE Reset(ID3D12CommandAllocator*, ID3D12PipelineState*) override;
  void STDMETHODCALLTYPE ClearState(ID3D12PipelineState*) override;
  void STDMETHODCALLTYPE DrawInstanced(UINT, UINT, UINT, UINT) override;
  void STDMETHODCALLTYPE DrawIndexedInstanced(UINT, UINT, UINT, INT, UINT) override;
  void STDMETHODCALLTYPE Dispatch(UINT, UINT, UINT) override;
  void STDMETHODCALLTYPE CopyBufferRegion(ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64) override;
  void STDMETHODCALLTYPE CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT,
                                           const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*) override;
  void STDMETHODCALLTYPE CopyResource(ID3D12Resource*, ID3D12Resource*) override;
  void STDMETHODCALLTYPE CopyTiles(ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*,
                                   ID3D12Resource*, UINT64, D3D12_TILE_COPY_FLAGS) override;
  void STDMETHODCALLTYPE ResolveSubresource(ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT) override;
  void STDMETHODCALLTYPE IASetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY) override;
  void STDMETHODCALLTYPE RSSetViewports(UINT, const D3D12_VIEWPORT*) override;
  void STDMETHODCALLTYPE RSSetScissorRects(UINT, const D3D12_RECT*) override;
  void STDMETHODCALLTYPE OMSetBlendFactor(const FLOAT[4]) override;
  void STDMETHODCALLTYPE OMSetStencilRef(UINT) override;
  void STDMETHODCALLTYPE SetPipelineState(ID3D12PipelineState*) override;
  void STDMETHODCALLTYPE ResourceBarrier(UINT, const D3D12_RESOURCE_BARRIER*) override;
  void STDMETHODCALLTYPE ExecuteBundle(ID3D12GraphicsCommandList*) override;
  void STDMETHODCALLTYPE SetDescriptorHeaps(UINT, ID3D12DescriptorHeap* const*) override;
  void STDMETHODCALLTYPE SetComputeRootSignature(ID3D12RootSignature*) override;
  void STDMETHODCALLTYPE SetGraphicsRootSignature(ID3D12RootSignature*) override;
  void STDMETHODCALLTYPE SetComputeRootDescriptorTable(UINT, D3D12_GPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE SetGraphicsRootDescriptorTable(UINT, D3D12_GPU_DESCRIPTOR_HANDLE) override;
  void STDMETHODCALLTYPE SetComputeRoot32BitConstant(UINT, UINT, UINT) override;
  void STDMETHODCALLTYPE SetGraphicsRoot32BitConstant(UINT, UINT, UINT) override;
  void STDMETHODCALLTYPE SetComputeRoot32BitConstants(UINT, UINT, const void*, UINT) override;
  void STDMETHODCALLTYPE SetGraphicsRoot32BitConstants(UINT, UINT, const void*, UINT) override;
  void STDMETHODCALLTYPE SetComputeRootConstantBufferView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override;
  void STDMETHODCALLTYPE SetGraphicsRootConstantBufferView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override;
  void STDMETHODCALLTYPE SetComputeRootShaderResourceView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override;
  void STDMETHODCALLTYPE SetGraphicsRootShaderResourceView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override;
  void STDMETHODCALLTYPE SetComputeRootUnorderedAccessView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override;
  void STDMETHODCALLTYPE SetGraphicsRootUnorderedAccessView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) override;
  void STDMETHODCALLTYPE IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW*) override;
  void STDMETHODCALLTYPE IASetVertexBuffers(UINT, UINT, const D3D12_VERTEX_BUFFER_VIEW*) override;
  void STDMETHODCALLTYPE SOSetTargets(UINT, UINT, const D3D12_STREAM_OUTPUT_BUFFER_VIEW*) override;
  void STDMETHODCALLTYPE OMSetRenderTargets(UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                                            const D3D12_CPU_DESCRIPTOR_HANDLE*) override;
  void STDMETHODCALLTYPE ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, FLOAT, UINT8, UINT,
                                               const D3D12_RECT*) override;
  void STDMETHODCALLTYPE ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE, const FLOAT[4], UINT, const D3D12_RECT*) override;
  void STDMETHODCALLTYPE ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
                                                      ID3D12Resource*, const UINT[4], UINT, const D3D12_RECT*) override;
  void STDMETHODCALLTYPE ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
                                                       ID3D12Resource*, const FLOAT[4], UINT, const D3D12_RECT*) override;
  void STDMETHODCALLTYPE DiscardResource(ID3D12Resource*, const D3D12_DISCARD_REGION*) override;
  void STDMETHODCALLTYPE BeginQuery(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT) override;
  void STDMETHODCALLTYPE EndQuery(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT) override;
  void STDMETHODCALLTYPE ResolveQueryData(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT, UINT, ID3D12Resource*, UINT64) override;
  void STDMETHODCALLTYPE SetPredication(ID3D12Resource*, UINT64, D3D12_PREDICATION_OP) override;
  void STDMETHODCALLTYPE SetMarker(UINT, const void*, UINT) override;
  void STDMETHODCALLTYPE BeginEvent(UINT, const void*, UINT) override;
  void STDMETHODCALLTYPE EndEvent() override;
  void STDMETHODCALLTYPE ExecuteIndirect(ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*,
                                         UINT64) override;
  // ---- ID3D12GraphicsCommandList1 .. 10 (vlist_ext.cpp) ---------------------------
  void STDMETHODCALLTYPE AtomicCopyBufferUINT(ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT, ID3D12Resource* const*,
                                              const D3D12_SUBRESOURCE_RANGE_UINT64*) override;
  void STDMETHODCALLTYPE AtomicCopyBufferUINT64(ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT,
                                                ID3D12Resource* const*, const D3D12_SUBRESOURCE_RANGE_UINT64*) override;
  void STDMETHODCALLTYPE OMSetDepthBounds(FLOAT, FLOAT) override;
  void STDMETHODCALLTYPE SetSamplePositions(UINT, UINT, D3D12_SAMPLE_POSITION*) override;
  void STDMETHODCALLTYPE ResolveSubresourceRegion(ID3D12Resource*, UINT, UINT, UINT, ID3D12Resource*, UINT, D3D12_RECT*,
                                                  DXGI_FORMAT, D3D12_RESOLVE_MODE) override;
  void STDMETHODCALLTYPE SetViewInstanceMask(UINT) override;
  void STDMETHODCALLTYPE WriteBufferImmediate(UINT, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*,
                                              const D3D12_WRITEBUFFERIMMEDIATE_MODE*) override;
  void STDMETHODCALLTYPE SetProtectedResourceSession(ID3D12ProtectedResourceSession*) override;
  void STDMETHODCALLTYPE BeginRenderPass(UINT, const D3D12_RENDER_PASS_RENDER_TARGET_DESC*,
                                         const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC*, D3D12_RENDER_PASS_FLAGS) override;
  void STDMETHODCALLTYPE EndRenderPass() override;
  void STDMETHODCALLTYPE InitializeMetaCommand(ID3D12MetaCommand*, const void*, SIZE_T) override;
  void STDMETHODCALLTYPE ExecuteMetaCommand(ID3D12MetaCommand*, const void*, SIZE_T) override;
  void STDMETHODCALLTYPE BuildRaytracingAccelerationStructure(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*, UINT,
                                                              const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*) override;
  void STDMETHODCALLTYPE EmitRaytracingAccelerationStructurePostbuildInfo(
      const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*, UINT, const D3D12_GPU_VIRTUAL_ADDRESS*) override;
  void STDMETHODCALLTYPE CopyRaytracingAccelerationStructure(D3D12_GPU_VIRTUAL_ADDRESS, D3D12_GPU_VIRTUAL_ADDRESS,
                                                             D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) override;
  void STDMETHODCALLTYPE SetPipelineState1(ID3D12StateObject*) override;
  void STDMETHODCALLTYPE DispatchRays(const D3D12_DISPATCH_RAYS_DESC*) override;
  void STDMETHODCALLTYPE RSSetShadingRate(D3D12_SHADING_RATE, const D3D12_SHADING_RATE_COMBINER*) override;
  void STDMETHODCALLTYPE RSSetShadingRateImage(ID3D12Resource*) override;
  void STDMETHODCALLTYPE DispatchMesh(UINT, UINT, UINT) override;
  void STDMETHODCALLTYPE Barrier(UINT32, const D3D12_BARRIER_GROUP*) override;
  void STDMETHODCALLTYPE OMSetFrontAndBackStencilRef(UINT, UINT) override;
  void STDMETHODCALLTYPE RSSetDepthBias(FLOAT, FLOAT, FLOAT) override;
  void STDMETHODCALLTYPE IASetIndexBufferStripCutValue(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE) override;
  void STDMETHODCALLTYPE SetProgram(const D3D12_SET_PROGRAM_DESC*) override;
  void STDMETHODCALLTYPE DispatchGraph(const D3D12_DISPATCH_GRAPH_DESC*) override;

 protected:
  IUnknown* runtime_delegate() override { return l[0].Get(); }
  bool supports(REFIID riid) override;
  void on_name() override;
  void note_readback(ID3D12Resource* r, VResource::WriteRange range);
  void note_texture_readback(const D3D12_TEXTURE_COPY_LOCATION& dst, UINT x, UINT y, UINT z,
                             const D3D12_TEXTURE_COPY_LOCATION& src, const D3D12_BOX* box);
  void atomic_copy(bool wide, ID3D12Resource* dst, UINT64 doff, ID3D12Resource* src, UINT64 soff,
                   UINT n, ID3D12Resource* const* deps, const D3D12_SUBRESOURCE_RANGE_UINT64* ranges);
};

}  // namespace vyrl
