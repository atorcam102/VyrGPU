// VyrGPU layer - virtual graphics command list: every call is recorded into
// one physical command list per GPU, with resources, descriptor handles and
// GPU virtual addresses translated to that GPU's objects.
#pragma once

#include "vdevice.h"

namespace vyrl {

class VList : public VChild<ID3D12GraphicsCommandList> {
 public:
  VList(VDevice* d, D3D12_COMMAND_LIST_TYPE t) : VChild(d), type_(t) {}
  ComPtr<ID3D12GraphicsCommandList> l[kMaxGpus];
  D3D12_COMMAND_LIST_TYPE type_;
  std::vector<VResource*> readback_writes;  // resources whose CPU copy depends on the executing GPU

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

 protected:
  bool supports(REFIID riid) override {
    return riid == __uuidof(ID3D12GraphicsCommandList) || riid == __uuidof(ID3D12CommandList) ||
           riid == __uuidof(ID3D12DeviceChild) || riid == __uuidof(ID3D12Object);
  }
  void on_name() override;
  void note_readback(ID3D12Resource* r);
};

}  // namespace vyrl
