#include "core/compute.h"

#include <d3dcompiler.h>
#include <algorithm>

namespace vyr {

namespace {

const char* kHlsl = R"HLSL(
cbuffer Args : register(b0) { uint c0, c1, c2, c3, c4, c5, c6, c7; };
RWByteAddressBuffer U0 : register(u0);
RWByteAddressBuffer U1 : register(u1);

#define GROUP 256
#define GROUPS_X 4096

uint mix32(uint x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
// 64-bit word index split in (lo, hi); emulated carry.
uint pattern_word(uint lo, uint hi, uint seed) { return mix32(lo ^ mix32(hi + seed)); }

uint thread_id(uint3 g, uint gi) { return (g.y * GROUPS_X + g.x) * GROUP + gi; }
uint thread_count() { return c7; }  // total launched threads

// ---- Fill: c0 = nvec4, c1 = base_lo, c2 = base_hi, c3 = seed ----------------
[numthreads(GROUP,1,1)]
void Fill(uint3 g : SV_GroupID, uint gi : SV_GroupIndex) {
  for (uint v = thread_id(g, gi); v < c0; v += thread_count()) {
    uint w = v * 4;
    uint4 o;
    [unroll] for (uint k = 0; k < 4; ++k) {
      uint lo = c1 + w + k;
      uint hi = c2 + (lo < c1 ? 1 : 0);
      o[k] = pattern_word(lo, hi, c3);
    }
    U0.Store4(v * 16, o);
  }
}

// ---- Verify: same args; U1[0] += mismatches, U1[4] += checksum ---------------
groupshared uint gs_err[GROUP];
groupshared uint gs_sum[GROUP];
[numthreads(GROUP,1,1)]
void Verify(uint3 g : SV_GroupID, uint gi : SV_GroupIndex) {
  uint err = 0, sum = 0;
  for (uint v = thread_id(g, gi); v < c0; v += thread_count()) {
    uint w = v * 4;
    uint4 d = U0.Load4(v * 16);
    [unroll] for (uint k = 0; k < 4; ++k) {
      uint lo = c1 + w + k;
      uint hi = c2 + (lo < c1 ? 1 : 0);
      err += (d[k] != pattern_word(lo, hi, c3)) ? 1 : 0;
      sum += d[k];
    }
  }
  gs_err[gi] = err; gs_sum[gi] = sum;
  GroupMemoryBarrierWithGroupSync();
  for (uint s = GROUP / 2; s > 0; s >>= 1) {
    if (gi < s) { gs_err[gi] += gs_err[gi + s]; gs_sum[gi] += gs_sum[gi + s]; }
    GroupMemoryBarrierWithGroupSync();
  }
  if (gi == 0) { uint o; U1.InterlockedAdd(0, gs_err[0], o); U1.InterlockedAdd(4, gs_sum[0], o); }
}

// ---- HashWork: c0 = n, c1 = base_index, c2 = iters, c3 = use_src ------------
// U0 = dst, U1 = src (optional)
[numthreads(GROUP,1,1)]
void HashWork(uint3 g : SV_GroupID, uint gi : SV_GroupIndex) {
  for (uint i = thread_id(g, gi); i < c0; i += thread_count()) {
    uint x = c3 == 1 ? U1.Load(i * 4) : (c3 == 2 ? (U0.Load(i * 4) ^ U1.Load(i * 4)) : (c1 + i));
    for (uint k = 0; k < c2; ++k) x = mix32(x + k);
    U0.Store(i * 4, x);
  }
}

// ---- Axpy: c0 = nvec4; U0 = dst (rw), U1 = src -------------------------------
[numthreads(GROUP,1,1)]
void Axpy(uint3 g : SV_GroupID, uint gi : SV_GroupIndex) {
  for (uint v = thread_id(g, gi); v < c0; v += thread_count()) {
    uint4 s = U1.Load4(v * 16);
    uint4 d = U0.Load4(v * 16);
    U0.Store4(v * 16, s * 3 + d);
  }
}

// ---- ReduceSum: c0 = nvec4; U0 = src, U1[0] += sum ---------------------------
[numthreads(GROUP,1,1)]
void ReduceSum(uint3 g : SV_GroupID, uint gi : SV_GroupIndex) {
  uint sum = 0;
  for (uint v = thread_id(g, gi); v < c0; v += thread_count()) {
    uint4 s = U0.Load4(v * 16);
    sum += s.x + s.y + s.z + s.w;
  }
  gs_sum[gi] = sum;
  GroupMemoryBarrierWithGroupSync();
  for (uint s2 = GROUP / 2; s2 > 0; s2 >>= 1) {
    if (gi < s2) gs_sum[gi] += gs_sum[gi + s2];
    GroupMemoryBarrierWithGroupSync();
  }
  if (gi == 0) { uint o; U1.InterlockedAdd(0, gs_sum[0], o); }
}
)HLSL";

constexpr uint32_t kGroup = 256;
constexpr uint32_t kGroupsX = 4096;
constexpr uint32_t kMaxGroups = kGroupsX * 16;  // 65536 groups -> 16.7M threads

const char* kEntry[] = {"Fill", "Verify", "HashWork", "Axpy", "ReduceSum"};

ComPtr<ID3DBlob> compile(const char* entry) {
  ComPtr<ID3DBlob> code, err;
  HRESULT hr = D3DCompile(kHlsl, std::strlen(kHlsl), "vyr_kernels.hlsl", nullptr, nullptr, entry, "cs_5_1",
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
  if (FAILED(hr)) fail(std::string("HLSL compile failed: ") + (err ? (const char*)err->GetBufferPointer() : "?"));
  return code;
}

}  // namespace

ComputeKernels::ComputeKernels(Gpu& gpu) : gpu_(gpu) {
  D3D12_ROOT_PARAMETER p[3]{};
  p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  p[0].Constants.Num32BitValues = 8;
  p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  p[1].Descriptor.ShaderRegister = 0;
  p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  p[2].Descriptor.ShaderRegister = 1;
  D3D12_ROOT_SIGNATURE_DESC rd{3, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> blob, err;
  VYR_CHECK(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err));
  VYR_CHECK(gpu.device()->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root_)));
  for (int k = 0; k < static_cast<int>(Kernel::Count); ++k) {
    auto code = compile(kEntry[k]);
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root_.Get();
    pd.CS = {code->GetBufferPointer(), code->GetBufferSize()};
    VYR_CHECK(gpu.device()->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_[k])));
  }
}

void ComputeKernels::dispatch(ID3D12GraphicsCommandList* l, Kernel k, D3D12_GPU_VIRTUAL_ADDRESS u0,
                              D3D12_GPU_VIRTUAL_ADDRESS u1, const KernelArgs& args, uint32_t work_items) const {
  uint32_t groups = std::max<uint32_t>(1, std::min<uint32_t>((work_items + kGroup - 1) / kGroup, kMaxGroups));
  uint32_t gx = std::min(groups, kGroupsX);
  uint32_t gy = (groups + kGroupsX - 1) / kGroupsX;
  KernelArgs a = args;
  a.c[7] = gx * gy * kGroup;
  l->SetComputeRootSignature(root_.Get());
  l->SetPipelineState(pso_[static_cast<int>(k)].Get());
  l->SetComputeRoot32BitConstants(0, 8, a.c, 0);
  l->SetComputeRootUnorderedAccessView(1, u0);
  l->SetComputeRootUnorderedAccessView(2, u1 ? u1 : u0);
  l->Dispatch(gx, gy, 1);
}

void ComputeKernels::fill(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst, uint64_t nwords,
                          uint64_t base_word, uint32_t seed) const {
  KernelArgs a;
  a.c[0] = static_cast<uint32_t>(nwords / 4);
  a.c[1] = static_cast<uint32_t>(base_word);
  a.c[2] = static_cast<uint32_t>(base_word >> 32);
  a.c[3] = seed;
  dispatch(l, Kernel::Fill, dst, 0, a, a.c[0]);
}

void ComputeKernels::verify(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS src,
                            D3D12_GPU_VIRTUAL_ADDRESS result, uint64_t nwords, uint64_t base_word,
                            uint32_t seed) const {
  KernelArgs a;
  a.c[0] = static_cast<uint32_t>(nwords / 4);
  a.c[1] = static_cast<uint32_t>(base_word);
  a.c[2] = static_cast<uint32_t>(base_word >> 32);
  a.c[3] = seed;
  dispatch(l, Kernel::Verify, src, result, a, a.c[0]);
}

void ComputeKernels::hash_work(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst,
                               D3D12_GPU_VIRTUAL_ADDRESS src, uint64_t n, uint64_t base_index,
                               uint32_t iters) const {
  KernelArgs a;
  a.c[0] = static_cast<uint32_t>(n);
  a.c[1] = static_cast<uint32_t>(base_index);
  a.c[2] = iters;
  a.c[3] = src ? 1u : 0u;
  dispatch(l, Kernel::HashWork, dst, src, a, a.c[0]);
}

void ComputeKernels::hash_pair(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst_inout,
                               D3D12_GPU_VIRTUAL_ADDRESS src, uint64_t n, uint32_t iters) const {
  KernelArgs a;
  a.c[0] = static_cast<uint32_t>(n);
  a.c[2] = iters;
  a.c[3] = 2;
  dispatch(l, Kernel::HashWork, dst_inout, src, a, a.c[0]);
}

void ComputeKernels::axpy(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS dst, D3D12_GPU_VIRTUAL_ADDRESS src,
                          uint64_t n) const {
  KernelArgs a;
  a.c[0] = static_cast<uint32_t>(n / 4);
  dispatch(l, Kernel::Axpy, dst, src, a, a.c[0]);
}

void ComputeKernels::reduce_sum(ID3D12GraphicsCommandList* l, D3D12_GPU_VIRTUAL_ADDRESS src,
                                D3D12_GPU_VIRTUAL_ADDRESS out, uint64_t n) const {
  KernelArgs a;
  a.c[0] = static_cast<uint32_t>(n / 4);
  dispatch(l, Kernel::ReduceSum, src, out, a, a.c[0]);
}

uint32_t hash_work_ref(uint32_t x, uint32_t iters) {
  for (uint32_t k = 0; k < iters; ++k) x = mix32(x + k);
  return x;
}

// ---------------------------------------------------------------------------
GpuTimer::GpuTimer(Gpu& gpu, Queue& queue, uint32_t max_queries) {
  if (!max_queries) fail("GpuTimer: zero query capacity");
  D3D12_QUERY_HEAP_DESC qd{};
  qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  qd.Count = max_queries;
  VYR_CHECK(gpu.device()->CreateQueryHeap(&qd, IID_PPV_ARGS(&heap_)));
  stamped_.resize(max_queries);
  readback_ = gpu.create_buffer(max_queries * 8ull, D3D12_HEAP_TYPE_READBACK);
  freq_ = static_cast<double>(queue.timestamp_frequency());
  if (!freq_) fail("GpuTimer: zero timestamp frequency");
}

void GpuTimer::stamp(ID3D12GraphicsCommandList* l, uint32_t idx) {
  if (idx >= stamped_.size()) fail("GpuTimer::stamp: query index out of bounds");
  l->EndQuery(heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, idx);
  stamped_[idx] = 1;
  resolved_ = 0;
}

void GpuTimer::resolve(ID3D12GraphicsCommandList* l, uint32_t count) {
  if (!count || count > stamped_.size()) fail("GpuTimer::resolve: invalid query count");
  if (std::find(stamped_.begin(), stamped_.begin() + count, 0) != stamped_.begin() + count)
    fail("GpuTimer::resolve: unstamped timestamp in range");
  l->ResolveQueryData(heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, count, readback_.Get(), 0);
  std::fill(stamped_.begin(), stamped_.end(), 0);
  resolved_ = count;
}

double GpuTimer::seconds(uint32_t a, uint32_t b) {
  if (a >= resolved_ || b >= resolved_) fail("GpuTimer::seconds: unresolved timestamp");
  uint64_t* p = nullptr;
  D3D12_RANGE r{0, (uint64_t(std::max(a, b)) + 1) * 8};
  VYR_CHECK(readback_->Map(0, &r, reinterpret_cast<void**>(&p)));
  const uint64_t start = p[a], end = p[b];
  D3D12_RANGE w{0, 0};
  readback_->Unmap(0, &w);
  if (end <= start) fail("GpuTimer::seconds: nonpositive timing interval");
  return double(end - start) / freq_;
}

}  // namespace vyr
