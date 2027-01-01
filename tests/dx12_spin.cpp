// dx12_spin - a plain, self-contained Direct3D 12 application used as a
// development conformance test for the VyrGPU layer. It knows nothing about
// VyrGPU: it uses only the public DXGI / D3D12 API in the style of the
// Microsoft DirectX samples (frame buffering, persistently mapped constant
// buffers, texture upload through an upload heap, root signature with a CBV
// and a descriptor table, static sampler).
//
// Animation depends on the frame index only, so a given frame renders the
// same image on any GPU: captures from different VyrGPU modes can be compared
// pixel by pixel.
//
// Usage: dx12_spin [--frames N] [--capture F] [--load ITER] [--instances N]
//                  [--latency L] [--out file.bmp] [--hidden] [--modern] [--queue-checks]
//
// --queue-checks verifies swap-chain resize, a batch larger than 64 command
// lists, multiple fence waits, an isolated copy and post-present queries.
//
// --modern uses the newer API surface instead of the D3D12 1.0 calls:
// ID3D12Device2::CreatePipelineState (pipeline state stream),
// ID3D12Device4::CreateCommandList1, ID3D12Device8::CreateCommittedResource2,
// ID3D12GraphicsCommandList4 render passes and, when the device reports
// support, ID3D12GraphicsCommandList7 enhanced barriers.
//
// --device-factory creates the device the way Agility SDK engines can:
// D3D12GetInterface(CLSID_D3D12DeviceFactory) -> ID3D12DeviceFactory::CreateDevice.
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

#define CHECK(x)                                                                            \
  do {                                                                                      \
    HRESULT hr__ = (x);                                                                     \
    if (FAILED(hr__)) {                                                                     \
      std::fprintf(stderr, "FAILED 0x%08lx: %s (line %d)\n", (unsigned long)hr__, #x, __LINE__); \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

static const char* kShader = R"(
cbuffer Frame : register(b0) { float4x4 mvp; float4 tint; uint load; uint3 pad; };
Texture2D tex : register(t0);
SamplerState smp : register(s0);
struct VSIn { float3 pos : POSITION; float2 uv : TEXCOORD; };
struct PSIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD; float inst : INST; };
PSIn VSMain(VSIn i, uint id : SV_InstanceID) {
  PSIn o;
  float s = 0.15 + 0.85 * frac(id * 0.6180339);
  float3 p = i.pos * s + float3(frac(id * 0.37) - 0.5, frac(id * 0.71) - 0.5, 0) * (id > 0 ? 1.6 : 0.0);
  o.pos = mul(float4(p, 1), mvp);
  o.uv = i.uv;
  o.inst = id;
  return o;
}
float4 PSMain(PSIn i) : SV_TARGET {
  float4 c = tex.Sample(smp, i.uv) * tint;
  float acc = 0;
  [loop] for (uint k = 0; k < load; ++k) acc += sin(i.uv.x * 13.0 + k * 0.01) * cos(i.uv.y * 7.0 + k * 0.013);
  return saturate(c + acc * 1e-4 + i.inst * 1e-6);
}
)";

struct Vertex { float x, y, z, u, v; };
struct FrameCB { float mvp[16]; float tint[4]; UINT load; UINT pad[3]; float padding[40]; };  // 256 bytes

static LRESULT CALLBACK WndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (m == WM_DESTROY) { PostQuitMessage(0); return 0; }
  return DefWindowProcW(h, m, w, l);
}

static void rotation(float a, float* m) {
  float c = std::cos(a), s = std::sin(a);
  float r[16] = {c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  for (int i = 0; i < 16; ++i) m[i] = r[i];
}

static void check_queue(ID3D12Device* device, ID3D12CommandQueue* queue, ID3D12Resource* src,
                        ID3D12Resource* dst, HANDLE event) {
  auto require = [](bool ok, const char* message) {
    if (!ok) {
      std::fprintf(stderr, "Queue check failed: %s\n", message);
      std::exit(1);
    }
  };
  constexpr UINT count = 65;
  ComPtr<ID3D12CommandAllocator> allocator;
  CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
  ComPtr<ID3D12GraphicsCommandList> recorded[count];
  ID3D12CommandList* batch[count];
  for (UINT i = 0; i < count; ++i) {
    CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                    IID_PPV_ARGS(&recorded[i])));
    recorded[i]->CopyBufferRegion(dst, i * sizeof(UINT), src, i * sizeof(UINT), sizeof(UINT));
    CHECK(recorded[i]->Close());
    batch[i] = recorded[i].Get();
  }
  ComPtr<ID3D12Device1> device1;
  CHECK(device->QueryInterface(IID_PPV_ARGS(&device1)));
  ComPtr<ID3D12Fence> a, b;
  CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&a)));
  CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&b)));
  ID3D12Fence* fences[] = {a.Get(), b.Get()};
  UINT64 values[] = {1, 2};
  CHECK(device1->SetEventOnMultipleFenceCompletion(fences, values, 2, D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY, event));
  require(WaitForSingleObject(event, 0) == WAIT_TIMEOUT, "neither fence was signaled");
  queue->ExecuteCommandLists(count, batch);
  CHECK(queue->Signal(b.Get(), values[1]));
  require(WaitForSingleObject(event, 10000) == WAIT_OBJECT_0, "wait-any on second fence");
  CHECK(device1->SetEventOnMultipleFenceCompletion(fences, values, 2, D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL, event));
  require(WaitForSingleObject(event, 0) == WAIT_TIMEOUT, "wait-all completed with a pending fence");
  CHECK(queue->Signal(a.Get(), values[0]));
  require(WaitForSingleObject(event, 10000) == WAIT_OBJECT_0, "wait-all");
  CHECK(device->GetDeviceRemovedReason());
  D3D12_RANGE read{0, sizeof(UINT) * count}, none{0, 0};
  void* mapped = nullptr;
  CHECK(dst->Map(0, &read, &mapped));
  const auto* data = static_cast<const UINT*>(mapped);
  // The first row of the staging texture is known, including the last copy.
  for (UINT i = 0; i < count; ++i)
    require(data[i] == ((i / 32) & 1 ? 0xFF20A0F0u : 0xFFF0F0F0u), "incomplete command list batch");
  dst->Unmap(0, &none);
  std::printf("Queue batch and fence checks passed\n");
}

int main(int argc, char** argv) {
  UINT frames = 600, capture = 300, load = 0, instances = 1, latency = 3, W = 1280, H = 720;
  bool hidden = false, modern = false, device_factory = false, queue_checks = false;
  std::string out = "dx12_spin_capture.bmp";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--frames") frames = std::stoul(next());
    else if (a == "--capture") capture = std::stoul(next());
    else if (a == "--load") load = std::stoul(next());
    else if (a == "--instances") instances = std::stoul(next());
    else if (a == "--latency") latency = std::stoul(next());
    else if (a == "--out") out = next();
    else if (a == "--hidden") hidden = true;
    else if (a == "--modern") modern = true;
    else if (a == "--device-factory") device_factory = true;
    else if (a == "--queue-checks") queue_checks = true;
  }
  const UINT kFrames = latency;  // frames in flight == back buffers

  // ---- window ----
  WNDCLASSW wc{};
  wc.lpfnWndProc = WndProc;
  wc.hInstance = GetModuleHandleW(nullptr);
  wc.lpszClassName = L"dx12_spin";
  wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
  RegisterClassW(&wc);
  RECT rc{0, 0, LONG(W), LONG(H)};
  AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
  HWND hwnd = CreateWindowW(L"dx12_spin", L"dx12_spin (plain D3D12 app)", WS_OVERLAPPEDWINDOW, 40, 40, rc.right - rc.left,
                            rc.bottom - rc.top, nullptr, nullptr, wc.hInstance, nullptr);
  ShowWindow(hwnd, hidden ? SW_SHOWMINNOACTIVE : SW_SHOWNOACTIVATE);

  // ---- adapter selection, exactly like the DirectX samples ----
  ComPtr<IDXGIFactory6> factory;
  CHECK(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0; SUCCEEDED(factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))); ++i) {
    DXGI_ADAPTER_DESC1 d;
    adapter->GetDesc1(&d);
    if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr))) break;
  }
  DXGI_ADAPTER_DESC1 ad;
  adapter->GetDesc1(&ad);
  std::printf("Adapter: %ls  (VendorId 0x%04x, %llu MiB dedicated)\n", ad.Description, ad.VendorId,
              (unsigned long long)(ad.DedicatedVideoMemory >> 20));
  {
    std::printf("All adapters seen by this application:\n");
    ComPtr<IDXGIAdapter1> a;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 d;
      a->GetDesc1(&d);
      std::printf("  [%u] %ls (%llu MiB)\n", i, d.Description, (unsigned long long)(d.DedicatedVideoMemory >> 20));
    }
  }
  ComPtr<ID3D12Device> device;
  if (device_factory) {
    // CLSID_D3D12DeviceFactory from d3d12.h (DEFINE_GUID, not exported by d3d12.lib).
    const GUID clsid = {0x114863bf, 0xc386, 0x4aee, {0xb3, 0x9d, 0x8f, 0x0b, 0xbb, 0x06, 0x29, 0x55}};
    ComPtr<ID3D12DeviceFactory> df;
    CHECK(D3D12GetInterface(clsid, IID_PPV_ARGS(&df)));
    CHECK(df->CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
    std::printf("Device created through ID3D12DeviceFactory\n");
  } else {
    CHECK(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  }

  D3D12_COMMAND_QUEUE_DESC qd{};
  ComPtr<ID3D12CommandQueue> queue;
  CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));

  DXGI_SWAP_CHAIN_DESC1 sd{};
  sd.BufferCount = kFrames;
  sd.Width = W;
  sd.Height = H;
  sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
  sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
  sd.SampleDesc.Count = 1;
  ComPtr<IDXGISwapChain1> sc1;
  CHECK(factory->CreateSwapChainForHwnd(queue.Get(), hwnd, &sd, nullptr, nullptr, &sc1));
  CHECK(factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
  ComPtr<IDXGISwapChain3> swap;
  CHECK(sc1.As(&swap));
  if (queue_checks) {
    ComPtr<ID3D12Device> parent;
    CHECK(swap->GetDevice(IID_PPV_ARGS(&parent)));
    auto same_object = [](IUnknown* a, IUnknown* b) {
      ComPtr<IUnknown> expected, actual;
      CHECK(a->QueryInterface(IID_PPV_ARGS(&expected)));
      CHECK(b->QueryInterface(IID_PPV_ARGS(&actual)));
      return expected.Get() == actual.Get();
    };
    if (!same_object(device.Get(), parent.Get())) {
      std::fprintf(stderr, "Swap chain returned a different device\n");
      return 1;
    }
    {
      ComPtr<ID3D12Resource> held, again;
      CHECK(swap->GetBuffer(0, IID_PPV_ARGS(&held)));
      // The failed resize must leave the existing back buffer usable.
      HRESULT hr = swap->ResizeBuffers(0, W + 16, H, DXGI_FORMAT_UNKNOWN, sd.Flags);
      if (hr != DXGI_ERROR_INVALID_CALL) {
        std::fprintf(stderr, "Unexpected resize result with a live back buffer: 0x%08lx\n", (unsigned long)hr);
        return 1;
      }
      CHECK(swap->GetBuffer(0, IID_PPV_ARGS(&again)));
      if (!same_object(held.Get(), again.Get())) {
        std::fprintf(stderr, "Back buffer changed after a failed resize\n");
        return 1;
      }
    }
    CHECK(swap->ResizeBuffers(0, W + 16, H, DXGI_FORMAT_UNKNOWN, sd.Flags));
    CHECK(swap->ResizeBuffers(0, W, H, DXGI_FORMAT_UNKNOWN, sd.Flags));
    std::printf("Swap chain resize checks passed\n");
  }

  // ---- descriptor heaps / render targets ----
  D3D12_DESCRIPTOR_HEAP_DESC rh{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kFrames, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  ComPtr<ID3D12DescriptorHeap> rtv_heap;
  CHECK(device->CreateDescriptorHeap(&rh, IID_PPV_ARGS(&rtv_heap)));
  UINT rtv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  D3D12_DESCRIPTOR_HEAP_DESC sh{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
  ComPtr<ID3D12DescriptorHeap> srv_heap;
  CHECK(device->CreateDescriptorHeap(&sh, IID_PPV_ARGS(&srv_heap)));
  std::vector<ComPtr<ID3D12Resource>> rts(kFrames);
  std::vector<ComPtr<ID3D12CommandAllocator>> allocs(kFrames);
  for (UINT i = 0; i < kFrames; ++i) {
    CHECK(swap->GetBuffer(i, IID_PPV_ARGS(&rts[i])));
    D3D12_CPU_DESCRIPTOR_HANDLE h = rtv_heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += SIZE_T(i) * rtv_inc;
    device->CreateRenderTargetView(rts[i].Get(), nullptr, h);
    CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocs[i])));
  }

  // ---- root signature: CBV(b0) + table(SRV t0) + static sampler ----
  D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
  D3D12_ROOT_PARAMETER params[2]{};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {1, &range};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  D3D12_STATIC_SAMPLER_DESC samp{};
  samp.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
  samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
  samp.MaxLOD = D3D12_FLOAT32_MAX;
  samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  D3D12_ROOT_SIGNATURE_DESC rsd{2, params, 1, &samp, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
  ComPtr<ID3DBlob> sig, err;
  CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err));
  ComPtr<ID3D12RootSignature> root;
  CHECK(device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&root)));

  // ---- pipeline ----
  ComPtr<ID3DBlob> vs, ps;
  CHECK(D3DCompile(kShader, strlen(kShader), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0, &vs, &err));
  CHECK(D3DCompile(kShader, strlen(kShader), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0, &ps, &err));
  D3D12_INPUT_ELEMENT_DESC il[] = {
      {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
      {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}};
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
  pd.InputLayout = {il, 2};
  pd.pRootSignature = root.Get();
  pd.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
  pd.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
  pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pd.RasterizerState.DepthClipEnable = TRUE;
  pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  pd.SampleMask = UINT_MAX;
  pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pd.NumRenderTargets = 1;
  pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  pd.SampleDesc.Count = 1;
  ComPtr<ID3D12PipelineState> pso;
  ComPtr<ID3D12GraphicsCommandList> list;
  ComPtr<ID3D12GraphicsCommandList4> list4;
  ComPtr<ID3D12GraphicsCommandList7> list7;
  bool enhanced_barriers = false;
  if (!modern) {
    CHECK(device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso)));
    CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocs[0].Get(), pso.Get(), IID_PPV_ARGS(&list)));
  } else {
    ComPtr<ID3D12Device2> device2;
    ComPtr<ID3D12Device4> device4;
    CHECK(device.As(&device2));
    CHECK(device.As(&device4));
    struct alignas(void*) SubRS { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE; ID3D12RootSignature* v; };
    struct alignas(void*) SubIL { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT; D3D12_INPUT_LAYOUT_DESC v; };
    struct alignas(void*) SubVS { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS; D3D12_SHADER_BYTECODE v; };
    struct alignas(void*) SubPS { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS; D3D12_SHADER_BYTECODE v; };
    struct alignas(void*) SubRast { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER; D3D12_RASTERIZER_DESC v; };
    struct alignas(void*) SubBlend { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND; D3D12_BLEND_DESC v; };
    struct alignas(void*) SubDS { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL; D3D12_DEPTH_STENCIL_DESC v; };
    struct alignas(void*) SubMask { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK; UINT v; };
    struct alignas(void*) SubTopo { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY; D3D12_PRIMITIVE_TOPOLOGY_TYPE v; };
    struct alignas(void*) SubRTF { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS; D3D12_RT_FORMAT_ARRAY v; };
    struct alignas(void*) SubDSF { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT; DXGI_FORMAT v; };
    struct alignas(void*) SubSD { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC; DXGI_SAMPLE_DESC v; };
    struct Stream { SubRS rs; SubIL il; SubVS vs; SubPS ps; SubRast rast; SubBlend blend; SubDS ds; SubMask mask; SubTopo topo; SubRTF rtf; SubDSF dsf; SubSD sd; } st;
    st.rs.v = root.Get();
    st.il.v = pd.InputLayout;
    st.vs.v = pd.VS;
    st.ps.v = pd.PS;
    st.rast.v = pd.RasterizerState;
    st.blend.v = pd.BlendState;
    st.ds.v = pd.DepthStencilState;
    st.mask.v = pd.SampleMask;
    st.topo.v = pd.PrimitiveTopologyType;
    st.rtf.v = {};
    st.rtf.v.NumRenderTargets = 1;
    st.rtf.v.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    st.dsf.v = DXGI_FORMAT_UNKNOWN;
    st.sd.v = pd.SampleDesc;
    D3D12_PIPELINE_STATE_STREAM_DESC sdsc{sizeof(st), &st};
    CHECK(device2->CreatePipelineState(&sdsc, IID_PPV_ARGS(&pso)));
    CHECK(device4->CreateCommandList1(0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_FLAG_NONE, IID_PPV_ARGS(&list)));
    CHECK(list->Reset(allocs[0].Get(), pso.Get()));
    CHECK(list.As(&list4));
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof(o12))) &&
        o12.EnhancedBarriersSupported && SUCCEEDED(list.As(&list7)))
      enhanced_barriers = true;
    std::printf("Modern API path: PSO stream, CreateCommandList1, CreateCommittedResource2, render passes, %s barriers\n",
                enhanced_barriers ? "enhanced" : "legacy");
  }
  // Back buffer transitions between the three states this app uses.
  auto transition = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (!enhanced_barriers) {
      D3D12_RESOURCE_BARRIER b{};
      b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      b.Transition = {r, 0, before, after};
      list->ResourceBarrier(1, &b);
      return;
    }
    auto conv = [](D3D12_RESOURCE_STATES s, D3D12_BARRIER_SYNC& sync, D3D12_BARRIER_ACCESS& acc, D3D12_BARRIER_LAYOUT& lay) {
      if (s == D3D12_RESOURCE_STATE_RENDER_TARGET) {
        sync = D3D12_BARRIER_SYNC_RENDER_TARGET; acc = D3D12_BARRIER_ACCESS_RENDER_TARGET; lay = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
      } else if (s == D3D12_RESOURCE_STATE_COPY_SOURCE) {
        sync = D3D12_BARRIER_SYNC_COPY; acc = D3D12_BARRIER_ACCESS_COPY_SOURCE; lay = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
      } else {
        sync = D3D12_BARRIER_SYNC_NONE; acc = D3D12_BARRIER_ACCESS_NO_ACCESS; lay = D3D12_BARRIER_LAYOUT_PRESENT;
      }
    };
    D3D12_TEXTURE_BARRIER tb{};
    conv(before, tb.SyncBefore, tb.AccessBefore, tb.LayoutBefore);
    conv(after, tb.SyncAfter, tb.AccessAfter, tb.LayoutAfter);
    tb.pResource = r;
    tb.Subresources.IndexOrFirstMipLevel = 0xffffffff;  // all subresources
    D3D12_BARRIER_GROUP g{D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &tb;
    list7->Barrier(1, &g);
  };

  auto heap = [](D3D12_HEAP_TYPE t) { D3D12_HEAP_PROPERTIES h{}; h.Type = t; return h; };
  auto bufdesc = [](UINT64 n) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = n;
    d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
  };

  // ---- vertex buffer (upload heap, like the samples) ----
  Vertex quad[] = {{-0.5f, -0.5f, 0, 0, 1}, {-0.5f, 0.5f, 0, 0, 0}, {0.5f, 0.5f, 0, 1, 0},
                   {-0.5f, -0.5f, 0, 0, 1}, {0.5f, 0.5f, 0, 1, 0},  {0.5f, -0.5f, 0, 1, 1}};
  auto up = heap(D3D12_HEAP_TYPE_UPLOAD);
  auto vbd = bufdesc(sizeof(quad));
  ComPtr<ID3D12Resource> vb;
  if (!modern) {
    CHECK(device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &vbd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                          IID_PPV_ARGS(&vb)));
  } else {
    ComPtr<ID3D12Device8> device8;
    CHECK(device.As(&device8));
    D3D12_RESOURCE_DESC1 d1{};
    d1.Dimension = vbd.Dimension;
    d1.Width = vbd.Width;
    d1.Height = vbd.Height;
    d1.DepthOrArraySize = vbd.DepthOrArraySize;
    d1.MipLevels = vbd.MipLevels;
    d1.SampleDesc = vbd.SampleDesc;
    d1.Layout = vbd.Layout;
    CHECK(device8->CreateCommittedResource2(&up, D3D12_HEAP_FLAG_NONE, &d1, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, nullptr,
                                            IID_PPV_ARGS(&vb)));
  }
  void* p = nullptr;
  D3D12_RANGE none{0, 0};
  CHECK(vb->Map(0, &none, &p));
  memcpy(p, quad, sizeof(quad));
  vb->Unmap(0, nullptr);
  D3D12_VERTEX_BUFFER_VIEW vbv{vb->GetGPUVirtualAddress(), sizeof(quad), sizeof(Vertex)};

  // ---- texture: 256x256 checkerboard uploaded with CopyTextureRegion ----
  const UINT TW = 256, TH = 256;
  D3D12_RESOURCE_DESC td{};
  td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  td.Width = TW;
  td.Height = TH;
  td.DepthOrArraySize = 1;
  td.MipLevels = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc.Count = 1;
  auto def = heap(D3D12_HEAP_TYPE_DEFAULT);
  ComPtr<ID3D12Resource> tex;
  CHECK(device->CreateCommittedResource(&def, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                        IID_PPV_ARGS(&tex)));
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
  UINT64 total = 0;
  device->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &total);
  auto tud = bufdesc(total);
  ComPtr<ID3D12Resource> tex_up;
  CHECK(device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &tud, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                        IID_PPV_ARGS(&tex_up)));
  CHECK(tex_up->Map(0, &none, &p));
  for (UINT y = 0; y < TH; ++y)
    for (UINT x = 0; x < TW; ++x) {
      UINT* px = reinterpret_cast<UINT*>(static_cast<BYTE*>(p) + y * fp.Footprint.RowPitch) + x;
      bool c = ((x / 32) + (y / 32)) & 1;
      *px = c ? 0xFF20A0F0u : 0xFFF0F0F0u;
    }
  tex_up->Unmap(0, nullptr);
  D3D12_TEXTURE_COPY_LOCATION dst{tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  dst.SubresourceIndex = 0;
  D3D12_TEXTURE_COPY_LOCATION src{tex_up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  src.PlacedFootprint = fp;
  list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  D3D12_RESOURCE_BARRIER tb{};
  tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  tb.Transition = {tex.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE};
  list->ResourceBarrier(1, &tb);
  D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
  srv.Format = td.Format;
  srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv.Texture2D.MipLevels = 1;
  device->CreateShaderResourceView(tex.Get(), &srv, srv_heap->GetCPUDescriptorHandleForHeapStart());

  // ---- persistently mapped per-frame constant buffers ----
  constexpr UINT64 page = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
  const UINT64 cb_offset = queue_checks ? 2 * page : 0;
  auto cbd = bufdesc(cb_offset + sizeof(FrameCB) * kFrames);
  ComPtr<ID3D12Heap> cb_heap;
  ComPtr<ID3D12Resource> cb, overlap;
  if (queue_checks) {
    // Drop a same-base alias, then leave a smaller overlapping buffer live.
    // The address used by the draw belongs only to the original buffer.
    D3D12_RESOURCE_DESC descs[] = {cbd, bufdesc(256)};
    auto info = device->GetResourceAllocationInfo(0, 2, descs);
    ComPtr<ID3D12Device4> d4;
    CHECK(device.As(&d4));
    D3D12_RESOURCE_ALLOCATION_INFO1 offsets[2]{};
    auto detail = d4->GetResourceAllocationInfo1(0, 2, descs, offsets);
    if (info.SizeInBytes == UINT64_MAX || info.SizeInBytes != detail.SizeInBytes ||
        info.Alignment != detail.Alignment || !offsets[1].Alignment || offsets[0].Offset ||
        offsets[0].SizeInBytes < cbd.Width || offsets[1].Offset < offsets[0].SizeInBytes ||
        offsets[1].Offset % offsets[1].Alignment || offsets[1].Offset > info.SizeInBytes ||
        offsets[1].SizeInBytes > info.SizeInBytes - offsets[1].Offset) CHECK(E_FAIL);
    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = info.SizeInBytes;
    hd.Properties = up;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    CHECK(device->CreateHeap(&hd, IID_PPV_ARGS(&cb_heap)));
    auto place = [&](UINT64 offset, const D3D12_RESOURCE_DESC& desc, ComPtr<ID3D12Resource>& out) {
      CHECK(device->CreatePlacedResource(cb_heap.Get(), offset, &desc, D3D12_RESOURCE_STATE_GENERIC_READ,
                                         nullptr, IID_PPV_ARGS(&out)));
    };
    place(0, cbd, cb);
    place(0, descs[1], overlap);
    overlap.Reset();
    place(page, descs[1], overlap);
    D3D12_RESOURCE_BARRIER activate{};
    activate.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    activate.Aliasing.pResourceAfter = cb.Get();
    list->ResourceBarrier(1, &activate);
  } else {
    CHECK(device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &cbd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                          IID_PPV_ARGS(&cb)));
  }
  void* cb_base = nullptr;
  CHECK(cb->Map(0, &none, &cb_base));
  auto* cbp = reinterpret_cast<FrameCB*>(static_cast<BYTE*>(cb_base) + cb_offset);

  // ---- readback for capture ----
  D3D12_RESOURCE_DESC bbd = rts[0]->GetDesc();
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT cfp;
  UINT64 ctotal = 0;
  device->GetCopyableFootprints(&bbd, 0, 1, 0, &cfp, nullptr, nullptr, &ctotal);
  auto rb = heap(D3D12_HEAP_TYPE_READBACK);
  auto rbd = bufdesc(ctotal);
  ComPtr<ID3D12Resource> readback;
  CHECK(device->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                        IID_PPV_ARGS(&readback)));
  ComPtr<ID3D12QueryHeap> queries;
  ComPtr<ID3D12Resource> query_result;
  using PipelineStats = D3D12_QUERY_DATA_PIPELINE_STATISTICS;
  constexpr SIZE_T stride = sizeof(PipelineStats);
  if (queue_checks) {
    D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 4, 0};
    CHECK(device->CreateQueryHeap(&desc, IID_PPV_ARGS(&queries)));
    auto query_desc = bufdesc(4 * stride);
    CHECK(device->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &query_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                          nullptr, IID_PPV_ARGS(&query_result)));
  }

  // ---- sync ----
  ComPtr<ID3D12Fence> fence;
  CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (!ev) CHECK(HRESULT_FROM_WIN32(GetLastError()));
  auto wait_frame = [&](UINT64 value) {
    UINT64 done = fence->GetCompletedValue();
    if (done == UINT64_MAX) CHECK(device->GetDeviceRemovedReason());
    if (done >= value) return;
    CHECK(fence->SetEventOnCompletion(value, ev));
    DWORD status = WaitForSingleObject(ev, queue_checks ? 30000 : INFINITE);
    if (status == WAIT_FAILED) CHECK(HRESULT_FROM_WIN32(GetLastError()));
    if (status != WAIT_OBJECT_0) CHECK(HRESULT_FROM_WIN32(ERROR_TIMEOUT));
    done = fence->GetCompletedValue();
    if (done == UINT64_MAX) CHECK(device->GetDeviceRemovedReason());
    if (done < value) CHECK(E_FAIL);
  };
  std::vector<UINT64> fv(kFrames, 0);
  UINT64 next = 1;
  CHECK(list->Close());
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  CHECK(queue->Signal(fence.Get(), next));
  wait_frame(next);
  ++next;
  if (queue_checks) check_queue(device.Get(), queue.Get(), tex_up.Get(), readback.Get(), ev);

  D3D12_VIEWPORT vp{0, 0, float(W), float(H), 0, 1};
  D3D12_RECT sr{0, 0, LONG(W), LONG(H)};
  auto t0 = std::chrono::steady_clock::now();
  auto tw = t0;
  bool captured = false;
  for (UINT f = 0; f < frames; ++f) {
    MSG msg;
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
      TranslateMessage(&msg);
      DispatchMessageW(&msg);
    }
    if (f == 30) tw = std::chrono::steady_clock::now();  // skip warm-up frames for timing
    UINT bi = swap->GetCurrentBackBufferIndex();
    wait_frame(fv[bi]);
    FrameCB& c = cbp[bi];
    rotation(float(f) * 0.02f, c.mvp);
    c.tint[0] = 0.6f + 0.4f * std::sin(f * 0.05f);
    c.tint[1] = 0.8f;
    c.tint[2] = 1.0f;
    c.tint[3] = 1.0f;
    c.load = load;
    CHECK(allocs[bi]->Reset());
    CHECK(list->Reset(allocs[bi].Get(), pso.Get()));
    const bool cap = f == capture;
    // Frame zero is mirrored during bootstrap. The next three frames can
    // have different producers for neighboring slots in one CPU mapping.
    const bool early = f >= 1 && f <= 3;
    const bool sample = queue_checks && (cap || early);
    const UINT slot = early ? f - 1 : 3;
    if (sample) list->BeginQuery(queries.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot);
    list->SetGraphicsRootSignature(root.Get());
    ID3D12DescriptorHeap* heaps[] = {srv_heap.Get()};
    list->SetDescriptorHeaps(1, heaps);
    list->SetGraphicsRootConstantBufferView(0, cb->GetGPUVirtualAddress() + cb_offset + bi * sizeof(FrameCB));
    list->SetGraphicsRootDescriptorTable(1, srv_heap->GetGPUDescriptorHandleForHeapStart());
    list->RSSetViewports(1, &vp);
    list->RSSetScissorRects(1, &sr);
    transition(rts[bi].Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap->GetCPUDescriptorHandleForHeapStart();
    rtv.ptr += SIZE_T(bi) * rtv_inc;
    const float clear[4] = {0.05f, 0.05f, 0.08f + 0.0005f * (f % 100), 1.0f};
    if (!modern) {
      list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
      list->ClearRenderTargetView(rtv, clear, 0, nullptr);
    } else {
      D3D12_RENDER_PASS_RENDER_TARGET_DESC rp{};
      rp.cpuDescriptor = rtv;
      rp.BeginningAccess.Type = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR;
      rp.BeginningAccess.Clear.ClearValue.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      memcpy(rp.BeginningAccess.Clear.ClearValue.Color, clear, sizeof(clear));
      rp.EndingAccess.Type = D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE;
      list4->BeginRenderPass(1, &rp, nullptr, D3D12_RENDER_PASS_FLAG_NONE);
    }
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->IASetVertexBuffers(0, 1, &vbv);
    list->DrawInstanced(6, instances, 0, 0);
    if (modern) list4->EndRenderPass();
    if (sample) list->EndQuery(queries.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot);
    if (cap) {
      if (queue_checks) {
        // A separate data-only submission has to read from the same GPU
        // as the draw. Leave all back buffers in PRESENT between batches.
        transition(rts[bi].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        CHECK(list->Close());
        queue->ExecuteCommandLists(1, lists);
        CHECK(list->Reset(allocs[bi].Get(), nullptr));
        transition(rts[bi].Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
      } else {
        transition(rts[bi].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
      }
      D3D12_TEXTURE_COPY_LOCATION cd{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
      cd.PlacedFootprint = cfp;
      D3D12_TEXTURE_COPY_LOCATION cs{rts[bi].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
      cs.SubresourceIndex = 0;
      list->CopyTextureRegion(&cd, 0, 0, 0, &cs, nullptr);
      transition(rts[bi].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
    } else {
      transition(rts[bi].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
    }
    CHECK(list->Close());
    queue->ExecuteCommandLists(1, lists);
    CHECK(swap->Present(0, 0));
    if (sample) {
      // With the 0,1 pattern the next frame is assigned to another GPU.
      // Only the GPU that executed the draw has a valid query in this slot.
      CHECK(list->Reset(allocs[bi].Get(), nullptr));
      list->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot, 1,
                             query_result.Get(), slot * stride);
      CHECK(list->Close());
      queue->ExecuteCommandLists(1, lists);
    }
    fv[bi] = next;
    CHECK(queue->Signal(fence.Get(), next++));
    if (cap || (queue_checks && f == 3)) wait_frame(fv[bi]);
    if (queue_checks && f == 3) {
      // Map returns the buffer base even when the requested range begins
      // inside a record. Read only fields fully inside the specified range.
      for (SIZE_T skip : {sizeof(UINT64), SIZE_T(0)}) {
        D3D12_RANGE qr{skip, skip ? 2 * stride + sizeof(UINT64) : 3 * stride};
        void* mapped = nullptr;
        CHECK(query_result->Map(0, &qr, &mapped));
        auto* stats = static_cast<const PipelineStats*>(mapped);
        bool ok = true;
        for (UINT i = 0; i < 3; ++i) {
          if (!skip || i > 0) ok &= stats[i].IAVertices == UINT64(instances) * 6;
          if (!skip || i < 2) ok &= stats[i].IAPrimitives == UINT64(instances) * 2;
        }
        query_result->Unmap(0, &none);
        if (!ok) {
          std::fprintf(stderr, "Invalid statistics across adjacent readback ranges\n");
          return 1;
        }
      }
      std::printf("Split readback ranges passed\n");
    }
    if (cap) {
      if (queue_checks) {
        D3D12_RANGE qr{slot * stride, (slot + 1) * stride};
        void* mapped = nullptr;
        CHECK(query_result->Map(0, &qr, &mapped));
        auto stats = static_cast<const PipelineStats*>(mapped)[slot];
        query_result->Unmap(0, &none);
        if (stats.IAVertices != UINT64(instances) * 6 || stats.IAPrimitives != UINT64(instances) * 2) {
          std::fprintf(stderr, "Unexpected input assembly statistics after Present\n");
          return 1;
        }
        std::printf("Post-present query readback passed\n");
      }
      BYTE* m = nullptr;
      D3D12_RANGE r{0, SIZE_T(ctotal)};
      CHECK(readback->Map(0, &r, reinterpret_cast<void**>(&m)));
      unsigned long long sum = 0;
      std::vector<BYTE> img(size_t(W) * H * 4);
      for (UINT y = 0; y < H; ++y)
        for (UINT x = 0; x < W; ++x) {
          const BYTE* s = m + y * cfp.Footprint.RowPitch + x * 4;
          BYTE* d = &img[(size_t(H - 1 - y) * W + x) * 4];
          d[0] = s[2]; d[1] = s[1]; d[2] = s[0]; d[3] = 255;
          sum = sum * 1099511628211ull ^ (s[0] | (s[1] << 8) | (s[2] << 16));
        }
      D3D12_RANGE wr{0, 0};
      readback->Unmap(0, &wr);
      FILE* fo = fopen(out.c_str(), "wb");
      BITMAPFILEHEADER bh{0x4D42, DWORD(54 + img.size()), 0, 0, 54};
      BITMAPINFOHEADER bi2{40, LONG(W), LONG(H), 1, 32, BI_RGB, DWORD(img.size()), 0, 0, 0, 0};
      bool written = fo && fwrite(&bh, sizeof(bh), 1, fo) == 1 && fwrite(&bi2, sizeof(bi2), 1, fo) == 1 &&
                     fwrite(img.data(), 1, img.size(), fo) == img.size();
      if (fo && fclose(fo) != 0) written = false;
      if (!written) {
        std::fprintf(stderr, "Could not save capture to %s\n", out.c_str());
        std::exit(1);
      }
      std::printf("Captured frame %u -> %s  (image hash %016llx)\n", f, out.c_str(), sum);
      captured = true;
    }
  }
  CHECK(queue->Signal(fence.Get(), next));
  wait_frame(next);
  auto t1 = std::chrono::steady_clock::now();
  double secs = std::chrono::duration<double>(t1 - tw).count();
  UINT timed = frames > 30 ? frames - 30 : frames;
  std::printf("Rendered %u frames, %.1f fps (%.3f ms/frame) excluding 30 warm-up frames%s\n", frames, timed / secs,
              1e3 * secs / timed, captured ? "" : " [no capture]");
  CloseHandle(ev);
  DestroyWindow(hwnd);
  return 0;
}
