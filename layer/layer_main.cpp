// VyrGPU layer - process entry, configuration, logging, real DLL loading and
// exported entry points (reached through the app-local dxgi.dll / d3d12.dll
// forwarders).
#include "vdevice.h"

#include <d3d11.h>

#include <intrin.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <sstream>

extern "C" void* vyr_tramp_table[];  // filled here, used by trampolines.asm

namespace vyrl {

HRESULT wrap_factory(IUnknown* real, REFIID riid, void** pp);

static std::wstring g_exe_dir;
static std::wstring g_sys_dir;
static HMODULE g_self = nullptr;

// ---------------------------------------------------------------------------
// A setting comes from the environment first, then from vyrgpu.ini next to
// the executable ([vyrgpu] section, same key names). Games started by a store
// launcher do not inherit a shell's environment, so vyr_manager writes the
// per-application settings into that file.
std::string env(const char* name) {
  char buf[256];
  DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
  if (n && n < sizeof(buf)) return std::string(buf, n);
  if (g_exe_dir.empty()) return {};
  std::wstring wini = g_exe_dir + L"vyrgpu.ini";
  wchar_t wname[64], wbuf[256];
  MultiByteToWideChar(CP_ACP, 0, name, -1, wname, 64);
  n = GetPrivateProfileStringW(L"vyrgpu", wname, L"", wbuf, 256, wini.c_str());
  std::string out;
  for (DWORD i = 0; i < n; ++i) out.push_back(char(wbuf[i]));
  return out;
}

const Config& config() {
  static Config c = [] {
    Config k;
    std::string m = env("VYR_MODE");
    if (m == "broadcast") k.mode = Mode::Broadcast;
    else if (m == "primary") k.mode = Mode::Primary;
    else if (m == "native") k.mode = Mode::Native;
    std::string p = env("VYR_AFR");
    if (p == "auto") {
      k.afr_auto = true;
    } else if (!p.empty()) {
      k.afr_auto = false;
      k.afr_pattern.clear();
      std::stringstream ss(p);
      std::string t;
      while (std::getline(ss, t, ',')) k.afr_pattern.push_back(std::atoi(t.c_str()));
    }
    k.hide_physical = env("VYR_HIDE") == "1";
    std::string d = env("VYR_DEFAULT");
    if (!d.empty()) k.default_virtual = d != "0";
    std::string cf = env("VYR_CAPTURE");
    if (!cf.empty()) k.capture_frame = std::atoll(cf.c_str());
    k.tearing = env("VYR_TEARING") == "1";
    std::string l = env("VYR_LOG");
    if (!l.empty()) k.log_level = std::atoi(l.c_str());
    return k;
  }();
  return c;
}

void log(int level, const char* fmt, ...) {
  if (level > config().log_level) return;
  static std::mutex mu;
  char msg[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof(msg), fmt, ap);
  va_end(ap);
  SYSTEMTIME st;
  GetLocalTime(&st);
  char line[1200];
  snprintf(line, sizeof(line), "[%02d:%02d:%02d.%03d] [VyrGPU] %s\n", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
           msg);
  OutputDebugStringA(line);
  std::lock_guard<std::mutex> lk(mu);
  FILE* f = _wfopen((g_exe_dir + L"vyrgpu.log").c_str(), L"a");
  if (f) {
    fputs(line, f);
    fclose(f);
  }
}

Backend& backend() {
  static Backend b;
  return b;
}

FARPROC real_proc(HMODULE m, const char* name) { return m ? GetProcAddress(m, name) : nullptr; }

std::string guid_str(REFGUID g) {
  char b[64];
  snprintf(b, sizeof(b), "{%08lX-%04X-%04X-%02X%02X-%02X%02X%02X%02X%02X%02X}", g.Data1, g.Data2, g.Data3, g.Data4[0],
           g.Data4[1], g.Data4[2], g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7]);
  return b;
}

HRESULT PrivateData::get(REFGUID g, UINT* size, void* data) {
  if (!size) return E_INVALIDARG;
  std::lock_guard lk(mu_);
  auto k = guid_str(g);
  auto it = data_.find(k);
  if (it != data_.end()) {
    if (data) {
      if (*size < it->second.size()) { *size = UINT(it->second.size()); return DXGI_ERROR_MORE_DATA; }
      memcpy(data, it->second.data(), it->second.size());
    }
    *size = UINT(it->second.size());
    return S_OK;
  }
  auto jt = ifaces_.find(k);
  if (jt != ifaces_.end()) {
    if (data) {
      if (*size < sizeof(IUnknown*)) return DXGI_ERROR_MORE_DATA;
      *static_cast<IUnknown**>(data) = jt->second.Get();
      jt->second->AddRef();
    }
    *size = sizeof(IUnknown*);
    return S_OK;
  }
  *size = 0;
  return DXGI_ERROR_NOT_FOUND;
}
HRESULT PrivateData::set(REFGUID g, UINT size, const void* data) {
  std::lock_guard lk(mu_);
  auto k = guid_str(g);
  if (!data) { data_.erase(k); return S_OK; }
  data_[k].assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
  return S_OK;
}
HRESULT PrivateData::set_interface(REFGUID g, const IUnknown* p) {
  std::lock_guard lk(mu_);
  ifaces_[guid_str(g)] = const_cast<IUnknown*>(p);
  return S_OK;
}

void note_present() {
  static std::mutex mu;
  static double t_start = 0, t_win = 0;
  static uint64_t win_frames = 0;
  static FILE* csv = nullptr;
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  double now = double(c.QuadPart) / double(f.QuadPart);
  std::lock_guard<std::mutex> lk(mu);
  if (t_start == 0) {
    t_start = t_win = now;
    csv = _wfopen((g_exe_dir + L"vyrgpu_fps.csv").c_str(), L"w");
    if (csv) fprintf(csv, "time_s,fps\n");
  }
  ++win_frames;
  if (now - t_win >= 1.0) {
    double fps = double(win_frames) / (now - t_win);
    if (csv) {
      fprintf(csv, "%.2f,%.2f\n", now - t_start, fps);
      fflush(csv);
    }
    VLOGV("fps %.1f", fps);
    win_frames = 0;
    t_win = now;
  }
}

Stats& stats() {
  static Stats s;
  return s;
}

void write_stats_file() {
  auto& s = stats();
  uint64_t any = s.frames.load();
  for (auto& l : s.lists_on) any += l.load();
  if (!any) return;  // never used: do not touch physical() (may run at process exit)
  auto& ps = physical();
  FILE* f = _wfopen((g_exe_dir + L"vyrgpu_stats.json").c_str(), L"w");
  if (!f) return;
  fprintf(f, "{\n  \"mode\": \"%s\",\n  \"afr_auto\": %s,\n  \"afr_pattern\": [",
          config().mode == Mode::AFR ? "afr" : config().mode == Mode::Broadcast ? "broadcast" : "primary",
          config().afr_auto ? "true" : "false");
  for (size_t i = 0; i < config().afr_pattern.size(); ++i) fprintf(f, "%s%d", i ? ", " : "", config().afr_pattern[i]);
  fprintf(f, "],\n  \"frames\": %llu,\n  \"gpus\": [\n", (unsigned long long)s.frames.load());
  for (size_t g = 0; g < ps.descs.size(); ++g) {
    char name[256];
    WideCharToMultiByte(CP_UTF8, 0, ps.descs[g].Description, -1, name, sizeof(name), nullptr, nullptr);
    fprintf(f, "    {\"index\": %zu, \"name\": \"%s\", \"frames_rendered\": %llu, \"command_lists_executed\": %llu}%s\n", g,
            name, (unsigned long long)s.frames_on[g].load(), (unsigned long long)s.lists_on[g].load(),
            g + 1 < ps.descs.size() ? "," : "");
  }
  fprintf(f, "  ],\n  \"cross_adapter_composites\": %llu,\n  \"upload_sync_bytes\": %llu,\n",
          (unsigned long long)s.composite_copies.load(), (unsigned long long)s.upload_sync_bytes.load());
  fprintf(f, "  \"broadcast_data_lists\": %llu,\n  \"replay_lists\": %llu,\n  \"replay_ops\": %llu,\n",
          (unsigned long long)s.broadcast_data_lists.load(), (unsigned long long)s.replay_lists.load(),
          (unsigned long long)s.replay_ops.load());
  fprintf(f, "  \"capture\": {\"frame\": %lld, \"rendered_by_gpu\": %d, \"image_hash\": \"%016llx\"}\n}\n",
          s.capture_frame.load(), s.capture_gpu.load(), (unsigned long long)s.capture_hash.load());
  fclose(f);
}

// ---------------------------------------------------------------------------
PhysicalSet& physical() {
  static PhysicalSet ps = [] {
    PhysicalSet p;
    ComPtr<IDXGIFactory6> f;
    if (FAILED(backend().CreateDXGIFactory2(0, IID_PPV_ARGS(&f)))) return p;
    struct Cand { ComPtr<IDXGIAdapter4> a; DXGI_ADAPTER_DESC3 d; bool outputs; };
    std::vector<Cand> c;
    for (UINT i = 0;; ++i) {
      ComPtr<IDXGIAdapter4> a;
      if (f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == DXGI_ERROR_NOT_FOUND) break;
      DXGI_ADAPTER_DESC3 d{};
      a->GetDesc3(&d);
      if (d.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE) continue;
      ComPtr<ID3D12Device> dev;
      if (FAILED(backend().D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) continue;
      D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
      dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch));
      if (arch.UMA) continue;  // integrated GPUs add no dedicated VRAM
      ComPtr<IDXGIOutput> o;
      c.push_back({a, d, SUCCEEDED(a->EnumOutputs(0, &o))});
    }
    // Primary = GPU driving a display (it owns the swap chain), then by VRAM.
    std::stable_sort(c.begin(), c.end(), [](const Cand& x, const Cand& y) {
      if (x.outputs != y.outputs) return x.outputs;
      return x.d.DedicatedVideoMemory > y.d.DedicatedVideoMemory;
    });
    for (auto& x : c) {
      if (p.adapters.size() >= kMaxGpus) break;
      p.adapters.push_back(x.a);
      p.descs.push_back(x.d);
    }
    AllocateLocallyUniqueId(&p.virtual_luid);
    for (size_t i = 0; i < p.descs.size(); ++i)
      VLOG("physical GPU %zu: %ls (%llu MiB)%s", i, p.descs[i].Description,
           (unsigned long long)(p.descs[i].DedicatedVideoMemory >> 20), i == 0 ? " [primary/display]" : "");
    return p;
  }();
  return ps;
}

// ---------------------------------------------------------------------------
static const char* kDxgiTramp[] = {"ApplyCompatResolutionQuirking", "CompatString", "CompatValue", "DXGIDumpJournal",
                                   "PIXBeginCapture", "PIXEndCapture", "PIXGetCaptureState", "SetAppCompatStringPointer",
                                   "UpdateHMDEmulationStatus", "DXGID3D10CreateDevice", "DXGID3D10CreateLayeredDevice",
                                   "DXGID3D10GetLayeredDeviceSize", "DXGID3D10RegisterLayers",
                                   "DXGIDeclareAdapterRemovalSupport", "DXGIDisableVBlankVirtualization",
                                   "DXGIGetDebugInterface1", "DXGIReportAdapterConfiguration"};
static const char* kD3d12Tramp[] = {"D3D12CoreCreateLayeredDevice", "D3D12CoreGetLayeredDeviceSize", "D3D12CoreRegisterLayers",
                                    "D3D12CreateRootSignatureDeserializer", "D3D12CreateVersionedRootSignatureDeserializer",
                                    "D3D12EnableExperimentalFeatures", "D3D12GetDebugInterface",
                                    "D3D12PIXEventsReplaceBlock", "D3D12PIXGetThreadInfo", "D3D12PIXNotifyWakeFromFenceSignal",
                                    "D3D12PIXReportCounter", "D3D12SerializeRootSignature",
                                    "D3D12SerializeVersionedRootSignature", "GetBehaviorValue", "SetAppCompatStringPointer"};

static const char* kD3d11Tramp[] = {"CreateDirect3D11DeviceFromDXGIDevice", "CreateDirect3D11SurfaceFromDXGISurface", "D3D11CoreCreateDevice", "D3D11CoreCreateLayeredDevice", "D3D11CoreGetLayeredDeviceSize", "D3D11CoreRegisterLayers", "D3D11CreateDevice", "D3D11CreateDeviceAndSwapChain", "D3D11CreateDeviceForD3D12", "D3DKMTCloseAdapter", "D3DKMTCreateAllocation", "D3DKMTCreateContext", "D3DKMTCreateDevice", "D3DKMTCreateSynchronizationObject", "D3DKMTDestroyAllocation", "D3DKMTDestroyContext", "D3DKMTDestroyDevice", "D3DKMTDestroySynchronizationObject", "D3DKMTEscape", "D3DKMTGetContextSchedulingPriority", "D3DKMTGetDeviceState", "D3DKMTGetDisplayModeList", "D3DKMTGetMultisampleMethodList", "D3DKMTGetRuntimeData", "D3DKMTGetSharedPrimaryHandle", "D3DKMTLock", "D3DKMTOpenAdapterFromHdc", "D3DKMTOpenResource", "D3DKMTPresent", "D3DKMTQueryAdapterInfo", "D3DKMTQueryAllocationResidency", "D3DKMTQueryResourceInfo", "D3DKMTRender", "D3DKMTSetAllocationPriority", "D3DKMTSetContextSchedulingPriority", "D3DKMTSetDisplayMode", "D3DKMTSetDisplayPrivateDriverFormat", "D3DKMTSetGammaRamp", "D3DKMTSetVidPnSourceOwner", "D3DKMTSignalSynchronizationObject", "D3DKMTUnlock", "D3DKMTWaitForSynchronizationObject", "D3DKMTWaitForVerticalBlankEvent", "D3DPerformance_BeginEvent", "D3DPerformance_EndEvent", "D3DPerformance_GetStatus", "D3DPerformance_SetMarker", "EnableFeatureLevelUpgrade", "OpenAdapter10", "OpenAdapter10_2"};
static HMODULE g_d3d11 = nullptr;
using PFN_On12 = HRESULT(WINAPI*)(IUnknown*, UINT, const D3D_FEATURE_LEVEL*, UINT, IUnknown* const*, UINT, UINT,
                                  ID3D11Device**, ID3D11DeviceContext**, D3D_FEATURE_LEVEL*);
static PFN_On12 g_real_on12 = nullptr;

static void init_backend() {
  wchar_t sys[MAX_PATH];
  GetSystemDirectoryW(sys, MAX_PATH);
  g_sys_dir = sys;
  auto& b = backend();
  // Applications may delay-load d3d12.dll / dxgi.dll. The loader resolves a
  // delay-load by module name and reuses an already loaded module with that
  // name, so the app-local forwarders must be loaded before the real system
  // DLLs, or later by-name lookups would bind straight to System32.
  for (const wchar_t* fwd : {L"d3d12.dll", L"dxgi.dll", L"d3d11.dll"}) {
    std::wstring p = g_exe_dir + fwd;
    if (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) LoadLibraryExW(p.c_str(), nullptr, 0);
  }
  b.dxgi = LoadLibraryExW((g_sys_dir + L"\\dxgi.dll").c_str(), nullptr, 0);
  b.d3d12 = LoadLibraryExW((g_sys_dir + L"\\d3d12.dll").c_str(), nullptr, 0);
  b.CreateDXGIFactory2 = reinterpret_cast<decltype(b.CreateDXGIFactory2)>(real_proc(b.dxgi, "CreateDXGIFactory2"));
  b.CreateDXGIFactory1 = reinterpret_cast<decltype(b.CreateDXGIFactory1)>(real_proc(b.dxgi, "CreateDXGIFactory1"));
  b.CreateDXGIFactory = reinterpret_cast<decltype(b.CreateDXGIFactory)>(real_proc(b.dxgi, "CreateDXGIFactory"));
  b.D3D12CreateDevice = reinterpret_cast<decltype(b.D3D12CreateDevice)>(real_proc(b.d3d12, "D3D12CreateDevice"));
  b.D3D12GetInterface = reinterpret_cast<decltype(b.D3D12GetInterface)>(real_proc(b.d3d12, "D3D12GetInterface"));
  size_t k = 0;
  for (auto* n : kDxgiTramp) vyr_tramp_table[k++] = reinterpret_cast<void*>(real_proc(b.dxgi, n));
  for (auto* n : kD3d12Tramp) vyr_tramp_table[k++] = reinterpret_cast<void*>(real_proc(b.d3d12, n));
  g_d3d11 = LoadLibraryExW((g_sys_dir + L"\\d3d11.dll").c_str(), nullptr, 0);
  for (auto* n : kD3d11Tramp) vyr_tramp_table[k++] = reinterpret_cast<void*>(real_proc(g_d3d11, n));
  g_real_on12 = reinterpret_cast<PFN_On12>(real_proc(g_d3d11, "D3D11On12CreateDevice"));
}

// Calls coming from the OS graphics runtime itself (e.g. D3D12Core.dll asks
// dxgi.dll for a factory) must reach the real implementation untouched.
static bool caller_is_system(void* ret) {
  HMODULE m = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          static_cast<LPCWSTR>(ret), &m))
    return false;
  if (m == g_self) return true;
  wchar_t path[MAX_PATH];
  DWORD n = GetModuleFileNameW(m, path, MAX_PATH);
  if (!n) return false;
  if (_wcsnicmp(path, g_sys_dir.c_str(), g_sys_dir.size()) == 0) return true;
  // D3D12 Agility SDK: the application ships its own D3D12Core.dll (and
  // optionally D3D12SDKLayers.dll) in a subfolder; they are runtime modules.
  const wchar_t* base = wcsrchr(path, L'\\');
  base = base ? base + 1 : path;
  return _wcsicmp(base, L"D3D12Core.dll") == 0 || _wcsicmp(base, L"D3D12SDKLayers.dll") == 0 ||
         _wcsicmp(base, L"d3d12.dll") == 0 || _wcsicmp(base, L"dxgi.dll") == 0;
}

bool is_runtime_caller(void* ret) {
  HMODULE m = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          static_cast<LPCWSTR>(ret), &m))
    return false;
  if (m == g_self) return false;  // VyrGPU's own queries must never be redirected
  return caller_is_system(ret);
}

void log_runtime_delegation(const char* cls, REFIID riid) {
  static std::mutex mu;
  static std::vector<std::string> seen;
  std::string k = std::string(cls) + guid_str(riid);
  std::lock_guard<std::mutex> lk(mu);
  for (auto& s : seen)
    if (s == k) return;
  seen.push_back(k);
  VLOG("runtime-internal interface %s requested on %s: answered by the GPU0 physical object", guid_str(riid).c_str(), cls);
}

static void log_caller(const char* fn, void* ret) {
  HMODULE m = nullptr;
  wchar_t path[MAX_PATH] = L"?";
  if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         static_cast<LPCWSTR>(ret), &m))
    GetModuleFileNameW(m, path, MAX_PATH);
  VLOGV("%s called from %ls", fn, path);
}

}  // namespace vyrl

using namespace vyrl;

extern "C" {

HRESULT WINAPI VyrCreateDXGIFactory2(UINT flags, REFIID riid, void** pp) {
  void* ret = _ReturnAddress();
  log_caller("CreateDXGIFactory2", ret);
  if (caller_is_system(ret)) return backend().CreateDXGIFactory2(flags, riid, pp);
  ComPtr<IUnknown> real;
  HRESULT hr = backend().CreateDXGIFactory2(flags, IID_PPV_ARGS(&real));
  if (FAILED(hr)) return hr;
  return wrap_factory(real.Get(), riid, pp);
}

HRESULT WINAPI VyrCreateDXGIFactory1(REFIID riid, void** pp) {
  void* ret = _ReturnAddress();
  log_caller("CreateDXGIFactory1", ret);
  if (caller_is_system(ret)) return backend().CreateDXGIFactory1(riid, pp);
  ComPtr<IUnknown> real;
  HRESULT hr = backend().CreateDXGIFactory1(IID_PPV_ARGS(&real));
  if (FAILED(hr)) return hr;
  return wrap_factory(real.Get(), riid, pp);
}

HRESULT WINAPI VyrCreateDXGIFactory(REFIID riid, void** pp) {
  void* ret = _ReturnAddress();
  log_caller("CreateDXGIFactory", ret);
  if (caller_is_system(ret)) return backend().CreateDXGIFactory(riid, pp);
  ComPtr<IUnknown> real;
  HRESULT hr = backend().CreateDXGIFactory1(IID_PPV_ARGS(&real));
  if (FAILED(hr)) return hr;
  return wrap_factory(real.Get(), riid, pp);
}

HRESULT WINAPI VyrD3D12CreateDevice(IUnknown* adapter, D3D_FEATURE_LEVEL fl, REFIID riid, void** pp) {
  void* ret = _ReturnAddress();
  log_caller("D3D12CreateDevice", ret);
  bool system = caller_is_system(ret);
  if (!system && config().mode != Mode::Native &&
      ((adapter && is_vyr(adapter)) || (!adapter && config().default_virtual))) {
    VLOG("D3D12CreateDevice on VyrGPU Virtual Graphics Adapter (%s)", pp ? "create" : "probe");
    return create_vdevice(adapter, fl, riid, pp);
  }
  return backend().D3D12CreateDevice(native_adapter_of(adapter), fl, riid, pp);
}

HRESULT WINAPI VyrD3D12GetInterface(REFCLSID clsid, REFIID riid, void** pp) {
  if (!backend().D3D12GetInterface) return E_NOINTERFACE;
  void* ret = _ReturnAddress();
  log_caller(("D3D12GetInterface " + guid_str(clsid)).c_str(), ret);
  HRESULT hr = backend().D3D12GetInterface(clsid, riid, pp);
  if (FAILED(hr) || caller_is_system(ret)) return hr;
  return wrap_d3d12_interface(clsid, riid, pp);
}

// D3D11On12 builds a D3D11 device on top of a D3D12 device using runtime
// internals, so it needs a physical device: the virtual device's GPU0 device
// and GPU0 queues are passed. D3D11 work through it executes on GPU0 only.
HRESULT WINAPI VyrD3D11On12CreateDevice(IUnknown* dev, UINT flags, const D3D_FEATURE_LEVEL* fl, UINT nfl,
                                        IUnknown* const* queues, UINT nq, UINT mask, ID3D11Device** pd,
                                        ID3D11DeviceContext** pc, D3D_FEATURE_LEVEL* chosen) {
  if (!g_real_on12) return E_NOTIMPL;
  void* ret = _ReturnAddress();
  if (caller_is_system(ret) || !is_vyr(dev)) return g_real_on12(dev, flags, fl, nfl, queues, nq, mask, pd, pc, chosen);
  ComPtr<ID3D12Device> d;
  if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&d)))) return E_INVALIDARG;
  VDevice* vd = static_cast<VDevice*>(static_cast<ID3D12Device14*>(static_cast<ID3D12Device*>(d.Get())));
  std::vector<IUnknown*> pq;
  for (UINT i = 0; i < nq; ++i) {
    ComPtr<ID3D12CommandQueue> q;
    if (!queues[i] || FAILED(queues[i]->QueryInterface(IID_PPV_ARGS(&q))) || !is_vyr(q.Get())) return E_INVALIDARG;
    pq.push_back(static_cast<VQueue*>(q.Get())->q[0].Get());
  }
  HRESULT hr = g_real_on12(vd->d(0), flags, fl, nfl, pq.data(), nq, mask, pd, pc, chosen);
  VLOG("D3D11On12CreateDevice on the virtual device: created on GPU0 (hr 0x%08lx); its D3D11 work runs on GPU0 only",
       (unsigned long)hr);
  return hr;
}

}  // extern "C"

// Diagnostics (VYR_CRASHLOG=1): logs the faulting address and the return
// addresses found on the stack as module+RVA (resolve with the .map files).
static LONG CALLBACK crash_logger(EXCEPTION_POINTERS* e) {
  DWORD code = e->ExceptionRecord->ExceptionCode;
  if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION && code != EXCEPTION_STACK_OVERFLOW)
    return EXCEPTION_CONTINUE_SEARCH;
  auto where = [](ULONG_PTR a, char* out, size_t n) {
    HMODULE m = nullptr;
    char path[MAX_PATH] = "?";
    if (a && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCSTR>(a), &m)) {
      GetModuleFileNameA(m, path, MAX_PATH);
      const char* b = strrchr(path, '\\');
      snprintf(out, n, "%s+0x%llx", b ? b + 1 : path, (unsigned long long)(a - reinterpret_cast<ULONG_PTR>(m)));
      return true;
    }
    snprintf(out, n, "0x%llx", (unsigned long long)a);
    return false;
  };
  char buf[512];
  where(ULONG_PTR(e->ContextRecord->Rip), buf, sizeof(buf));
  VLOG("CRASH code 0x%08lx at %s", code, buf);
  auto* sp = reinterpret_cast<ULONG_PTR*>(e->ContextRecord->Rsp);
  int found = 0;
  for (int i = 0; i < 256 && found < 12; ++i) {
    ULONG_PTR v = 0;
    if (!ReadProcessMemory(GetCurrentProcess(), sp + i, &v, sizeof(v), nullptr)) break;
    if (where(v, buf, sizeof(buf))) {
      VLOG("  stack[%d] %s", i, buf);
      ++found;
    }
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID reserved) {
  if (reason == DLL_PROCESS_ATTACH) {
    g_self = h;
    DisableThreadLibraryCalls(h);
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    g_exe_dir = exe;
    g_exe_dir = g_exe_dir.substr(0, g_exe_dir.find_last_of(L"\\/") + 1);
    init_backend();
    if (env("VYR_CRASHLOG") == "1") AddVectoredExceptionHandler(1, crash_logger);
    VLOG("layer loaded into %ls (pid %lu)", exe, GetCurrentProcessId());
  } else if (reason == DLL_PROCESS_DETACH) {
    if (!reserved) write_stats_file();
  }
  return TRUE;
}
