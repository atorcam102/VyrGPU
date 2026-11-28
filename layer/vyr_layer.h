// VyrGPU transparent virtual adapter layer (user mode prototype).
//
// The layer is loaded by an unmodified D3D12 application through app-local
// dxgi.dll / d3d12.dll forwarders (normal DLL search order; nothing in the
// system is modified). It exposes one extra DXGI adapter,
// "VyrGPU Virtual Graphics Adapter". A D3D12 device created on it is a
// VDevice: every API object is mirrored on each physical GPU through the
// vendors' own unmodified D3D12 drivers, command lists are recorded on all
// physical devices with handle/address translation, and each submitted frame
// is executed by the GPU chosen by the frame scheduler (alternate frame
// rendering). Frames rendered by a secondary GPU are copied to the primary
// GPU's swap chain through a cross-adapter heap before presentation.
#pragma once

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace vyrl {

using Microsoft::WRL::ComPtr;

constexpr int kMaxGpus = 4;

// ---------------------------------------------------------------------------
// Configuration (environment variables, read once).
//   VYR_MODE    = afr (default) | broadcast | primary
//   VYR_AFR     = comma separated GPU pattern per frame, e.g. "0,1" or "0,0,0,1",
//                 or "auto" (adaptive weighting from GPU timestamps)
//   VYR_HIDE    = 1 hides the physical adapters from enumeration
//   VYR_DEFAULT = 1 makes D3D12CreateDevice(nullptr) use the virtual adapter
//   VYR_LOG     = 0 none, 1 info (default), 2 verbose
//   VYR_TEARING = 1 benchmark knob: flip-model swap chains get ALLOW_TEARING and
//                 SyncInterval-0 presents tear, so frame rate is not capped at
//                 the display refresh. Applied identically in every mode.
// Every key can also be set in vyrgpu.ini next to the executable, section
// [vyrgpu]; an environment variable takes precedence over the file.
// Native: the virtual adapter is not offered and devices are created on the
// physical adapters directly; the layer only counts presented frames. Used
// to measure an application on a single physical GPU with the same tooling.
enum class Mode { AFR, Broadcast, Primary, Native };
struct Config {
  Mode mode = Mode::AFR;
  std::vector<int> afr_pattern = {0, 1};
  bool afr_auto = true;  // default; an explicit VYR_AFR pattern turns it off
  bool hide_physical = false;
  bool default_virtual = true;
  int log_level = 1;
  long long capture_frame = -1;  // VYR_CAPTURE=N: dump presented frame N (verification)
  bool tearing = false;
};
const Config& config();
std::string env(const char* name);

void log(int level, const char* fmt, ...);
#define VLOG(...) ::vyrl::log(1, __VA_ARGS__)
#define VLOGV(...) ::vyrl::log(2, __VA_ARGS__)

// Real system entry points (loaded from System32 by full path).
struct Backend {
  HMODULE dxgi = nullptr, d3d12 = nullptr;
  HRESULT(WINAPI* CreateDXGIFactory2)(UINT, REFIID, void**) = nullptr;
  HRESULT(WINAPI* CreateDXGIFactory1)(REFIID, void**) = nullptr;
  HRESULT(WINAPI* CreateDXGIFactory)(REFIID, void**) = nullptr;
  HRESULT(WINAPI* D3D12CreateDevice)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**) = nullptr;
  HRESULT(WINAPI* D3D12GetInterface)(REFCLSID, REFIID, void**) = nullptr;
};
Backend& backend();
FARPROC real_proc(HMODULE m, const char* name);

// ---------------------------------------------------------------------------
// Private IID used to recognise our own objects when the application hands
// them back: QueryInterface(IID_IVyrObject) succeeds only on VyrGPU wrappers.
inline constexpr GUID IID_IVyrObject = {0x7a1e3c52, 0x9b44, 0x4d7e, {0xa2, 0xf1, 0x56, 0xc0, 0xd9, 0xe1, 0xb7, 0xa3}};
inline bool is_vyr(IUnknown* p) {
  if (!p) return false;
  void* o = nullptr;
  if (FAILED(p->QueryInterface(IID_IVyrObject, &o)) || !o) return false;
  static_cast<IUnknown*>(o)->Release();
  return true;
}

// Physical side of the virtual adapter.
struct PhysicalSet {
  std::vector<ComPtr<IDXGIAdapter4>> adapters;  // [0] = primary (display)
  std::vector<DXGI_ADAPTER_DESC3> descs;
  LUID virtual_luid{};
};
PhysicalSet& physical();  // lazily enumerates discrete, non-UMA adapters

// Statistics exposed through the log / an env-selected stats file.
struct Stats {
  std::atomic<uint64_t> frames{0};
  std::atomic<uint64_t> frames_on[kMaxGpus] = {};
  std::atomic<uint64_t> lists_on[kMaxGpus] = {};
  std::atomic<uint64_t> composite_copies{0};
  std::atomic<uint64_t> upload_sync_bytes{0};
  std::atomic<uint64_t> broadcast_data_lists{0};
  std::atomic<uint64_t> replay_lists{0};  // AFR: copy/barrier replays on GPUs that skipped a submission
  std::atomic<uint64_t> replay_ops{0};  // AFR: copy-only lists executed on every GPU
  // Frame capture (VYR_CAPTURE): hash of the presented image and who rendered it.
  std::atomic<long long> capture_frame{-1};
  std::atomic<int> capture_gpu{-1};
  std::atomic<uint64_t> capture_hash{0};
};
Stats& stats();
// Records a presented frame; logs the frame rate once per second to
// vyrgpu.log and appends it to vyrgpu_fps.csv next to the executable.
void note_present();
void write_stats_file();
// Native mode wraps physical adapters; runtimes must receive the real one.
IUnknown* native_adapter_of(IUnknown* adapter);

// Simple private-data store for ID3D12Object / IDXGIObject.
class PrivateData {
 public:
  HRESULT get(REFGUID g, UINT* size, void* data);
  HRESULT set(REFGUID g, UINT size, const void* data);
  HRESULT set_interface(REFGUID g, const IUnknown* p);

 private:
  std::mutex mu_;
  std::map<std::string, std::vector<uint8_t>> data_;
  std::map<std::string, ComPtr<IUnknown>> ifaces_;
};

std::string guid_str(REFGUID g);

// Runtime-internal interfaces. The Windows graphics runtime (d3d11.dll,
// d3d11on12.dll, D3D12Core.dll, dxgi.dll, ...) queries objects the
// application hands it for private interfaces VyrGPU does not virtualise
// (e.g. D3D11CreateDevice on the virtual adapter, D3D11On12CreateDevice on
// the virtual device). Such queries - and only when they come from a runtime
// module, never from the application - are answered by the matching
// physical object of the primary GPU. The work done through them runs on
// GPU0 only.
bool is_runtime_caller(void* return_address);
void log_runtime_delegation(const char* cls, REFIID riid);

}  // namespace vyrl
