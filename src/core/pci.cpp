#include "core/pci.h"

#include <initguid.h>
#include <devpkey.h>
#include <pciprop.h>
#include <setupapi.h>
#include <cfgmgr32.h>
#include <devguid.h>
#include <winternl.h>
#include <d3dkmthk.h>

namespace vyr {

double pcie_lane_bandwidth(uint32_t gen) {
  // Raw signalling rate (GT/s) and encoding efficiency per generation.
  switch (gen) {
    case 1: return 2.5e9 * 8.0 / 10.0 / 8.0;
    case 2: return 5.0e9 * 8.0 / 10.0 / 8.0;
    case 3: return 8.0e9 * 128.0 / 130.0 / 8.0;
    case 4: return 16.0e9 * 128.0 / 130.0 / 8.0;
    case 5: return 32.0e9 * 128.0 / 130.0 / 8.0;
    // FLIT mode. Count TLP and DLP bytes, excluding CRC and FEC.
    case 6: return 64.0e9 * 242.0 / 256.0 / 8.0;
    case 7: return 128.0e9 * 242.0 / 256.0 / 8.0;
    default: return 0.0;
  }
}

static double link_rate(uint32_t gen, uint32_t width) {
  switch (width) {
    case 1: case 2: case 4: case 8: case 12: case 16: case 32:
      return pcie_lane_bandwidth(gen) * width;
    default: return 0.0;
  }
}

bool PciInfo::has_live_link() const { return link_rate(live_gen, live_width) > 0; }
double PciInfo::theoretical_bw_current() const { return link_rate(gen_current, width_current); }
double PciInfo::theoretical_bw_effective() const {
  return has_live_link() ? link_rate(live_gen, live_width) : theoretical_bw_current();
}
double PciInfo::theoretical_bw_max() const { return link_rate(gen_max, width_max); }

std::string PciInfo::link_string() const {
  if (!valid || !theoretical_bw_effective()) return "unknown";
  char buf[192];
  if (has_live_link())
    std::snprintf(buf, sizeof(buf), "Gen%u x%u live via %s (PnP Gen%u x%u, max Gen%u x%u, %.2f GB/s theoretical)",
                  live_gen, live_width, live_source.c_str(), gen_current, width_current, gen_max, width_max,
                  theoretical_bw_effective() / 1e9);
  else
    std::snprintf(buf, sizeof(buf), "Gen%u x%u (max Gen%u x%u, %.2f GB/s theoretical)", gen_current, width_current,
                  gen_max, width_max, theoretical_bw_current() / 1e9);
  return buf;
}

namespace {

template <typename T>
bool get_prop(HDEVINFO set, SP_DEVINFO_DATA* dev, const DEVPROPKEY& key, T* out) {
  DEVPROPTYPE type;
  return SetupDiGetDevicePropertyW(set, dev, &key, &type, reinterpret_cast<PBYTE>(out), sizeof(T), nullptr, 0) != FALSE;
}

std::string devnode_string(DEVINST inst, const DEVPROPKEY& key) {
  DEVPROPTYPE type;
  wchar_t buf[512];
  ULONG size = sizeof(buf);
  if (CM_Get_DevNode_PropertyW(inst, &key, &type, reinterpret_cast<PBYTE>(buf), &size, 0) != CR_SUCCESS) return {};
  return narrow(buf);
}

bool adapter_address(LUID luid, D3DKMT_ADAPTERADDRESS* addr) {
  D3DKMT_OPENADAPTERFROMLUID open{};
  open.AdapterLuid = luid;
  if (D3DKMTOpenAdapterFromLuid(&open) != 0) return false;
  D3DKMT_QUERYADAPTERINFO q{};
  q.hAdapter = open.hAdapter;
  q.Type = KMTQAITYPE_ADAPTERADDRESS;
  q.pPrivateDriverData = addr;
  q.PrivateDriverDataSize = sizeof(*addr);
  NTSTATUS st = D3DKMTQueryAdapterInfo(&q);
  D3DKMT_CLOSEADAPTER close{open.hAdapter};
  D3DKMTCloseAdapter(&close);
  return st == 0;
}

}  // namespace

PciInfo query_pci_info(LUID luid, uint32_t vendor_id) {
  PciInfo info;
  D3DKMT_ADAPTERADDRESS addr{};
  if (!adapter_address(luid, &addr)) return info;
  info.bus = addr.BusNumber;
  info.device = addr.DeviceNumber;
  info.function = addr.FunctionNumber;

  HDEVINFO set = SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, nullptr, nullptr, DIGCF_PRESENT);
  if (set == INVALID_HANDLE_VALUE) return info;
  SP_DEVINFO_DATA dev{sizeof(SP_DEVINFO_DATA)};
  for (DWORD i = 0; SetupDiEnumDeviceInfo(set, i, &dev); ++i) {
    UINT32 bus = 0, address = 0;
    if (!get_prop(set, &dev, DEVPKEY_Device_BusNumber, &bus)) continue;
    if (!get_prop(set, &dev, DEVPKEY_Device_Address, &address)) continue;
    // DEVPKEY_Device_Address for PCI = (device << 16) | function.
    if (bus != addr.BusNumber || (address >> 16) != addr.DeviceNumber || (address & 0xFFFF) != addr.FunctionNumber)
      continue;
    UINT32 v = 0;
    if (get_prop(set, &dev, DEVPKEY_PciDevice_CurrentLinkSpeed, &v)) info.gen_current = v;
    if (get_prop(set, &dev, DEVPKEY_PciDevice_MaxLinkSpeed, &v)) info.gen_max = v;
    if (get_prop(set, &dev, DEVPKEY_PciDevice_CurrentLinkWidth, &v)) info.width_current = v;
    if (get_prop(set, &dev, DEVPKEY_PciDevice_MaxLinkWidth, &v)) info.width_max = v;
    info.instance_id = devnode_string(dev.DevInst, DEVPKEY_Device_InstanceId);
    info.valid = true;
    // Walk the parent chain (PCIe bridges / switch ports / root port).
    DEVINST cur = dev.DevInst, parent;
    while (CM_Get_Parent(&parent, cur, 0) == CR_SUCCESS) {
      PciNode n{devnode_string(parent, DEVPKEY_Device_InstanceId), devnode_string(parent, DEVPKEY_Device_DeviceDesc)};
      if (n.instance_id.rfind("PCI\\", 0) != 0 && n.instance_id.rfind("ACPI\\", 0) != 0) break;
      info.upstream.push_back(n);
      cur = parent;
    }
    break;
  }
  SetupDiDestroyDeviceInfoList(set);
  refresh_live_link(info, vendor_id);
  return info;
}

int gpu_utilization(const PciInfo& info, uint32_t vendor_id) {
  if (!info.valid || vendor_id != 0x10DE) return -1;
  static HMODULE m = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!m) return -1;
  using PFN_init = int(__cdecl*)();
  using PFN_handle = int(__cdecl*)(const char*, void**);
  struct Util { unsigned gpu, memory; };
  using PFN_util = int(__cdecl*)(void*, Util*);
  static auto init = reinterpret_cast<PFN_init>(GetProcAddress(m, "nvmlInit_v2"));
  static auto by_bus = reinterpret_cast<PFN_handle>(GetProcAddress(m, "nvmlDeviceGetHandleByPciBusId_v2"));
  static auto util = reinterpret_cast<PFN_util>(GetProcAddress(m, "nvmlDeviceGetUtilizationRates"));
  static bool ok = init && by_bus && util && init() == 0;
  if (!ok) return -1;
  char bus[32];
  std::snprintf(bus, sizeof(bus), "00000000:%02X:%02X.%X", info.bus, info.device, info.function);
  void* dev = nullptr;
  if (by_bus(bus, &dev) != 0) return -1;
  Util u{};
  if (util(dev, &u) != 0 || u.gpu > 100) return -1;
  return int(u.gpu);
}

void refresh_live_link(PciInfo& info, uint32_t vendor_id) {
  // A transient failure must not make an older measurement look current.
  info.live_gen = info.live_width = 0;
  info.live_source.clear();
  if (!info.valid || vendor_id != 0x10DE) return;
  // NVML ships with the NVIDIA display driver (System32\nvml.dll).
  static HMODULE m = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!m) return;
  using PFN_init = int(__cdecl*)();
  using PFN_handle = int(__cdecl*)(const char*, void**);
  using PFN_uint = int(__cdecl*)(void*, unsigned*);
  static auto init = reinterpret_cast<PFN_init>(GetProcAddress(m, "nvmlInit_v2"));
  static auto by_bus = reinterpret_cast<PFN_handle>(GetProcAddress(m, "nvmlDeviceGetHandleByPciBusId_v2"));
  static auto gen = reinterpret_cast<PFN_uint>(GetProcAddress(m, "nvmlDeviceGetCurrPcieLinkGeneration"));
  static auto width = reinterpret_cast<PFN_uint>(GetProcAddress(m, "nvmlDeviceGetCurrPcieLinkWidth"));
  static bool ok = init && by_bus && gen && width && init() == 0;
  if (!ok) return;
  char bus[32];
  std::snprintf(bus, sizeof(bus), "00000000:%02X:%02X.%X", info.bus, info.device, info.function);
  void* dev = nullptr;
  if (by_bus(bus, &dev) != 0) return;
  unsigned g = 0, w = 0;
  if (gen(dev, &g) == 0 && width(dev, &w) == 0 && link_rate(g, w) > 0) {
    info.live_gen = g;
    info.live_width = w;
    info.live_source = "NVML";
  }
}

// ---------------------------------------------------------------------------
CudaP2PReport query_cuda_p2p() {
  CudaP2PReport r;
  HMODULE m = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!m) { r.note = "nvcuda.dll not present"; return r; }
  using PFN_cuInit = int(__stdcall*)(unsigned);
  using PFN_cuDeviceGetCount = int(__stdcall*)(int*);
  using PFN_cuDeviceGet = int(__stdcall*)(int*, int);
  using PFN_cuDeviceGetName = int(__stdcall*)(char*, int, int);
  using PFN_cuDeviceGetPCIBusId = int(__stdcall*)(char*, int, int);
  using PFN_cuDeviceCanAccessPeer = int(__stdcall*)(int*, int, int);
  using PFN_cuDeviceGetAttribute = int(__stdcall*)(int*, int, int);
  auto cuInit = reinterpret_cast<PFN_cuInit>(GetProcAddress(m, "cuInit"));
  auto cuDeviceGetCount = reinterpret_cast<PFN_cuDeviceGetCount>(GetProcAddress(m, "cuDeviceGetCount"));
  auto cuDeviceGet = reinterpret_cast<PFN_cuDeviceGet>(GetProcAddress(m, "cuDeviceGet"));
  auto cuDeviceGetName = reinterpret_cast<PFN_cuDeviceGetName>(GetProcAddress(m, "cuDeviceGetName"));
  auto cuDeviceGetPCIBusId = reinterpret_cast<PFN_cuDeviceGetPCIBusId>(GetProcAddress(m, "cuDeviceGetPCIBusId"));
  auto cuDeviceCanAccessPeer = reinterpret_cast<PFN_cuDeviceCanAccessPeer>(GetProcAddress(m, "cuDeviceCanAccessPeer"));
  auto cuDeviceGetAttribute = reinterpret_cast<PFN_cuDeviceGetAttribute>(GetProcAddress(m, "cuDeviceGetAttribute"));
  if (!cuInit || !cuDeviceGetCount || !cuDeviceGet || !cuDeviceCanAccessPeer) {
    r.note = "nvcuda.dll missing entry points";
    return r;
  }
  if (cuInit(0) != 0) { r.note = "cuInit failed"; return r; }
  int n = 0;
  cuDeviceGetCount(&n);
  r.available = true;
  std::vector<int> devs(n);
  for (int i = 0; i < n; ++i) {
    cuDeviceGet(&devs[i], i);
    CudaP2PReport::Dev d;
    char buf[256] = {};
    if (cuDeviceGetName) { cuDeviceGetName(buf, sizeof(buf), devs[i]); d.name = buf; }
    if (cuDeviceGetPCIBusId) { cuDeviceGetPCIBusId(buf, sizeof(buf), devs[i]); d.pci_bus_id = buf; }
    int tcc = 0;
    if (cuDeviceGetAttribute) cuDeviceGetAttribute(&tcc, 35 /*CU_DEVICE_ATTRIBUTE_TCC_DRIVER*/, devs[i]);
    d.tcc = tcc != 0;
    r.devices.push_back(d);
  }
  r.can_access_peer.assign(n, std::vector<int>(n, 0));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (i != j) cuDeviceCanAccessPeer(&r.can_access_peer[i][j], devs[i], devs[j]);
  // Library intentionally kept loaded: unloading nvcuda after cuInit is unsafe.
  return r;
}

}  // namespace vyr
