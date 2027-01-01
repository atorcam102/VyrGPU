// VyrGPU Vulkan shim: an app-local vulkan-1.dll placed next to an unmodified
// application's executable. Windows' standard DLL search order finds it before
// System32's Vulkan loader; it loads the real loader by full path and forwards
// every export to it (vk_trampolines.asm), except the few entry points below.
// Nothing is registered on the system: no implicit layer, no registry key, no
// environment change. Delete the DLL to undo.
//
// Stage 1 (this file): the discrete GPUs are presented as one physical device,
// "VyrGPU Virtual Graphics Adapter". It reports only what every member GPU
// supports: features and extensions are intersected, limits are the most
// restrictive. vkCreateDevice creates the application's device on GPU0 and a
// shadow device with the same features on every other member. All work still
// executes on GPU0.
//
// Stage 2 (VYR_MODE=broadcast, see vk_mirror.*): every object is mirrored on
// the other GPUs and every submission executes on all of them. The virtual
// device then also hides what cannot be mirrored (device addresses) and
// reports the smallest device-local heap, since every resource exists on
// every GPU.
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "vk_mirror.h"
#include "vk_queues.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

extern "C" void* vyr_vk_tramp_table[];  // used by vk_trampolines.asm

namespace {

const char* kTrampNames[] = {
#include "vk_tramp_names.inc"
};

struct FeatStruct {
  VkStructureType stype;
  size_t size;
};
const FeatStruct kFeatStructs[] = {
#include "vk_feature_structs.inc"
};

constexpr char kVirtualName[] = "VyrGPU Virtual Graphics Adapter";
using vyrvk::kMaxGpus;

std::wstring g_exe_dir;
#define g_real g_vk_real

// ---------------------------------------------------------------------------
// Settings: environment first, then vyrgpu.ini next to the executable (same
// file and key names as the D3D12 layer).
std::string setting(const char* name) {
  char buf[256];
  DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
  if (n && n < sizeof(buf)) return std::string(buf, n);
  wchar_t wname[64], wbuf[256];
  MultiByteToWideChar(CP_ACP, 0, name, -1, wname, 64);
  n = GetPrivateProfileStringW(L"vyrgpu", wname, L"", wbuf, 256, (g_exe_dir + L"vyrgpu.ini").c_str());
  std::string out;
  for (DWORD i = 0; i < n; ++i) out.push_back(char(wbuf[i]));
  return out;
}

}  // namespace

HMODULE g_vk_real = nullptr;

namespace vyrvk {
void vlog(const char* fmt, ...) {
  static std::mutex mu;
  char msg[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof(msg), fmt, ap);
  va_end(ap);
  SYSTEMTIME st;
  GetLocalTime(&st);
  char line[1200];
  snprintf(line, sizeof(line), "[%02d:%02d:%02d.%03d] [VyrGPU-VK] %s\n", st.wHour, st.wMinute, st.wSecond,
           st.wMilliseconds, msg);
  OutputDebugStringA(line);
  std::lock_guard lk(mu);
  FILE* f = _wfopen((g_exe_dir + L"vyrgpu.log").c_str(), L"a");
  if (f) {
    fputs(line, f);
    fclose(f);
  }
}
}  // namespace vyrvk

namespace {
using vyrvk::vlog;

template <class T>
T real(const char* name) {
  return reinterpret_cast<T>(GetProcAddress(g_real, name));
}

// ---------------------------------------------------------------------------
// Membership: discrete GPUs, primary first (the one driving a display, then
// by device-local memory), at most kMaxGpus. Fewer than two: pass-through.
struct InstanceInfo {
  std::vector<VkPhysicalDevice> visible;  // primary first
  std::vector<VkPhysicalDevice> shadows;
};
using Membership = std::shared_ptr<const InstanceInfo>;

struct State {
  std::mutex mu;
  std::map<VkInstance, Membership> instances;
  struct DeviceInfo {
    std::vector<VkDevice> shadows;
    vyrvk::Dev* mirror = nullptr;
  };
  std::map<VkDevice, DeviceInfo> devices;
};
State& st() {
  static State s;
  return s;
}

// VYR_MODE=broadcast: stage 2 mirroring. Any other mode: stage 1 (GPU0 executes).
bool mirror_mode() {
  static int m = setting("VYR_MODE") == "broadcast" ? 1 : 0;
  return m != 0;
}

bool hidden_in_broadcast(const char* name) {
  static const char* const additional[] = {
      "VK_KHR_buffer_device_address", "VK_EXT_buffer_device_address", "VK_KHR_ray_query", "VK_NV_ray_tracing",
      "VK_KHR_ray_tracing_position_fetch", "VK_NV_ray_tracing_motion_blur", "VK_NV_displacement_micromap",
      "VK_KHR_external_memory_win32", "VK_KHR_external_semaphore_win32", "VK_KHR_external_fence_win32",
      "VK_NV_external_memory_win32", "VK_KHR_win32_keyed_mutex", "VK_NV_win32_keyed_mutex", "VK_NVX_binary_import",
      "VK_NVX_image_view_handle", "VK_EXT_shader_object"};
  for (auto* h : vyrvk::kHiddenExtensions)
    if (strcmp(h, name) == 0) return true;
  for (auto* h : additional)
    if (strcmp(h, name) == 0) return true;
  return false;
}

Membership membership(VkPhysicalDevice pd) {
  auto& s = st();
  std::lock_guard lk(s.mu);
  for (const auto& [inst, group] : s.instances)
    if (group && pd == group->visible.front()) return group;
  return {};
}

bool display_luid(const uint8_t luid[VK_LUID_SIZE]) {
  Microsoft::WRL::ComPtr<IDXGIFactory1> f;
  HMODULE dxgi = GetModuleHandleW(L"dxgi.dll");
  if (!dxgi) dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  auto create = dxgi ? reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(GetProcAddress(dxgi, "CreateDXGIFactory1"))
                     : nullptr;
  if (!create || FAILED(create(IID_PPV_ARGS(&f)))) return false;
  for (UINT i = 0;; ++i) {
    Microsoft::WRL::ComPtr<IDXGIAdapter1> a;
    if (FAILED(f->EnumAdapters1(i, &a))) break;
    DXGI_ADAPTER_DESC1 d{};
    if (FAILED(a->GetDesc1(&d))) continue;
    Microsoft::WRL::ComPtr<IDXGIOutput> o;
    if (memcmp(&d.AdapterLuid, luid, VK_LUID_SIZE) == 0) return SUCCEEDED(a->EnumOutputs(0, &o));
  }
  return false;
}

// A count and a subsequent fill can see different lists. Never build an
// adapter or an extension intersection from the prefix of a changing list.
template <class T, class Enumerate>
VkResult enumerate_all(std::vector<T>& list, Enumerate enumerate) {
  for (unsigned attempt = 0; attempt < 4; ++attempt) {
    uint32_t n = 0;
    VkResult r = enumerate(&n, nullptr);
    if (r != VK_SUCCESS) return r;
    list.resize(n);
    if (!n) return VK_SUCCESS;
    r = enumerate(&n, list.data());
    if (r == VK_INCOMPLETE) continue;
    if (r == VK_SUCCESS) list.resize(n);
    return r;
  }
  return VK_INCOMPLETE;
}

VkResult scan(VkInstance inst, Membership& group) {
  auto& s = st();
  {
    std::lock_guard lk(s.mu);
    if (auto it = s.instances.find(inst); it != s.instances.end()) {
      group = it->second;
      return VK_SUCCESS;
    }
  }
  if (setting("VYR_VULKAN") == "0") return VK_SUCCESS;
  auto enum_pd = real<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
  auto gipa = real<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
  auto props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(inst, "vkGetPhysicalDeviceProperties2"));
  if (!props2)
    props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(inst, "vkGetPhysicalDeviceProperties2KHR"));
  auto mem = real<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
  std::vector<VkPhysicalDevice> all;
  VkResult r = enumerate_all(all, [&](uint32_t* n, VkPhysicalDevice* out) { return enum_pd(inst, n, out); });
  if (r != VK_SUCCESS) return r;
  struct Cand {
    VkPhysicalDevice pd;
    bool display;
    VkDeviceSize local;
    std::string name;
  };
  std::vector<Cand> c;
  for (auto pd : all) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    if (props2) props2(pd, &p);
    else real<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties")(pd, &p.properties);
    vlog("loader device: %s (type %d)", p.properties.deviceName, int(p.properties.deviceType));
    // Integrated GPUs add little and share system memory; VYR_VK_INTEGRATED=1
    // admits them anyway, to test mirroring across vendors with one discrete GPU.
    const bool integrated_ok =
        p.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && setting("VYR_VK_INTEGRATED") == "1";
    if (p.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !integrated_ok) continue;
    VkPhysicalDeviceMemoryProperties m{};
    mem(pd, &m);
    VkDeviceSize local = 0;
    for (uint32_t h = 0; h < m.memoryHeapCount; ++h)
      if (m.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local = std::max(local, m.memoryHeaps[h].size);
    c.push_back({pd, id.deviceLUIDValid && display_luid(id.deviceLUID), local, p.properties.deviceName});
  }
  std::stable_sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) {
    if (a.display != b.display) return a.display;
    return a.local > b.local;
  });
  if (c.size() > kMaxGpus) c.resize(kMaxGpus);
  if (c.size() >= 2) {
    auto info = std::make_shared<InstanceInfo>();
    info->visible.push_back(c.front().pd);
    for (size_t i = 1; i < c.size(); ++i) info->shadows.push_back(c[i].pd);
    for (auto pd : all)
      if (std::none_of(c.begin(), c.end(), [pd](const Cand& x) { return x.pd == pd; })) info->visible.push_back(pd);
    group = std::move(info);
  }
  // Concurrent first scans may both query the loader. Publish only one
  // complete snapshot and keep driver calls outside the state lock.
  {
    std::lock_guard lk(s.mu);
    auto [it, inserted] = s.instances.emplace(inst, group);
    if (!inserted) {
      group = it->second;
      return VK_SUCCESS;
    }
  }
  for (size_t i = 0; i < c.size(); ++i)
    vlog("physical GPU %zu: %s (%llu MiB)%s", i, c[i].name.c_str(),
         (unsigned long long)(c[i].local >> 20), i == 0 ? " [primary/display]" : "");
  if (!group) vlog("fewer than two discrete GPUs: pass-through");
  return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Intersection of what the member GPUs support.
template <class T>
void lim_min(T& a, T b) { a = std::min(a, b); }
template <class T>
void lim_max(T& a, T b) { a = std::max(a, b); }

void intersect_limits(VkPhysicalDeviceLimits& a, const VkPhysicalDeviceLimits& b) {
#define MIN_(f) lim_min(a.f, b.f)
#define MAX_(f) lim_max(a.f, b.f)
#define AND_(f) a.f &= b.f
  MIN_(maxImageDimension1D); MIN_(maxImageDimension2D); MIN_(maxImageDimension3D); MIN_(maxImageDimensionCube);
  MIN_(maxImageArrayLayers); MIN_(maxTexelBufferElements); MIN_(maxUniformBufferRange); MIN_(maxStorageBufferRange);
  MIN_(maxPushConstantsSize); MIN_(maxMemoryAllocationCount); MIN_(maxSamplerAllocationCount);
  MAX_(bufferImageGranularity); MIN_(sparseAddressSpaceSize); MIN_(maxBoundDescriptorSets);
  MIN_(maxPerStageDescriptorSamplers); MIN_(maxPerStageDescriptorUniformBuffers);
  MIN_(maxPerStageDescriptorStorageBuffers); MIN_(maxPerStageDescriptorSampledImages);
  MIN_(maxPerStageDescriptorStorageImages); MIN_(maxPerStageDescriptorInputAttachments); MIN_(maxPerStageResources);
  MIN_(maxDescriptorSetSamplers); MIN_(maxDescriptorSetUniformBuffers); MIN_(maxDescriptorSetUniformBuffersDynamic);
  MIN_(maxDescriptorSetStorageBuffers); MIN_(maxDescriptorSetStorageBuffersDynamic);
  MIN_(maxDescriptorSetSampledImages); MIN_(maxDescriptorSetStorageImages); MIN_(maxDescriptorSetInputAttachments);
  MIN_(maxVertexInputAttributes); MIN_(maxVertexInputBindings); MIN_(maxVertexInputAttributeOffset);
  MIN_(maxVertexInputBindingStride); MIN_(maxVertexOutputComponents); MIN_(maxTessellationGenerationLevel);
  MIN_(maxTessellationPatchSize); MIN_(maxTessellationControlPerVertexInputComponents);
  MIN_(maxTessellationControlPerVertexOutputComponents); MIN_(maxTessellationControlPerPatchOutputComponents);
  MIN_(maxTessellationControlTotalOutputComponents); MIN_(maxTessellationEvaluationInputComponents);
  MIN_(maxTessellationEvaluationOutputComponents); MIN_(maxGeometryShaderInvocations);
  MIN_(maxGeometryInputComponents); MIN_(maxGeometryOutputComponents); MIN_(maxGeometryOutputVertices);
  MIN_(maxGeometryTotalOutputComponents); MIN_(maxFragmentInputComponents); MIN_(maxFragmentOutputAttachments);
  MIN_(maxFragmentDualSrcAttachments); MIN_(maxFragmentCombinedOutputResources); MIN_(maxComputeSharedMemorySize);
  for (int i = 0; i < 3; ++i) MIN_(maxComputeWorkGroupCount[i]), MIN_(maxComputeWorkGroupSize[i]);
  MIN_(maxComputeWorkGroupInvocations); MIN_(subPixelPrecisionBits); MIN_(subTexelPrecisionBits);
  MIN_(mipmapPrecisionBits); MIN_(maxDrawIndexedIndexValue); MIN_(maxDrawIndirectCount); MIN_(maxSamplerLodBias);
  MIN_(maxSamplerAnisotropy); MIN_(maxViewports); MIN_(maxViewportDimensions[0]); MIN_(maxViewportDimensions[1]);
  MAX_(viewportBoundsRange[0]); MIN_(viewportBoundsRange[1]); MIN_(viewportSubPixelBits);
  MAX_(minMemoryMapAlignment); MAX_(minTexelBufferOffsetAlignment); MAX_(minUniformBufferOffsetAlignment);
  MAX_(minStorageBufferOffsetAlignment); MAX_(minTexelOffset); MIN_(maxTexelOffset); MAX_(minTexelGatherOffset);
  MIN_(maxTexelGatherOffset); MAX_(minInterpolationOffset); MIN_(maxInterpolationOffset);
  MIN_(subPixelInterpolationOffsetBits); MIN_(maxFramebufferWidth); MIN_(maxFramebufferHeight);
  MIN_(maxFramebufferLayers); AND_(framebufferColorSampleCounts); AND_(framebufferDepthSampleCounts);
  AND_(framebufferStencilSampleCounts); AND_(framebufferNoAttachmentsSampleCounts); MIN_(maxColorAttachments);
  AND_(sampledImageColorSampleCounts); AND_(sampledImageIntegerSampleCounts); AND_(sampledImageDepthSampleCounts);
  AND_(sampledImageStencilSampleCounts); AND_(storageImageSampleCounts); MIN_(maxSampleMaskWords);
  AND_(timestampComputeAndGraphics);  // timestampPeriod: GPU0's, it executes the queries
  MIN_(maxClipDistances); MIN_(maxCullDistances); MIN_(maxCombinedClipAndCullDistances);
  MIN_(discreteQueuePriorities); MAX_(pointSizeRange[0]); MIN_(pointSizeRange[1]); MAX_(lineWidthRange[0]);
  MIN_(lineWidthRange[1]); MAX_(pointSizeGranularity); MAX_(lineWidthGranularity); AND_(strictLines);
  AND_(standardSampleLocations); MAX_(optimalBufferCopyOffsetAlignment); MAX_(optimalBufferCopyRowPitchAlignment);
  MAX_(nonCoherentAtomSize);
#undef MIN_
#undef MAX_
#undef AND_
}

void virtualize_properties(const InstanceInfo& group, VkPhysicalDeviceProperties& p) {
  auto get = real<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
  bool same_vendor = true;
  for (auto pd : group.shadows) {
    VkPhysicalDeviceProperties o{};
    get(pd, &o);
    p.apiVersion = std::min(p.apiVersion, o.apiVersion);
    same_vendor = same_vendor && o.vendorID == p.vendorID;
    intersect_limits(p.limits, o.limits);
  }
  if (!same_vendor) p.vendorID = 0x5659;  // not a PCI vendor: applications take generic code paths
  strncpy_s(p.deviceName, kVirtualName, _TRUNCATE);
}

const FeatStruct* feat_struct(VkStructureType t) {
  for (auto& f : kFeatStructs)
    if (f.stype == t) return &f;
  return nullptr;
}

void and_bools(void* a, const void* b, size_t from, size_t to) {
  for (size_t off = from; off + sizeof(VkBool32) <= to; off += sizeof(VkBool32))
    *reinterpret_cast<VkBool32*>(static_cast<char*>(a) + off) &=
        *reinterpret_cast<const VkBool32*>(static_cast<const char*>(b) + off);
}

// The application's chain was filled for GPU0; each other member fills a
// copy of the known feature structs, and every VkBool32 is ANDed back.
void intersect_features2(const InstanceInfo& group, VkPhysicalDeviceFeatures2* app) {
  auto get = real<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2");
  for (auto pd : group.shadows) {
    std::vector<std::vector<char>> copies;
    std::vector<VkBaseOutStructure*> src;
    VkPhysicalDeviceFeatures2 head{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkBaseOutStructure* tail = reinterpret_cast<VkBaseOutStructure*>(&head);
    for (auto* s = static_cast<VkBaseOutStructure*>(app->pNext); s; s = s->pNext) {
      const FeatStruct* fs = feat_struct(s->sType);
      if (!fs) {
        static std::mutex warn_mu;
        static std::set<int> warned;
        std::lock_guard lk(warn_mu);
        if (warned.insert(s->sType).second) vlog("feature struct sType %d not intersected (unknown)", s->sType);
        continue;
      }
      copies.emplace_back(fs->size, 0);
      auto* c = reinterpret_cast<VkBaseOutStructure*>(copies.back().data());
      c->sType = s->sType;
      tail->pNext = c;
      tail = c;
      src.push_back(s);
    }
    get(pd, &head);
    and_bools(&app->features, &head.features, 0, sizeof(VkPhysicalDeviceFeatures));
    for (size_t i = 0; i < src.size(); ++i)
      and_bools(src[i], copies[i].data(), sizeof(VkBaseOutStructure), feat_struct(src[i]->sType)->size);
  }
}

VkResult device_extensions(VkPhysicalDevice pd, std::vector<VkExtensionProperties>& ext) {
  auto f = real<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
  return enumerate_all(ext, [&](uint32_t* n, VkExtensionProperties* out) { return f(pd, nullptr, n, out); });
}

template <class T>
VkResult fill_out(const std::vector<T>& v, uint32_t* count, T* out) {
  if (!out) {
    *count = uint32_t(v.size());
    return VK_SUCCESS;
  }
  uint32_t k = std::min<uint32_t>(*count, uint32_t(v.size()));
  std::copy(v.begin(), v.begin() + k, out);
  *count = k;
  return k < v.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

}  // namespace

namespace vyrvk {
PFN_vkVoidFunction fallback(const void* dispatchable, int index) {
  // Only a non-mirrored device reached through vkGetInstanceProcAddr
  // needs this path. Its extension command belongs to that device.
  VkDevice owner = VK_NULL_HANDLE;
  const void* key = *static_cast<const void* const*>(dispatchable);
  {
    auto& s = st();
    std::lock_guard lk(s.mu);
    for (const auto& [dev, info] : s.devices) {
      if (info.mirror || *reinterpret_cast<const void* const*>(dev) != key) continue;
      owner = dev;
      break;
    }
  }
  if (!owner) return nullptr;
  return real<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr")(owner, kCommandNames[index]);
}
}  // namespace vyrvk

// ===========================================================================
// Wrapped exports
extern "C" {

VKAPI_ATTR void VKAPI_CALL Vyr_vkDestroyInstance(VkInstance inst, const VkAllocationCallbacks* alloc) {
  // The loader may reuse both the instance and its physical-device handles.
  {
    auto& s = st();
    std::lock_guard lk(s.mu);
    s.instances.erase(inst);
  }
  real<PFN_vkDestroyInstance>("vkDestroyInstance")(inst, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkEnumeratePhysicalDevices(VkInstance inst, uint32_t* count,
                                                              VkPhysicalDevice* out) try {
  Membership group;
  VkResult r = scan(inst, group);
  if (r != VK_SUCCESS) return r;
  if (!group) return real<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices")(inst, count, out);
  return fill_out(group->visible, count, out);
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkEnumeratePhysicalDeviceGroups(VkInstance inst, uint32_t* count,
                                                                   VkPhysicalDeviceGroupProperties* out) try {
  Membership group;
  VkResult r = scan(inst, group);
  if (r != VK_SUCCESS) return r;
  if (!group) return real<PFN_vkEnumeratePhysicalDeviceGroups>("vkEnumeratePhysicalDeviceGroups")(inst, count, out);
  uint32_t n = uint32_t(group->visible.size());
  if (!out) {
    *count = n;
    return VK_SUCCESS;
  }
  uint32_t k = std::min(*count, n);
  for (uint32_t i = 0; i < k; ++i) {  // one group per visible device; sType/pNext stay the application's
    out[i].physicalDeviceCount = 1;
    out[i].physicalDevices[0] = group->visible[i];
    out[i].subsetAllocation = VK_FALSE;
  }
  *count = k;
  return k < n ? VK_INCOMPLETE : VK_SUCCESS;
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetPhysicalDeviceProperties(VkPhysicalDevice pd, VkPhysicalDeviceProperties* p) {
  real<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties")(pd, p);
  if (auto group = membership(pd)) virtualize_properties(*group, *p);
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p) {
  real<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2")(pd, p);
  if (auto group = membership(pd)) virtualize_properties(*group, p->properties);
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetPhysicalDeviceFeatures(VkPhysicalDevice pd, VkPhysicalDeviceFeatures* f) {
  auto get = real<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures");
  get(pd, f);
  auto group = membership(pd);
  if (!group) return;
  for (auto o : group->shadows) {
    VkPhysicalDeviceFeatures b{};
    get(o, &b);
    and_bools(f, &b, 0, sizeof(*f));
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetPhysicalDeviceFeatures2(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f) {
  real<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2")(pd, f);
  auto group = membership(pd);
  if (!group) return;
  intersect_features2(*group, f);
  if (!mirror_mode()) return;
  // A device address read by a shader cannot be translated between GPUs.
  for (auto* s = static_cast<VkBaseOutStructure*>(f->pNext); s; s = s->pNext) {
    if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
      auto* v = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(s);
      v->bufferDeviceAddress = v->bufferDeviceAddressCaptureReplay = v->bufferDeviceAddressMultiDevice = VK_FALSE;
    } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
      auto* v = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(s);
      v->bufferDeviceAddress = v->bufferDeviceAddressCaptureReplay = v->bufferDeviceAddressMultiDevice = VK_FALSE;
    } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT) {
      auto* v = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeaturesEXT*>(s);
      v->bufferDeviceAddress = v->bufferDeviceAddressCaptureReplay = v->bufferDeviceAddressMultiDevice = VK_FALSE;
    }
  }
}

// Mirror mode: every resource exists on every GPU, so a device-local heap is
// as large as the smallest device-local heap of the members.
void virtualize_memory(const InstanceInfo& group, VkPhysicalDeviceMemoryProperties& m) {
  if (!mirror_mode()) return;
  auto get = real<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
  for (auto o : group.shadows) {
    VkPhysicalDeviceMemoryProperties mo{};
    get(o, &mo);
    VkDeviceSize local = 0;
    for (uint32_t h = 0; h < mo.memoryHeapCount; ++h)
      if (mo.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local = std::max(local, mo.memoryHeaps[h].size);
    for (uint32_t h = 0; h < m.memoryHeapCount; ++h)
      if (m.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT && local)
        m.memoryHeaps[h].size = std::min(m.memoryHeaps[h].size, local);
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice pd,
                                                                    VkPhysicalDeviceMemoryProperties* m) {
  real<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties")(pd, m);
  if (auto group = membership(pd)) virtualize_memory(*group, *m);
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice pd,
                                                                     VkPhysicalDeviceMemoryProperties2* m) {
  real<PFN_vkGetPhysicalDeviceMemoryProperties2>("vkGetPhysicalDeviceMemoryProperties2")(pd, m);
  if (auto group = membership(pd)) virtualize_memory(*group, m->memoryProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice pd, const char* layer, uint32_t* count, VkExtensionProperties* out) try {
  auto group = membership(pd);
  if (layer || !group)
    return real<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties")(pd, layer, count,
                                                                                                  out);
  std::vector<VkExtensionProperties> common;
  VkResult r = device_extensions(pd, common);
  if (r != VK_SUCCESS) return r;
  for (auto o : group->shadows) {
    std::vector<VkExtensionProperties> ext;
    r = device_extensions(o, ext);
    if (r != VK_SUCCESS) return r;
    std::vector<VkExtensionProperties> keep;
    for (auto& e : common)
      for (auto& x : ext)
        if (strcmp(e.extensionName, x.extensionName) == 0) {
          keep.push_back(e);
          keep.back().specVersion = std::min(e.specVersion, x.specVersion);
          break;
        }
    common.swap(keep);
  }
  if (mirror_mode()) {
    common.erase(std::remove_if(common.begin(), common.end(),
                                [](const VkExtensionProperties& e) { return hidden_in_broadcast(e.extensionName); }),
                 common.end());
  }
  return fill_out(common, count, out);
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo* ci,
                                                  const VkAllocationCallbacks* alloc, VkDevice* dev) try {
  auto group = membership(pd);
  if (mirror_mode() && group) {
    for (uint32_t i = 0; i < ci->enabledExtensionCount; ++i) {
      if (hidden_in_broadcast(ci->ppEnabledExtensionNames[i])) {
        vlog("cannot mirror device extension %s", ci->ppEnabledExtensionNames[i]);
        *dev = VK_NULL_HANDLE;
        return VK_ERROR_EXTENSION_NOT_PRESENT;
      }
    }
  }
  auto create = real<PFN_vkCreateDevice>("vkCreateDevice");
  VkResult r = create(pd, ci, alloc, dev);
  if (r != VK_SUCCESS || (!group && !mirror_mode())) return r;

  auto qfp = real<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
  auto families = [&](VkPhysicalDevice p) {
    uint32_t n = 0;
    qfp(p, &n, nullptr);
    std::vector<VkQueueFamilyProperties> v(n);
    qfp(p, &n, v.data());
    return v;
  };
  // A broadcast device must have the complete set of requested queues on
  // every member. Keep new devices private until registration succeeds.
  struct PendingDevice {
    VkDevice* out;
    const VkAllocationCallbacks* allocator;
    State::DeviceInfo info;
    bool committed = false;
    ~PendingDevice() {
      if (committed) return;
      if (info.mirror) {
        vyrvk::unregister_dev(info.mirror);
        delete info.mirror;
      }
      auto destroy = real<PFN_vkDestroyDevice>("vkDestroyDevice");
      for (auto shadow : info.shadows) destroy(shadow, allocator);
      destroy(*out, allocator);
      *out = VK_NULL_HANDLE;
    }
  } pending{dev, alloc};
  if (!group) {
    // A native adapter can coexist with a broadcast device. Keep its
    // dispatch key until vkDestroyDevice, even if it has no shadows.
    auto& s = st();
    std::lock_guard lk(s.mu);
    s.devices.try_emplace(*dev);
    pending.committed = true;
    return VK_SUCCESS;
  }
  const auto fam0 = families(pd);
  auto& info = pending.info;
  info.shadows.reserve(kMaxGpus);
  std::vector<VkPhysicalDevice> shadow_pd;
  std::vector<std::vector<uint32_t>> shadow_qf;
  std::vector<VkQueue> acquire_queues;
  for (auto o : group->shadows) {
    const auto fam = families(o);
    auto qmap = vyrvk::match_families(fam0, fam, *ci);
    if (qmap.empty()) {
      vlog("no compatible, independent queues on a member GPU");
      if (mirror_mode()) return VK_ERROR_FEATURE_NOT_PRESENT;
      continue;
    }
    std::vector<VkDeviceQueueCreateInfo> qci(ci->pQueueCreateInfos,
                                             ci->pQueueCreateInfos + ci->queueCreateInfoCount);
    for (auto& q : qci) {
      q.pNext = nullptr;
      q.queueFamilyIndex = qmap[q.queueFamilyIndex];
    }
    // Only the feature structs travel to the shadow device: other structs of
    // the chain can name GPU0 objects (e.g. VkDeviceGroupDeviceCreateInfo).
    std::vector<std::vector<char>> chain;
    VkBaseOutStructure head{};
    VkBaseOutStructure* tail = &head;
    for (auto* s = static_cast<const VkBaseInStructure*>(ci->pNext); s; s = s->pNext) {
      size_t size = s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 ? sizeof(VkPhysicalDeviceFeatures2) : 0;
      if (const FeatStruct* fs = feat_struct(s->sType)) size = fs->size;
      if (!size) continue;
      chain.emplace_back(reinterpret_cast<const char*>(s), reinterpret_cast<const char*>(s) + size);
      auto* c = reinterpret_cast<VkBaseOutStructure*>(chain.back().data());
      c->pNext = nullptr;
      tail->pNext = c;
      tail = c;
    }
    VkDeviceCreateInfo sci = *ci;
    sci.pNext = head.pNext;
    sci.queueCreateInfoCount = uint32_t(qci.size());
    sci.pQueueCreateInfos = qci.data();
    VkDevice sd = VK_NULL_HANDLE;
    VkResult sr = create(o, &sci, alloc, &sd);
    if (sr != VK_SUCCESS) {
      vlog("shadow device creation failed on a member GPU (VkResult %d)", sr);
      if (mirror_mode()) return sr;
      continue;
    }
    info.shadows.push_back(sd);
    shadow_pd.push_back(o);
    shadow_qf.push_back(std::move(qmap));
    // Acquisition may precede the application's first queue lookup.
    VkQueue acquire = VK_NULL_HANDLE;
    if (mirror_mode()) {
      for (const auto& q : qci) {
        constexpr VkQueueFlags submit = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        if ((q.flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) || !(fam[q.queueFamilyIndex].queueFlags & submit))
          continue;
        if (q.flags) {
          VkDeviceQueueInfo2 qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2, nullptr, q.flags, q.queueFamilyIndex, 0};
          auto get_queue = real<PFN_vkGetDeviceQueue2>("vkGetDeviceQueue2");
          if (!get_queue) return VK_ERROR_INITIALIZATION_FAILED;
          get_queue(sd, &qi, &acquire);
        } else {
          real<PFN_vkGetDeviceQueue>("vkGetDeviceQueue")(sd, q.queueFamilyIndex, 0, &acquire);
        }
        if (!acquire) return VK_ERROR_INITIALIZATION_FAILED;
        break;
      }
    }
    acquire_queues.push_back(acquire);
  }
  if (mirror_mode() && !info.shadows.empty()) {
    auto* d = new vyrvk::Dev();
    info.mirror = d;
    d->n = 1 + int(info.shadows.size());
    d->mirror = true;
    d->dev[0] = *dev;
    d->pd[0] = pd;
    auto gdpa = real<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
    auto memprops = real<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
    VkPhysicalDeviceMemoryProperties m0{};
    memprops(pd, &m0);
    for (uint32_t i = 0; i < m0.memoryTypeCount; ++i) d->mt_flags.push_back(m0.memoryTypes[i].propertyFlags);
    for (int g = 0; g < d->n; ++g) {
      if (g) {
        d->dev[g] = info.shadows[g - 1];
        d->pd[g] = shadow_pd[g - 1];
        d->qf_map[g] = std::move(shadow_qf[g - 1]);
        d->acquire_queue[g] = acquire_queues[g - 1];
        VkPhysicalDeviceMemoryProperties mg{};
        memprops(d->pd[g], &mg);
        for (uint32_t i = 0; i < mg.memoryTypeCount; ++i) d->mt_flags_g[g].push_back(mg.memoryTypes[i].propertyFlags);
        // GPU0 memory type -> member type with the same host/device properties.
        constexpr VkMemoryPropertyFlags kMask = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < m0.memoryTypeCount; ++i) {
          VkMemoryPropertyFlags want = m0.memoryTypes[i].propertyFlags & kMask;
          uint32_t best = UINT32_MAX;
          for (uint32_t k = 0; k < mg.memoryTypeCount && best == UINT32_MAX; ++k)
            if ((mg.memoryTypes[k].propertyFlags & kMask) == want) best = k;
          for (uint32_t k = 0; k < mg.memoryTypeCount && best == UINT32_MAX; ++k)
            if ((mg.memoryTypes[k].propertyFlags & want) == want) best = k;
          d->mt_map[g].push_back(best);
        }
      }
      vyrvk::load_fns(d->fn[g], gdpa, d->dev[g]);
      // Dispatchable objects must come from the loader's entry points, which
      // stamp the dispatch key into them; the driver's own entry points do not.
      d->fn[g].vkAllocateCommandBuffers = real<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
      d->fn[g].vkGetDeviceQueue = real<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
      d->fn[g].vkGetDeviceQueue2 = real<PFN_vkGetDeviceQueue2>("vkGetDeviceQueue2");
    }
    if (!vyrvk::register_dev(d)) return VK_ERROR_INITIALIZATION_FAILED;
  }
  vlog("vkCreateDevice on %s: application device on GPU0, %zu shadow device(s) on the other GPU(s); %s",
       kVirtualName, info.shadows.size(),
       info.mirror ? "stage 2 (VYR_MODE=broadcast): every object mirrored, every submission runs on all GPUs"
                   : "stage 1: all work executes on GPU0");
  auto& s = st();
  std::lock_guard lk(s.mu);
  s.devices[*dev] = std::move(info);
  pending.committed = true;
  return VK_SUCCESS;
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkDestroyDevice(VkDevice dev, const VkAllocationCallbacks* alloc) {
  std::vector<VkDevice> shadows;
  vyrvk::Dev* mirror = nullptr;
  {
    auto& s = st();
    std::lock_guard lk(s.mu);
    auto it = s.devices.find(dev);
    if (it != s.devices.end()) {
      shadows = std::move(it->second.shadows);
      mirror = it->second.mirror;
      s.devices.erase(it);
    }
  }
  if (mirror) {
    vyrvk::unregister_dev(mirror);
    delete mirror;
  }
  auto gdpa = real<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
  for (auto sd : shadows) {
    auto wait = reinterpret_cast<PFN_vkDeviceWaitIdle>(gdpa(sd, "vkDeviceWaitIdle"));
    auto destroy = reinterpret_cast<PFN_vkDestroyDevice>(gdpa(sd, "vkDestroyDevice"));
    if (wait && wait(sd) != VK_SUCCESS) vlog("device wait failed during member teardown");
    if (destroy) destroy(sd, alloc);
  }
  real<PFN_vkDestroyDevice>("vkDestroyDevice")(dev, alloc);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Vyr_vkGetDeviceProcAddr(VkDevice dev, const char* name);

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Vyr_vkGetInstanceProcAddr(VkInstance inst, const char* name) {
  static const std::pair<const char*, PFN_vkVoidFunction> kOwn[] = {
      {"vkGetInstanceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetInstanceProcAddr)},
      {"vkGetDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetDeviceProcAddr)},
      {"vkDestroyInstance", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkDestroyInstance)},
      {"vkEnumeratePhysicalDevices", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkEnumeratePhysicalDevices)},
      {"vkEnumeratePhysicalDeviceGroups", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkEnumeratePhysicalDeviceGroups)},
      {"vkEnumeratePhysicalDeviceGroupsKHR", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkEnumeratePhysicalDeviceGroups)},
      {"vkGetPhysicalDeviceProperties", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceProperties)},
      {"vkGetPhysicalDeviceProperties2", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceProperties2)},
      {"vkGetPhysicalDeviceProperties2KHR", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceProperties2)},
      {"vkGetPhysicalDeviceFeatures", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceFeatures)},
      {"vkGetPhysicalDeviceFeatures2", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceFeatures2)},
      {"vkGetPhysicalDeviceFeatures2KHR", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceFeatures2)},
      {"vkEnumerateDeviceExtensionProperties",
       reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkEnumerateDeviceExtensionProperties)},
      {"vkCreateDevice", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkCreateDevice)},
      {"vkDestroyDevice", reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkDestroyDevice)},
      {"vkGetPhysicalDeviceMemoryProperties",
       reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceMemoryProperties)},
      {"vkGetPhysicalDeviceMemoryProperties2",
       reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceMemoryProperties2)},
      {"vkGetPhysicalDeviceMemoryProperties2KHR",
       reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetPhysicalDeviceMemoryProperties2)},
  };
  PFN_vkVoidFunction r = real<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr")(inst, name);
  if (!r || !name) return r;
  for (auto& [n, f] : kOwn)
    if (strcmp(name, n) == 0) return f;
  if (mirror_mode()) {
    if (PFN_vkVoidFunction w = vyrvk::wrapped_fn(name, nullptr)) return w;
  }
  return r;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Vyr_vkGetDeviceProcAddr(VkDevice dev, const char* name) {
  PFN_vkVoidFunction f = real<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr")(dev, name);
  if (!f || !name) return f;
  if (strcmp(name, "vkGetDeviceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkGetDeviceProcAddr);
  if (strcmp(name, "vkDestroyDevice") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&Vyr_vkDestroyDevice);
  if (mirror_mode() && (vyrvk::dev_of(dev) || strcmp(name, "vkGetDeviceQueue") == 0 ||
                        strcmp(name, "vkGetDeviceQueue2") == 0 || strcmp(name, "vkAllocateCommandBuffers") == 0)) {
    if (PFN_vkVoidFunction w = vyrvk::wrapped_fn(name, nullptr)) return w;
  }
  return f;
}

// Marker export (see gen_vk_exports.py); returns the shim stage.
int VyrGPU_VulkanShim() { return 1; }

}  // extern "C"

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID) {
  if (reason != DLL_PROCESS_ATTACH) return TRUE;
  wchar_t exe[MAX_PATH], sys[MAX_PATH];
  GetModuleFileNameW(nullptr, exe, MAX_PATH);
  g_exe_dir = exe;
  g_exe_dir = g_exe_dir.substr(0, g_exe_dir.find_last_of(L"\\/") + 1);
  GetSystemDirectoryW(sys, MAX_PATH);
  g_real = LoadLibraryExW((std::wstring(sys) + L"\\vulkan-1.dll").c_str(), nullptr, 0);
  if (!g_real) return FALSE;
  int missing = 0;
  for (size_t i = 0; i < sizeof(kTrampNames) / sizeof(kTrampNames[0]); ++i) {
    vyr_vk_tramp_table[i] = reinterpret_cast<void*>(GetProcAddress(g_real, kTrampNames[i]));
    missing += !vyr_vk_tramp_table[i];
  }
  for (int i = 0; i < vyrvk::kCommands; ++i)
    vyrvk::g_exports[i] = real<PFN_vkVoidFunction>(vyrvk::kCommandNames[i]);
  vlog("Vulkan shim loaded into %ls (pid %lu)%s", exe, GetCurrentProcessId(),
       missing ? ", some loader exports missing" : "");
  return TRUE;
}
