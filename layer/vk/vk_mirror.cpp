// VyrGPU Vulkan shim - object mirroring (stage 2): generated wrappers plus the
// commands whose semantics need hand-written code: queues, submission and
// host synchronisation, mapped memory, memory requirements, swapchains and
// descriptor update templates.
#include "vk_mirror.h"
#include "vk_wait.h"

#include <algorithm>
#include <cstdarg>
#include <string>

extern HMODULE g_vk_real;  // System32 vulkan-1.dll (vyr_vk.cpp)

namespace vyrvk {

void* g_fallback[kCommands];  // loader entry points, used for devices that are not virtual

const char* const kCommandNames[kCommands] = {
#include "vk_mirror_names.inc"
};

// ---------------------------------------------------------------------------
namespace {
std::atomic<int> g_ndev{0};
struct DevSlot {
  std::atomic<const void*> key{nullptr};
  std::atomic<Dev*> dev{nullptr};
};
DevSlot g_devs[16];
thread_local Arena t_arena;
thread_local int t_depth = 0;
}  // namespace

Dev* dev_of(const void* h) {
  if (!h) return nullptr;
  const void* key = *static_cast<const void* const*>(h);
  for (auto& s : g_devs)
    if (s.key.load(std::memory_order_acquire) == key) return s.dev.load(std::memory_order_acquire);
  return nullptr;
}
void register_dev(Dev* d) {
  const void* key = *reinterpret_cast<const void* const*>(d->dev[0]);
  for (auto& s : g_devs) {
    const void* expected = nullptr;
    if (s.key.load() == nullptr) {
      s.dev.store(d, std::memory_order_release);
      if (s.key.compare_exchange_strong(expected, key)) return;
    }
  }
  vlog("too many virtual devices: mirroring disabled for this one");
}
void unregister_dev(Dev* d) {
  for (auto& s : g_devs)
    if (s.dev.load() == d) {
      s.key.store(nullptr);
      s.dev.store(nullptr);
    }
}
Arena& arena() { return t_arena; }
ArenaScope::ArenaScope() { ++t_depth; }
ArenaScope::~ArenaScope() {
  if (--t_depth == 0) t_arena.reset();
}

// Loader entry point of a command, for handles of a device that is not virtual.
void* fallback(const char* name) {
  for (int i = 0; i < kCommands; ++i)
    if (strcmp(kCommandNames[i], name) == 0) return g_fallback[i];
  return nullptr;
}
#define FB(name) reinterpret_cast<PFN_##name>(::vyrvk::fallback(#name))
}  // namespace vyrvk

namespace vyrvk {
#include "vk_mirror.inc"

const void* Ctx::chain(const void* p) {
  if (!p) return nullptr;
  auto* s = static_cast<const VkBaseInStructure*>(p);
  for (auto& e : kChain)
    if (e.stype == s->sType) {
      void* o = a->get(e.size);
      memcpy(o, s, e.size);
      e.xe(*this, o);  // translates members and, recursively, the rest of the chain
      return o;
    }
  static std::atomic<int> warned{0};
  if (warned++ < 8) vlog("pNext struct sType %d unknown to the mirror: dropped on the other GPUs", int(s->sType));
  return chain(s->pNext);
}

// ---------------------------------------------------------------------------
// Hand-written struct translation.
void custom_VkWriteDescriptorSet(Ctx& c, VkWriteDescriptorSet& w) {
  const uint32_t n = w.descriptorCount;
  switch (w.descriptorType) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
    case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
    case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM: {
      if (!w.pImageInfo) break;
      auto* o = c.alloc<VkDescriptorImageInfo>(n);
      const bool sampler = w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                           w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      const bool view = w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER;
      for (uint32_t i = 0; i < n; ++i) {
        o[i] = w.pImageInfo[i];
        o[i].sampler = sampler ? c.h(o[i].sampler) : VK_NULL_HANDLE;
        o[i].imageView = view ? c.h(o[i].imageView) : VK_NULL_HANDLE;
      }
      w.pImageInfo = o;
      break;
    }
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      if (!w.pBufferInfo) break;
      auto* o = c.alloc<VkDescriptorBufferInfo>(n);
      for (uint32_t i = 0; i < n; ++i) {
        o[i] = w.pBufferInfo[i];
        o[i].buffer = c.h(o[i].buffer);
      }
      w.pBufferInfo = o;
      break;
    }
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      w.pTexelBufferView = c.harr(w.pTexelBufferView, n);
      break;
    default:  // inline uniform blocks: data only, carried in pNext
      break;
  }
  w.dstSet = c.h(w.dstSet);
}

void custom_VkPipelineCacheCreateInfo(Ctx& c, VkPipelineCacheCreateInfo& ci) {
  (void)c;
  // Cache data is specific to the GPU that produced it.
  ci.initialDataSize = 0;
  ci.pInitialData = nullptr;
}

namespace {
struct MemInfo {
  VkDeviceSize size;
  uint32_t type;
};
std::mutex g_meminfo_mu;
std::unordered_map<VkDeviceMemory, MemInfo> g_meminfo;
}  // namespace

void after_create(Dev* d, const char* cmd, VkDevice, const void* ci, uint64_t h0) {
  if (strcmp(cmd, "vkAllocateMemory") == 0 && ci && h0) {
    auto* ai = static_cast<const VkMemoryAllocateInfo*>(ci);
    std::lock_guard lk(g_meminfo_mu);
    g_meminfo[reinterpret_cast<VkDeviceMemory>(h0)] = {ai->allocationSize, ai->memoryTypeIndex};
  }
  (void)d;
}

// ---------------------------------------------------------------------------
// Host-visible memory: the application writes through GPU0's mapping; the
// twins are mapped too and receive a copy before every submission (coherent
// types) or on vkFlushMappedMemoryRanges (non-coherent types).
bool verify_enabled() {
  static int v = [] {
    char b[8] = {};
    if (GetEnvironmentVariableA("VYR_VK_VERIFY", b, sizeof(b)) && b[0] == '1') return 1;
    wchar_t exe[MAX_PATH], val[8] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring ini(exe);
    ini = ini.substr(0, ini.find_last_of(L"\\/") + 1) + L"vyrgpu.ini";
    GetPrivateProfileStringW(L"vyrgpu", L"VYR_VK_VERIFY", L"", val, 8, ini.c_str());
    return val[0] == L'1' ? 1 : 0;
  }();
  return v != 0;
}

static void copy_to_twins(Dev* d, MappedRange& m, VkDeviceSize off, VkDeviceSize size) {
  if (off >= m.size) return;
  size = std::min(size, m.size - off);
  for (int g = 1; g < d->n; ++g)
    if (m.pg[g]) memcpy(static_cast<char*>(m.pg[g]) + off, static_cast<char*>(m.p0) + off, size_t(size));
}

static void flush_twin(Dev* d, int g, VkDeviceMemory mem0, VkDeviceSize off, VkDeviceSize size) {
  Ctx c{d, g, &arena()};
  VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, c.h(mem0), off, size};
  d->fn[g].vkFlushMappedMemoryRanges(d->dev[g], 1, &r);
}

void sync_mapped(Dev* d) {
  std::lock_guard lk(d->mem_mu);
  for (auto& [mem, m] : d->mapped) {
    if (!m.coherent) continue;
    copy_to_twins(d, m, 0, m.size);
    for (int g = 1; g < d->n; ++g)
      if (m.pg[g]) flush_twin(d, g, mem, m.offset, VK_WHOLE_SIZE);  // twin type may not be coherent
  }
}

static VkResult map_twins(Dev* d, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize size, void* p0) {
  MemInfo mi{0, 0};
  {
    std::lock_guard lk(g_meminfo_mu);
    auto it = g_meminfo.find(mem);
    if (it != g_meminfo.end()) mi = it->second;
  }
  MappedRange m{};
  m.mem0 = mem;
  m.p0 = p0;
  m.offset = offset;
  m.size = size == VK_WHOLE_SIZE ? (mi.size > offset ? mi.size - offset : 0) : size;
  m.coherent = mi.type < d->mt_flags.size() && (d->mt_flags[mi.type] & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkDeviceMemory tw = c.h(mem);
    if (!tw || d->fn[g].vkMapMemory(d->dev[g], tw, offset, size, 0, &m.pg[g]) != VK_SUCCESS) m.pg[g] = nullptr;
  }
  if (verify_enabled() && m.size) {
    // Read-back check: after the application's fence wait both GPUs have
    // finished, so GPU0's bytes and each twin's bytes must be identical.
    for (int g = 1; g < d->n; ++g) {
      if (!m.pg[g]) continue;
      size_t first = SIZE_MAX, diff = 0;
      auto* a = static_cast<const uint8_t*>(m.p0);
      auto* b = static_cast<const uint8_t*>(m.pg[g]);
      for (size_t i = 0; i < size_t(m.size); ++i)
        if (a[i] != b[i]) {
          if (first == SIZE_MAX) first = i;
          ++diff;
        }
      uint64_t h0 = 1469598103934665603ull, hg = h0;
      for (size_t i = 0; i < size_t(m.size); ++i) h0 = (h0 ^ a[i]) * 1099511628211ull, hg = (hg ^ b[i]) * 1099511628211ull;
      if (diff) vlog("VERIFY map: GPU0 vs GPU%d differ in %zu of %llu bytes (first at %zu); hash GPU0 %016llx GPU%d %016llx",
                     g, diff, (unsigned long long)m.size, first, (unsigned long long)h0, g, (unsigned long long)hg);
      else vlog("VERIFY map: GPU0 and GPU%d identical (%llu bytes, hash %016llx)", g, (unsigned long long)m.size,
                (unsigned long long)h0);
    }
  }
  std::lock_guard lk(d->mem_mu);
  d->mapped[mem] = m;
  return VK_SUCCESS;
}

static void unmap_twins(Dev* d, VkDeviceMemory mem, bool copy) {
  MappedRange m{};
  {
    std::lock_guard lk(d->mem_mu);
    auto it = d->mapped.find(mem);
    if (it == d->mapped.end()) return;
    m = it->second;
    d->mapped.erase(it);
  }
  if (copy) copy_to_twins(d, m, 0, m.size);
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    if (!m.pg[g]) continue;
    Ctx c{d, g, &arena()};
    if (copy) flush_twin(d, g, mem, m.offset, VK_WHOLE_SIZE);
    d->fn[g].vkUnmapMemory(d->dev[g], c.h(mem));
  }
}

// Memory requirements of the virtual device: valid for every GPU.
static void combine(Dev* d, int g, VkMemoryRequirements& r, const VkMemoryRequirements& rg) {
  r.size = std::max(r.size, rg.size);
  r.alignment = std::max(r.alignment, rg.alignment);
  uint32_t bits = 0;
  for (uint32_t i = 0; i < 32; ++i)
    if ((r.memoryTypeBits >> i & 1) && i < d->mt_map[g].size() && d->mt_map[g][i] != UINT32_MAX &&
        (rg.memoryTypeBits >> d->mt_map[g][i] & 1))
      bits |= 1u << i;
  if (!bits) vlog("memory requirements: no memory type valid on GPU0 and GPU%d", g);
  else r.memoryTypeBits = bits;
}

static void combine2(Dev* d, int g, VkMemoryRequirements2* r, const VkMemoryRequirements2& rg,
                     const VkMemoryDedicatedRequirements& dg) {
  combine(d, g, r->memoryRequirements, rg.memoryRequirements);
  for (auto* s = static_cast<VkBaseOutStructure*>(r->pNext); s; s = s->pNext)
    if (s->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
      auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(s);
      dr->prefersDedicatedAllocation |= dg.prefersDedicatedAllocation;
      dr->requiresDedicatedAllocation |= dg.requiresDedicatedAllocation;
    }
}

template <class Submit, class Fn, class Translate>
static VkResult submit_mirrored(Dev* d, Fn fn, Translate translate, VkQueue queue, uint32_t n,
                                const Submit* submits, VkFence fence) {
  if (d->mirror) sync_mapped(d);
  VkResult r = (d->fn[0].*fn)(queue, n, submits, fence);
  if (r != VK_SUCCESS || !d->mirror) return r;
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkQueue q = c.h(queue);
    VkFence f = c.h(fence);
    if (!q || (fence && !f)) {
      vlog("missing queue or fence on GPU%d after submission to GPU0", g);
      return VK_ERROR_DEVICE_LOST;
    }
    VkResult rg = (d->fn[g].*fn)(q, n, translate(c, submits, n), f);
    if (rg != VK_SUCCESS) {
      // GPU0 may already have modified resources. Retrying the same submit
      // as if nothing happened is unsafe, and its twin fence may never fire.
      vlog("submission failed on GPU%d after submission to GPU0: %d", g, rg);
      return VK_ERROR_DEVICE_LOST;
    }
  }
  return VK_SUCCESS;
}

// Translate once per call, outside the retry loop. A failed twin creation
// must never turn into a driver wait on a null handle.
template <class T>
static bool wait_handles(Dev* d, uint32_t count, const T* handles, const T** per_gpu) {
  per_gpu[0] = handles;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    per_gpu[g] = c.harr(handles, count);
    for (uint32_t i = 0; i < count; ++i)
      if (!per_gpu[g][i]) return false;
  }
  return true;
}

static VkResult wait_semaphores(Dev* d, PFN_vkWaitSemaphores VkFns::*fn, const VkSemaphoreWaitInfo* info,
                                uint64_t timeout) {
  WaitBudget budget{timeout};
  ArenaScope as;
  const VkSemaphore* handles[kMaxGpus];
  if (!wait_handles(d, info->semaphoreCount, info->pSemaphores, handles)) return VK_ERROR_DEVICE_LOST;
  bool all = !(info->flags & VK_SEMAPHORE_WAIT_ANY_BIT);
  return wait_mirrored(d->n, info->semaphoreCount, all, budget, [&](int g, uint32_t first, uint32_t n, uint64_t ns) {
    VkSemaphoreWaitInfo subset = *info;
    subset.semaphoreCount = n;
    subset.pSemaphores = handles[g] + first;
    subset.pValues = info->pValues + first;
    return (d->fn[g].*fn)(d->dev[g], &subset, ns);
  });
}

static VkResult semaphore_counter(Dev* d, PFN_vkGetSemaphoreCounterValue VkFns::*fn, VkSemaphore semaphore,
                                  uint64_t* value) {
  uint64_t common = UINT64_MAX;
  for (int g = 0; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkSemaphore handle = g ? c.h(semaphore) : semaphore;
    if (!handle) return VK_ERROR_DEVICE_LOST;
    uint64_t current;
    VkResult r = (d->fn[g].*fn)(d->dev[g], handle, &current);
    if (r != VK_SUCCESS) return r;
    common = std::min(common, current);
  }
  *value = common;
  return VK_SUCCESS;
}

static VkResult signal_semaphore(Dev* d, PFN_vkSignalSemaphore VkFns::*fn, const VkSemaphoreSignalInfo* info) {
  ArenaScope as;
  for (int g = 0; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    const auto* signal = g ? x_VkSemaphoreSignalInfo(c, info, 1) : info;
    if (!signal->semaphore) return VK_ERROR_DEVICE_LOST;
    VkResult r = (d->fn[g].*fn)(d->dev[g], signal);
    if (r != VK_SUCCESS) {
      if (!g) return r;
      vlog("timeline signal failed on GPU%d after signaling GPU0: %d", g, r);
      return VK_ERROR_DEVICE_LOST;
    }
  }
  return VK_SUCCESS;
}

}  // namespace vyrvk

using namespace vyrvk;

// ===========================================================================
// Custom wrappers
extern "C" {

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* q) {
  Dev* d = dev_of(device);
  auto loader = FB(vkGetDeviceQueue);
  loader(device, family, index, q);
  if (!d || !d->mirror || !*q) return;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    uint32_t fg = c.qf(family);
    VkQueue qg = VK_NULL_HANDLE;
    loader(d->dev[g], fg, std::min(index, d->qf_count[g][fg] - 1), &qg);
    if (qg) {
      d->dput(g, *q, qg);
      if (!d->any_queue[g]) d->any_queue[g] = qg;
    }
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* q) {
  Dev* d = dev_of(device);
  auto loader = FB(vkGetDeviceQueue2);
  loader(device, info, q);
  if (!d || !d->mirror || !*q) return;
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkDeviceQueueInfo2 i = *info;
    i.pNext = c.chain(i.pNext);
    i.queueFamilyIndex = c.qf(info->queueFamilyIndex);
    i.queueIndex = std::min(info->queueIndex, d->qf_count[g][i.queueFamilyIndex] - 1);
    VkQueue qg = VK_NULL_HANDLE;
    loader(d->dev[g], &i, &qg);
    if (qg) {
      d->dput(g, *q, qg);
      if (!d->any_queue[g]) d->any_queue[g] = qg;
    }
  }
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueueSubmit(VkQueue queue, uint32_t n, const VkSubmitInfo* s, VkFence fence) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueueSubmit)(queue, n, s, fence);
  return submit_mirrored(d, &VkFns::vkQueueSubmit, x_VkSubmitInfo, queue, n, s, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueueSubmit2(VkQueue queue, uint32_t n, const VkSubmitInfo2* s, VkFence fence) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueueSubmit2)(queue, n, s, fence);
  return submit_mirrored(d, &VkFns::vkQueueSubmit2, x_VkSubmitInfo2, queue, n, s, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueueSubmit2KHR(VkQueue queue, uint32_t n, const VkSubmitInfo2* s, VkFence fence) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueueSubmit2KHR)(queue, n, s, fence);
  return submit_mirrored(d, &VkFns::vkQueueSubmit2KHR, x_VkSubmitInfo2, queue, n, s, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkWaitForFences(VkDevice device, uint32_t n, const VkFence* f, VkBool32 all,
                                                   uint64_t timeout) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkWaitForFences)(device, n, f, all, timeout);
  WaitBudget budget{timeout};
  ArenaScope as;
  const VkFence* handles[kMaxGpus];
  if (!wait_handles(d, n, f, handles)) return VK_ERROR_DEVICE_LOST;
  return wait_mirrored(d->n, n, all != VK_FALSE, budget, [&](int g, uint32_t first, uint32_t count, uint64_t ns) {
    return d->fn[g].vkWaitForFences(d->dev[g], count, handles[g] + first, all, ns);
  });
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkGetFenceStatus(VkDevice device, VkFence fence) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkGetFenceStatus)(device, fence);
  VkResult r = d->fn[0].vkGetFenceStatus(device, fence);
  if (r != VK_SUCCESS || !d->mirror) return r;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkFence twin = c.h(fence);
    if (!twin) return VK_ERROR_DEVICE_LOST;
    VkResult rg = d->fn[g].vkGetFenceStatus(d->dev[g], twin);
    if (rg != VK_SUCCESS) return rg;
  }
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkWaitSemaphores)(device, info, timeout);
  return wait_semaphores(d, &VkFns::vkWaitSemaphores, info, timeout);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkWaitSemaphoresKHR(VkDevice device, const VkSemaphoreWaitInfo* info,
                                                       uint64_t timeout) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkWaitSemaphoresKHR)(device, info, timeout);
  return wait_semaphores(d, &VkFns::vkWaitSemaphoresKHR, info, timeout);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkGetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore, uint64_t* value) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkGetSemaphoreCounterValue)(device, semaphore, value);
  return semaphore_counter(d, &VkFns::vkGetSemaphoreCounterValue, semaphore, value);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkGetSemaphoreCounterValueKHR(VkDevice device, VkSemaphore semaphore,
                                                                 uint64_t* value) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkGetSemaphoreCounterValueKHR)(device, semaphore, value);
  return semaphore_counter(d, &VkFns::vkGetSemaphoreCounterValueKHR, semaphore, value);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkSignalSemaphore(VkDevice device, const VkSemaphoreSignalInfo* info) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkSignalSemaphore)(device, info);
  return signal_semaphore(d, &VkFns::vkSignalSemaphore, info);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkSignalSemaphoreKHR(VkDevice device, const VkSemaphoreSignalInfo* info) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkSignalSemaphoreKHR)(device, info);
  return signal_semaphore(d, &VkFns::vkSignalSemaphoreKHR, info);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkMapMemory(VkDevice device, VkDeviceMemory mem, VkDeviceSize off, VkDeviceSize size,
                                               VkMemoryMapFlags flags, void** pp) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkMapMemory)(device, mem, off, size,
                                                                                            flags, pp);
  VkResult r = d->fn[0].vkMapMemory(device, mem, off, size, flags, pp);
  if (r != VK_SUCCESS || !d->mirror) return r;
  map_twins(d, mem, off, size, *pp);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkMapMemory2(VkDevice device, const VkMemoryMapInfo* info, void** pp) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkMapMemory2)(device, info, pp);
  VkResult r = d->fn[0].vkMapMemory2(device, info, pp);
  if (r != VK_SUCCESS || !d->mirror) return r;
  map_twins(d, info->memory, info->offset, info->size, *pp);
  return r;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkUnmapMemory(VkDevice device, VkDeviceMemory mem) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkUnmapMemory)(device, mem);
  if (d->mirror) unmap_twins(d, mem, true);
  d->fn[0].vkUnmapMemory(device, mem);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkUnmapMemory2(VkDevice device, const VkMemoryUnmapInfo* info) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkUnmapMemory2)(device, info);
  if (d->mirror) unmap_twins(d, info->memory, true);
  return d->fn[0].vkUnmapMemory2(device, info);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkFlushMappedMemoryRanges(VkDevice device, uint32_t n,
                                                             const VkMappedMemoryRange* r) {
  Dev* d = dev_of(device);
  if (!d)
    return FB(vkFlushMappedMemoryRanges)(
        device, n, r);
  VkResult res = d->fn[0].vkFlushMappedMemoryRanges(device, n, r);
  if (res != VK_SUCCESS || !d->mirror) return res;
  std::lock_guard lk(d->mem_mu);
  for (uint32_t i = 0; i < n; ++i) {
    auto it = d->mapped.find(r[i].memory);
    if (it == d->mapped.end()) continue;
    MappedRange& m = it->second;
    VkDeviceSize off = r[i].offset >= m.offset ? r[i].offset - m.offset : 0;
    copy_to_twins(d, m, off, r[i].size == VK_WHOLE_SIZE ? m.size : r[i].size);
    for (int g = 1; g < d->n; ++g)
      if (m.pg[g]) flush_twin(d, g, r[i].memory, r[i].offset, r[i].size);
  }
  return res;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkFreeMemory(VkDevice device, VkDeviceMemory mem, const VkAllocationCallbacks* a) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkFreeMemory)(device, mem, a);
  if (d->mirror && mem) {
    unmap_twins(d, mem, false);
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      VkDeviceMemory tw = c.h(mem);
      if (tw) d->fn[g].vkFreeMemory(d->dev[g], tw, a);
    }
    d->erase(HT_VkDeviceMemory, reinterpret_cast<uint64_t>(mem));
  }
  {
    std::lock_guard lk(g_meminfo_mu);
    g_meminfo.erase(mem);
  }
  d->fn[0].vkFreeMemory(device, mem, a);
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetBufferMemoryRequirements(VkDevice device, VkBuffer b, VkMemoryRequirements* r) {
  Dev* d = dev_of(device);
  if (!d)
    return FB(vkGetBufferMemoryRequirements)(device, b, r);
  d->fn[0].vkGetBufferMemoryRequirements(device, b, r);
  if (!d->mirror) return;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkMemoryRequirements rg{};
    d->fn[g].vkGetBufferMemoryRequirements(d->dev[g], c.h(b), &rg);
    combine(d, g, *r, rg);
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetImageMemoryRequirements(VkDevice device, VkImage i, VkMemoryRequirements* r) {
  Dev* d = dev_of(device);
  if (!d)
    return FB(vkGetImageMemoryRequirements)(device, i, r);
  d->fn[0].vkGetImageMemoryRequirements(device, i, r);
  if (!d->mirror) return;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkMemoryRequirements rg{};
    d->fn[g].vkGetImageMemoryRequirements(d->dev[g], c.h(i), &rg);
    combine(d, g, *r, rg);
  }
}

#define VYR_REQ2(NAME, INFO_T, XFN)                                                                         \
  VKAPI_ATTR void VKAPI_CALL Vyr_##NAME(VkDevice device, const INFO_T* info, VkMemoryRequirements2* r) {    \
    Dev* d = dev_of(device);                                                                                \
    if (!d) return reinterpret_cast<PFN_##NAME>(GetProcAddress(g_vk_real, #NAME))(device, info, r);        \
    d->fn[0].NAME(device, info, r);                                                                         \
    if (!d->mirror) return;                                                                                 \
    ArenaScope as;                                                                                          \
    for (int g = 1; g < d->n; ++g) {                                                                        \
      Ctx c{d, g, &arena()};                                                                                \
      VkMemoryDedicatedRequirements dg{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};                    \
      VkMemoryRequirements2 rg{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dg};                               \
      d->fn[g].NAME(d->dev[g], XFN(c, info, 1), &rg);                                                       \
      combine2(d, g, r, rg, dg);                                                                            \
    }                                                                                                       \
  }
VYR_REQ2(vkGetBufferMemoryRequirements2, VkBufferMemoryRequirementsInfo2, x_VkBufferMemoryRequirementsInfo2)
VYR_REQ2(vkGetImageMemoryRequirements2, VkImageMemoryRequirementsInfo2, x_VkImageMemoryRequirementsInfo2)
VYR_REQ2(vkGetDeviceBufferMemoryRequirements, VkDeviceBufferMemoryRequirements, x_VkDeviceBufferMemoryRequirements)
VYR_REQ2(vkGetDeviceImageMemoryRequirements, VkDeviceImageMemoryRequirements, x_VkDeviceImageMemoryRequirements)
#undef VYR_REQ2

// --- swapchains: presented by GPU0; each other GPU renders into twin images ---
VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* ci,
                                                        const VkAllocationCallbacks* a, VkSwapchainKHR* sc) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkCreateSwapchainKHR)(device, ci, a, sc);
  VkResult r = d->fn[0].vkCreateSwapchainKHR(device, ci, a, sc);
  if (r == VK_SUCCESS && d->mirror) {
    std::lock_guard lk(d->sc_mu);
    VkSwapchainCreateInfoKHR c = *ci;
    c.pNext = nullptr;
    c.pQueueFamilyIndices = nullptr;
    c.queueFamilyIndexCount = 0;
    d->swapchains[*sc] = c;
  }
  return r;
}

static void destroy_swap_twins(Dev* d, VkSwapchainKHR sc) {
  std::vector<Dev::SwapTwin> tw;
  {
    std::lock_guard lk(d->sc_mu);
    auto it = d->swap_twins.find(sc);
    if (it != d->swap_twins.end()) {
      tw = std::move(it->second);
      d->swap_twins.erase(it);
    }
    d->swapchains.erase(sc);
  }
  for (auto& t : tw)
    for (int g = 1; g < d->n; ++g) {
      if (t.img[g]) d->fn[g].vkDestroyImage(d->dev[g], t.img[g], nullptr);
      if (t.mem[g]) d->fn[g].vkFreeMemory(d->dev[g], t.mem[g], nullptr);
    }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkDestroySwapchainKHR(VkDevice device, VkSwapchainKHR sc, const VkAllocationCallbacks* a) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkDestroySwapchainKHR)(device, sc, a);
  if (d->mirror && sc) {
    uint32_t n = 0;
    d->fn[0].vkGetSwapchainImagesKHR(device, sc, &n, nullptr);
    std::vector<VkImage> imgs(n);
    if (n) d->fn[0].vkGetSwapchainImagesKHR(device, sc, &n, imgs.data());
    for (auto i : imgs) d->erase(HT_VkImage, reinterpret_cast<uint64_t>(i));
    destroy_swap_twins(d, sc);
  }
  d->fn[0].vkDestroySwapchainKHR(device, sc, a);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR sc, uint32_t* n,
                                                           VkImage* images) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkGetSwapchainImagesKHR)(device, sc, n, images);
  VkResult r = d->fn[0].vkGetSwapchainImagesKHR(device, sc, n, images);
  if (r < 0 || !images || !d->mirror) return r;
  std::lock_guard lk(d->sc_mu);
  auto ci = d->swapchains.find(sc);
  if (ci == d->swapchains.end()) return r;
  auto& tw = d->swap_twins[sc];
  if (tw.size() >= *n) return r;
  for (uint32_t i = uint32_t(tw.size()); i < *n; ++i) {
    Dev::SwapTwin t{};
    for (int g = 1; g < d->n; ++g) {
      VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      if (ci->second.flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) ic.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      ic.imageType = VK_IMAGE_TYPE_2D;
      ic.format = ci->second.imageFormat;
      ic.extent = {ci->second.imageExtent.width, ci->second.imageExtent.height, 1};
      ic.mipLevels = 1;
      ic.arrayLayers = ci->second.imageArrayLayers;
      ic.samples = VK_SAMPLE_COUNT_1_BIT;
      ic.tiling = VK_IMAGE_TILING_OPTIMAL;
      ic.usage = ci->second.imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (d->fn[g].vkCreateImage(d->dev[g], &ic, nullptr, &t.img[g]) != VK_SUCCESS) continue;
      VkMemoryRequirements mr{};
      d->fn[g].vkGetImageMemoryRequirements(d->dev[g], t.img[g], &mr);
      uint32_t type = UINT32_MAX;
      for (uint32_t k = 0; k < 32 && type == UINT32_MAX; ++k)
        if ((mr.memoryTypeBits >> k & 1) && (d->mt_flags_g[g][k] & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) type = k;
      VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, type};
      if (type == UINT32_MAX || d->fn[g].vkAllocateMemory(d->dev[g], &ai, nullptr, &t.mem[g]) != VK_SUCCESS ||
          d->fn[g].vkBindImageMemory(d->dev[g], t.img[g], t.mem[g], 0) != VK_SUCCESS) {
        vlog("swapchain twin image on GPU%d failed", g);
        continue;
      }
      d->put(HT_VkImage, g, reinterpret_cast<uint64_t>(images[i]), reinterpret_cast<uint64_t>(t.img[g]));
    }
    tw.push_back(t);
  }
  vlog("swapchain: %u images, twin images created on the other GPU(s)", *n);
  return r;
}

// Signals the twins of the acquire semaphore/fence with an empty submission:
// the presentation engine signals only GPU0's objects.
static void signal_twins(Dev* d, VkSemaphore sem, VkFence fence) {
  if (!sem && !fence) return;
  for (int g = 1; g < d->n; ++g) {
    if (!d->any_queue[g]) continue;
    Ctx c{d, g, &arena()};
    VkSemaphore s = c.h(sem);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.signalSemaphoreCount = s ? 1 : 0;
    si.pSignalSemaphores = &s;
    d->fn[g].vkQueueSubmit(d->any_queue[g], 1, &si, c.h(fence));
  }
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAcquireNextImageKHR(VkDevice device, VkSwapchainKHR sc, uint64_t timeout,
                                                         VkSemaphore sem, VkFence fence, uint32_t* idx) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAcquireNextImageKHR)(device, sc, timeout, sem, fence, idx);
  VkResult r = d->fn[0].vkAcquireNextImageKHR(device, sc, timeout, sem, fence, idx);
  if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && d->mirror) signal_twins(d, sem, fence);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAcquireNextImage2KHR(VkDevice device, const VkAcquireNextImageInfoKHR* info,
                                                          uint32_t* idx) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAcquireNextImage2KHR)(device, info, idx);
  VkResult r = d->fn[0].vkAcquireNextImage2KHR(device, info, idx);
  if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && d->mirror) signal_twins(d, info->semaphore, info->fence);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueuePresentKHR)(queue, info);
  VkResult r = d->fn[0].vkQueuePresentKHR(queue, info);
  if (!d->mirror || !info->waitSemaphoreCount) return r;
  // Consume the twins of the wait semaphores so they can be signalled again.
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkQueue qg = c.h(queue);
    if (!qg) continue;
    uint32_t n = info->waitSemaphoreCount;
    auto* stages = c.alloc<VkPipelineStageFlags>(n);
    for (uint32_t i = 0; i < n; ++i) stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = n;
    si.pWaitSemaphores = c.harr(info->pWaitSemaphores, n);
    si.pWaitDstStageMask = stages;
    d->fn[g].vkQueueSubmit(qg, 1, &si, VK_NULL_HANDLE);
  }
  return r;
}

// --- descriptor update templates: raw data with handles at template offsets ---
VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateDescriptorUpdateTemplate(VkDevice device,
                                                                    const VkDescriptorUpdateTemplateCreateInfo* ci,
                                                                    const VkAllocationCallbacks* a,
                                                                    VkDescriptorUpdateTemplate* t) {
  Dev* d = dev_of(device);
  if (!d)
    return FB(vkCreateDescriptorUpdateTemplate)(device, ci, a, t);
  VkResult r = d->fn[0].vkCreateDescriptorUpdateTemplate(device, ci, a, t);
  if (r != VK_SUCCESS || !d->mirror) return r;
  std::vector<TemplateEntry> e;
  for (uint32_t i = 0; i < ci->descriptorUpdateEntryCount; ++i) {
    auto& x = ci->pDescriptorUpdateEntries[i];
    e.push_back({x.descriptorType, x.descriptorCount, x.offset, x.stride});
  }
  {
    std::lock_guard lk(d->mem_mu);
    d->templates[*t] = std::move(e);
  }
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkDescriptorUpdateTemplate tg = VK_NULL_HANDLE;
    if (d->fn[g].vkCreateDescriptorUpdateTemplate(d->dev[g], x_VkDescriptorUpdateTemplateCreateInfo(c, ci, 1), a, &tg) ==
        VK_SUCCESS)
      d->put(HT_VkDescriptorUpdateTemplate, g, reinterpret_cast<uint64_t>(*t), reinterpret_cast<uint64_t>(tg));
  }
  return r;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkDestroyDescriptorUpdateTemplate(VkDevice device, VkDescriptorUpdateTemplate t,
                                                                 const VkAllocationCallbacks* a) {
  Dev* d = dev_of(device);
  if (!d)
    return FB(vkDestroyDescriptorUpdateTemplate)(device, t, a);
  if (d->mirror && t) {
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      VkDescriptorUpdateTemplate tg = c.h(t);
      if (tg) d->fn[g].vkDestroyDescriptorUpdateTemplate(d->dev[g], tg, a);
    }
    d->erase(HT_VkDescriptorUpdateTemplate, reinterpret_cast<uint64_t>(t));
    std::lock_guard lk(d->mem_mu);
    d->templates.erase(t);
  }
  d->fn[0].vkDestroyDescriptorUpdateTemplate(device, t, a);
}

static const void* translate_template_data(Ctx& c, VkDescriptorUpdateTemplate t, const void* data) {
  std::vector<TemplateEntry> e;
  {
    std::lock_guard lk(c.d->mem_mu);
    auto it = c.d->templates.find(t);
    if (it == c.d->templates.end() || !data) return data;
    e = it->second;
  }
  size_t size = 0;
  for (auto& x : e) {
    size_t elem = sizeof(VkDescriptorImageInfo);
    if (x.type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) size = std::max(size, x.offset + x.count);
    else if (x.count) size = std::max(size, x.offset + x.stride * (x.count - 1) + elem);
  }
  auto* o = c.alloc<char>(size);
  memcpy(o, data, size);
  for (auto& x : e) {
    if (x.type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) continue;
    for (uint32_t i = 0; i < x.count; ++i) {
      char* p = o + x.offset + x.stride * i;
      switch (x.type) {
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
          auto* ii = reinterpret_cast<VkDescriptorImageInfo*>(p);
          bool smp = x.type == VK_DESCRIPTOR_TYPE_SAMPLER || x.type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          ii->sampler = smp ? c.h(ii->sampler) : VK_NULL_HANDLE;
          ii->imageView = x.type != VK_DESCRIPTOR_TYPE_SAMPLER ? c.h(ii->imageView) : VK_NULL_HANDLE;
          break;
        }
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
          auto* bi = reinterpret_cast<VkDescriptorBufferInfo*>(p);
          bi->buffer = c.h(bi->buffer);
          break;
        }
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
          auto* bv = reinterpret_cast<VkBufferView*>(p);
          *bv = c.h(*bv);
          break;
        }
        default:
          break;
      }
    }
  }
  return o;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkUpdateDescriptorSetWithTemplate(VkDevice device, VkDescriptorSet set,
                                                                 VkDescriptorUpdateTemplate t, const void* data) {
  Dev* d = dev_of(device);
  if (!d)
    return FB(vkUpdateDescriptorSetWithTemplate)(device, set, t, data);
  d->fn[0].vkUpdateDescriptorSetWithTemplate(device, set, t, data);
  if (!d->mirror) return;
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    d->fn[g].vkUpdateDescriptorSetWithTemplate(d->dev[g], c.h(set), c.h(t), translate_template_data(c, t, data));
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkCmdPushDescriptorSetWithTemplate(VkCommandBuffer cb, VkDescriptorUpdateTemplate t,
                                                                  VkPipelineLayout layout, uint32_t set,
                                                                  const void* data) {
  Dev* d = dev_of(cb);
  if (!d) return FB(vkCmdPushDescriptorSetWithTemplate)(cb, t, layout, set, data);
  d->fn[0].vkCmdPushDescriptorSetWithTemplate(cb, t, layout, set, data);
  if (!d->mirror) return;
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    d->fn[g].vkCmdPushDescriptorSetWithTemplate(c.h(cb), c.h(t), c.h(layout), set, translate_template_data(c, t, data));
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkCmdPushDescriptorSetWithTemplate2(VkCommandBuffer cb,
                                                                   const VkPushDescriptorSetWithTemplateInfo* info) {
  Dev* d = dev_of(cb);
  if (!d) return FB(vkCmdPushDescriptorSetWithTemplate2)(cb, info);
  d->fn[0].vkCmdPushDescriptorSetWithTemplate2(cb, info);
  if (!d->mirror) return;
  ArenaScope as;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkPushDescriptorSetWithTemplateInfo i = *info;
    i.pNext = c.chain(i.pNext);
    i.descriptorUpdateTemplate = c.h(info->descriptorUpdateTemplate);
    i.layout = c.h(info->layout);
    i.pData = translate_template_data(c, info->descriptorUpdateTemplate, info->pData);
    d->fn[g].vkCmdPushDescriptorSetWithTemplate2(c.h(cb), &i);
  }
}

}  // extern "C"

namespace vyrvk {
PFN_vkVoidFunction wrapped_fn(const char* name, int* index) {
  for (auto& w : kWrapped)
    if (strcmp(w.name, name) == 0) {
      if (index) *index = w.index;
      return w.fn;
    }
  return nullptr;
}
}  // namespace vyrvk
