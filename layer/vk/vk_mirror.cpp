// VyrGPU Vulkan shim - object mirroring (stage 2): generated wrappers plus the
// commands whose semantics need hand-written code: queues, submission and
// host synchronisation, mapped memory, memory requirements, swapchains and
// descriptor update templates.
#include "vk_mirror.h"
#include "vk_descriptors.h"
#include "vk_queues.h"
#include "vk_wait.h"

#include <algorithm>
#include <cstdarg>
#include <string>
#include <type_traits>

namespace vyrvk {

PFN_vkVoidFunction g_exports[kCommands]{};

const char* const kCommandNames[kCommands] = {
#include "vk_mirror_names.inc"
};

// ---------------------------------------------------------------------------
namespace {
std::mutex g_dev_writers;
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
bool register_dev(Dev* d) {
  // Slot selection, publication and removal must be serialized. Publishing
  // the pointer before racing a CAS on the key can overwrite another device.
  std::lock_guard lk(g_dev_writers);
  const void* key = *reinterpret_cast<const void* const*>(d->dev[0]);
  for (auto& s : g_devs) {
    if (s.key.load() == nullptr) {
      s.dev.store(d, std::memory_order_release);
      s.key.store(key, std::memory_order_release);
      return true;
    }
  }
  vlog("too many virtual devices for the mirror");
  return false;
}
void unregister_dev(Dev* d) {
  std::lock_guard lk(g_dev_writers);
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

// A loader export is always safe to reuse. For extension calls reached
// through the shim, resolve the command on the owning native device.
template <class Fn, class Handle, class... Args>
static auto native_call(int index, Handle h, Args... args) {
  if (index >= 0) {
    auto fn = reinterpret_cast<Fn>(g_exports[index] ? g_exports[index] : fallback(h, index));
    if (fn) return fn(h, args...);
  }
  vlog("native device dispatch failed for %s", index < 0 ? "unknown command" : kCommandNames[index]);
  if constexpr (!std::is_void_v<std::invoke_result_t<Fn, Handle, Args...>>) return VK_ERROR_DEVICE_LOST;
}

template <class Fn>
static auto loader_entry(const char* name) {
  int index = -1;
  wrapped_fn(name, &index);
  return [index](auto h, auto... args) { return native_call<Fn>(index, h, args...); };
}
#define FB(name) ::vyrvk::loader_entry<PFN_##name>(#name)
}  // namespace vyrvk

namespace vyrvk {
template <class Info, class Handle, class Create, class Destroy, class Translate>
static VkResult create_group(Dev* d, const Info* ci, const VkAllocationCallbacks* allocator, Handle* out,
                             Create create, Destroy destroy, Translate translate);
static const void* translate_template_data(Ctx& c, VkDescriptorUpdateTemplate t, const void* data);

template <class Info>
static bool is_derivative(const Info& info) {
  for (auto* s = static_cast<const VkBaseInStructure*>(info.pNext); s; s = s->pNext) {
    if (s->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO)
      return (reinterpret_cast<const VkPipelineCreateFlags2CreateInfo*>(s)->flags &
              VK_PIPELINE_CREATE_2_DERIVATIVE_BIT) != 0;
  }
  return (info.flags & VK_PIPELINE_CREATE_DERIVATIVE_BIT) != 0;
}

static void custom_VkDescriptorUpdateTemplateCreateInfo(Ctx& c, VkDescriptorUpdateTemplateCreateInfo& ci) {
  const bool set = ci.templateType == VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
  ci.descriptorSetLayout = set ? c.h(ci.descriptorSetLayout) : VK_NULL_HANDLE;
  ci.pipelineLayout = set ? VK_NULL_HANDLE : c.h(ci.pipelineLayout);
}

static void custom_VkPushDescriptorSetWithTemplateInfo(Ctx& c, VkPushDescriptorSetWithTemplateInfo& info) {
  info.pData = translate_template_data(c, info.descriptorUpdateTemplate, info.pData);
  info.descriptorUpdateTemplate = c.h(info.descriptorUpdateTemplate);
  info.layout = c.h(info.layout);
}

#include "vk_mirror.inc"

void Ctx::sharing(VkSharingMode& mode, uint32_t& count, const uint32_t*& families) {
  if (mode == VK_SHARING_MODE_CONCURRENT)
    translate_sharing(d->qf_map[g], mode, count, families, alloc<uint32_t>(count));
}

const void* Ctx::chain(const void* p) {
  if (!p) return nullptr;
  auto* s = static_cast<const VkBaseInStructure*>(p);
  // Feedback points to caller-owned output and must describe the primary.
  if (s->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) return chain(s->pNext);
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

// ---------------------------------------------------------------------------
// Read each descriptor from the original application bytes. Consecutive
// entries can overlap, and a zero stride can reuse one handle many times.
template <class T>
static void copy_descriptor(Ctx& c, char* dst, const char* src) {
  T handle;
  memcpy(&handle, src, sizeof(handle));
  handle = c.h(handle);
  memcpy(dst, &handle, sizeof(handle));
}

static const void* translate_template_data(Ctx& c, VkDescriptorUpdateTemplate t, const void* data) {
  std::shared_ptr<const TemplateLayout> layout;
  {
    std::lock_guard lk(c.d->mem_mu);
    auto it = c.d->templates.find(t);
    if (it == c.d->templates.end() || !data) return nullptr;
    layout = it->second;
  }
  auto* out = c.alloc<char>(layout->bytes);
  for (size_t i = 0; i < layout->entries.size(); ++i) {
    const auto& entry = layout->entries[i];
    const auto& source = layout->sources[i];
    const auto* start = static_cast<const char*>(data) + source.offset;
    if (entry.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      memcpy(out + entry.offset, start, entry.descriptorCount);
      continue;
    }
    for (uint32_t j = 0; j < entry.descriptorCount; ++j) {
      const auto* src = start + j * source.stride;
      auto* dst = out + entry.offset + j * entry.stride;
      switch (entry.descriptorType) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
          copy_descriptor<VkBufferView>(c, dst, src);
          break;
        case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
          copy_descriptor<VkAccelerationStructureKHR>(c, dst, src);
          break;
        case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_NV:
          copy_descriptor<VkAccelerationStructureNV>(c, dst, src);
          break;
        case VK_DESCRIPTOR_TYPE_TENSOR_ARM:
          copy_descriptor<VkTensorViewARM>(c, dst, src);
          break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
          VkDescriptorBufferInfo info;
          memcpy(&info, src, sizeof(info));
          info.buffer = c.h(info.buffer);
          memcpy(dst, &info, sizeof(info));
          break;
        }
        default: {  // Image descriptors accepted by descriptor_size().
          VkDescriptorImageInfo info;
          memcpy(&info, src, sizeof(info));
          const auto type = entry.descriptorType;
          const bool sampler = type == VK_DESCRIPTOR_TYPE_SAMPLER || type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          info.sampler = sampler ? c.h(info.sampler) : VK_NULL_HANDLE;
          info.imageView = type == VK_DESCRIPTOR_TYPE_SAMPLER ? VK_NULL_HANDLE : c.h(info.imageView);
          memcpy(dst, &info, sizeof(info));
          break;
        }
      }
    }
  }
  return out;
}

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

static void copy_to_twins(Dev* d, const MappedRange& m, VkDeviceSize off, VkDeviceSize size) {
  if (off >= m.size) return;
  size = std::min(size, m.size - off);
  for (int g = 1; g < d->n; ++g)
    if (m.pg[g]) memcpy(static_cast<char*>(m.pg[g]) + off, static_cast<char*>(m.pg[0]) + off, size_t(size));
}

static void verify_range(Dev* d, const MappedRange& m, size_t off, size_t size, const char* operation) {
  if (!verify_enabled()) return;
  const auto* a = static_cast<const uint8_t*>(m.pg[0]) + off;
  for (int g = 1; g < d->n; ++g) {
    const auto* b = static_cast<const uint8_t*>(m.pg[g]) + off;
    size_t first = SIZE_MAX, diff = 0;
    uint64_t h0 = 1469598103934665603ull, hg = h0;
    for (size_t i = 0; i < size; ++i) {
      if (a[i] != b[i]) {
        if (!diff) first = i;
        ++diff;
      }
      h0 = (h0 ^ a[i]) * 1099511628211ull;
      hg = (hg ^ b[i]) * 1099511628211ull;
    }
    if (diff)
      vlog("VERIFY %s: GPU0 vs GPU%d differ in %zu of %zu bytes (first at %zu); hash GPU0 %016llx GPU%d %016llx",
           operation, g, diff, size, first, (unsigned long long)h0, g, (unsigned long long)hg);
    else
      vlog("VERIFY %s: GPU0 and GPU%d identical (%zu bytes, hash %016llx)", operation, g, size,
           (unsigned long long)h0);
  }
}

static void sync_mapped(Dev* d) {
  // A coherent primary type is only paired with coherent types. Flushing
  // an arbitrary partial map would also violate nonCoherentAtomSize rules.
  std::lock_guard lk(d->mem_mu);
  for (auto& [mem, m] : d->mapped)
    if (m.coherent) copy_to_twins(d, m, 0, m.size);
}

static VkResult map_twins(Dev* d, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize size, void** pp) {
  MappedRange m{};
  m.memory[0] = mem;
  m.pg[0] = *pp;
  m.offset = offset;
  auto& handles = m.memory;
  int mapped = 1;
  auto rollback = [&](VkResult result) {
    for (int g = mapped - 1; g >= 0; --g) d->fn[g].vkUnmapMemory(d->dev[g], handles[g]);
    *pp = nullptr;
    return result;
  };
  Dev::Allocation allocation{};
  {
    std::lock_guard lk(d->mem_mu);
    auto it = d->allocations.find(mem);
    if (it != d->allocations.end()) allocation = it->second;
  }
  if (offset >= allocation.size) return rollback(VK_ERROR_MEMORY_MAP_FAILED);
  m.size = size == VK_WHOLE_SIZE ? allocation.size - offset : size;
  if (!m.size || m.size > allocation.size - offset) return rollback(VK_ERROR_MEMORY_MAP_FAILED);
  m.coherent = allocation.coherent;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    handles[g] = c.h(mem);
    if (!handles[g]) return rollback(VK_ERROR_MEMORY_MAP_FAILED);
    VkResult r = d->fn[g].vkMapMemory(d->dev[g], handles[g], offset, size, 0, &m.pg[g]);
    if (r != VK_SUCCESS) return rollback(r);
    ++mapped;
  }
  try {
    std::lock_guard lk(d->mem_mu);
    d->mapped.emplace(mem, m);
  } catch (const std::bad_alloc&) {
    return rollback(VK_ERROR_OUT_OF_HOST_MEMORY);
  }
  // Mapping non-coherent memory does not make device writes visible.
  // Compare those bytes only after a successful explicit invalidation.
  if (m.coherent) verify_range(d, m, 0, size_t(m.size), "map");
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
  if (copy && m.coherent) copy_to_twins(d, m, 0, m.size);
  for (int g = 1; g < d->n; ++g) {
    if (m.pg[g]) d->fn[g].vkUnmapMemory(d->dev[g], m.memory[g]);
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
  r.memoryTypeBits = bits;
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

// Never expose an incomplete group. A successful creation can immediately
// be followed by a bind, a submission or an infinite wait.
template <class Info, class Handle, class Create, class Destroy, class Translate>
static VkResult create_group(Dev* d, const Info* ci, const VkAllocationCallbacks* allocator, Handle* out,
                             Create create, Destroy destroy, Translate translate) {
  ArenaScope as;
  Handle handles[kMaxGpus]{};
  int created = 0;
  VkResult result = VK_SUCCESS;
  try {
    const Info* member_info = ci;
    std::shared_ptr<TemplateLayout> layout;
    VkDescriptorUpdateTemplateCreateInfo compact{};
    if constexpr (std::is_same_v<Handle, VkDescriptorUpdateTemplate>) {
      layout = std::make_shared<TemplateLayout>();
      for (uint32_t i = 0; i < ci->descriptorUpdateEntryCount; ++i) {
        if (!layout->append(ci->pDescriptorUpdateEntries[i])) {
          *out = VK_NULL_HANDLE;
          return VK_ERROR_FEATURE_NOT_PRESENT;
        }
      }
      compact = *ci;
      compact.pDescriptorUpdateEntries = layout->entries.data();
      member_info = &compact;
    }
    for (int g = 0; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      const auto* translated = g ? translate(c, member_info, 1) : ci;
      if (c.missing || !(d->fn[g].*create) || !(d->fn[g].*destroy)) {
        result = VK_ERROR_DEVICE_LOST;
        break;
      }
      result = (d->fn[g].*create)(d->dev[g], translated, allocator, &handles[g]);
      if (result != VK_SUCCESS) break;
      ++created;
    }
    if (result == VK_SUCCESS) {
      for (int g = 1; g < d->n; ++g)
        d->put(handle_type<Handle>(), g, reinterpret_cast<uint64_t>(handles[0]),
               reinterpret_cast<uint64_t>(handles[g]));
      if constexpr (std::is_same_v<Handle, VkDeviceMemory>) {
        const auto flags = d->mt_flags[ci->memoryTypeIndex];
        std::lock_guard lk(d->mem_mu);
        d->allocations[handles[0]] = {ci->allocationSize, (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0};
      } else if constexpr (std::is_same_v<Handle, VkDescriptorUpdateTemplate>) {
        std::lock_guard lk(d->mem_mu);
        d->templates[handles[0]] = std::move(layout);
      }
      *out = handles[0];
      return VK_SUCCESS;
    }
  } catch (const std::bad_alloc&) {
    result = VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  if (created) d->erase(handle_type<Handle>(), reinterpret_cast<uint64_t>(handles[0]));
  for (int g = created - 1; g >= 0; --g) (d->fn[g].*destroy)(d->dev[g], handles[g], allocator);
  *out = VK_NULL_HANDLE;
  return result;
}

// A batch can return an error and still create a subset of pipelines.
// Only publish the intersection and release every unmatched handle.
template <class Info, class Create, class Translate>
static VkResult create_pipelines(Dev* d, VkPipelineCache cache, uint32_t n, const Info* ci,
                                const VkAllocationCallbacks* a, VkPipeline* out, Create create, Translate translate) {
  ArenaScope as;
  VkPipeline* groups[kMaxGpus] = {out};
  VkPipelineCache caches[kMaxGpus] = {cache};
  const Info* infos[kMaxGpus] = {ci};
  VkResult result = VK_SUCCESS;
  std::fill_n(out, n, VK_NULL_HANDLE);
  try {
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      infos[g] = translate(c, ci, n);
      caches[g] = c.h(cache);
      if (c.missing) return VK_ERROR_DEVICE_LOST;
      groups[g] = c.alloc<VkPipeline>(n);
      std::fill_n(groups[g], n, VK_NULL_HANDLE);
    }
    for (int g = 0; g < d->n; ++g) {
      VkResult r = (d->fn[g].*create)(d->dev[g], caches[g], n, infos[g], a, groups[g]);
      if (r != VK_SUCCESS && (result == VK_SUCCESS || r < 0)) result = r;
      if (r == VK_ERROR_DEVICE_LOST || std::all_of(groups[g], groups[g] + n, [](VkPipeline p) { return !p; }))
        break;
    }
    for (uint32_t i = 0; i < n; ++i) {
      bool complete = true;
      for (int g = 0; g < d->n; ++g) complete &= groups[g][i] != VK_NULL_HANDLE;
      if (complete) {
        for (int g = 1; g < d->n; ++g)
          d->put(HT_VkPipeline, g, reinterpret_cast<uint64_t>(out[i]), reinterpret_cast<uint64_t>(groups[g][i]));
      } else {
        for (int g = 0; g < d->n; ++g) {
          if (groups[g][i]) d->fn[g].vkDestroyPipeline(d->dev[g], groups[g][i], a);
          groups[g][i] = VK_NULL_HANDLE;
        }
        if (result == VK_SUCCESS) result = VK_ERROR_DEVICE_LOST;
      }
    }
    return result;
  } catch (const std::bad_alloc&) {
    for (uint32_t i = 0; i < n; ++i) {
      if (out[i]) d->erase(HT_VkPipeline, reinterpret_cast<uint64_t>(out[i]));
      for (int g = 0; g < d->n; ++g)
        if (groups[g] && groups[g][i]) d->fn[g].vkDestroyPipeline(d->dev[g], groups[g][i], a);
      out[i] = VK_NULL_HANDLE;
    }
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
}

template <class Info, class Handle, class Pool, class Allocate, class Translate>
static VkResult allocate_children(Dev* d, const Info* ai, uint32_t n, Handle* out, Pool Info::*pool,
                                  Allocate allocate, Translate translate) {
  ArenaScope as;
  const Info* infos[kMaxGpus] = {ai};
  Handle* groups[kMaxGpus] = {out};
  int created = 0;
  VkResult result = VK_SUCCESS;
  try {
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      infos[g] = translate(c, ai, 1);
      if (c.missing) {
        std::fill_n(out, n, VK_NULL_HANDLE);
        return VK_ERROR_DEVICE_LOST;
      }
      groups[g] = c.alloc<Handle>(n);
    }
    for (int g = 0; g < d->n; ++g) {
      result = (d->fn[g].*allocate)(d->dev[g], infos[g], groups[g]);
      if (result != VK_SUCCESS) break;
      ++created;
    }
    if (result == VK_SUCCESS) {
      d->publish(ai->*pool, n, groups);
      return VK_SUCCESS;
    }
  } catch (const std::bad_alloc&) {
    result = VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  if (created == d->n) d->forget(ai->*pool, n, out);
  for (int g = created - 1; g >= 0; --g) {
    if constexpr (std::is_same_v<Handle, VkCommandBuffer>) {
      d->fn[g].vkFreeCommandBuffers(d->dev[g], infos[g]->*pool, n, groups[g]);
    } else {
      VkResult r = d->fn[g].vkFreeDescriptorSets(d->dev[g], infos[g]->*pool, n, groups[g]);
      if (r != VK_SUCCESS) vlog("descriptor allocation rollback failed on GPU%d: %d", g, r);
    }
  }
  std::fill_n(out, n, VK_NULL_HANDLE);
  return result;
}

template <class Submit, class Fn, class Translate>
static VkResult submit_mirrored(Dev* d, Fn fn, Translate translate, VkQueue queue, uint32_t n,
                                const Submit* submits, VkFence fence) {
  ArenaScope as;
  VkQueue queues[kMaxGpus] = {queue};
  VkFence fences[kMaxGpus] = {fence};
  const Submit* batches[kMaxGpus] = {submits};
  // Resolve every nested command buffer and semaphore before GPU0 can
  // accept work. No translation allocation may fail after that point.
  try {
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      queues[g] = c.h(queue);
      fences[g] = c.h(fence);
      batches[g] = translate(c, submits, n);
      if (c.missing || !(d->fn[g].*fn)) {
        vlog("missing queue, object or submit entry point on GPU%d", g);
        return VK_ERROR_DEVICE_LOST;
      }
    }
  } catch (const std::bad_alloc&) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  sync_mapped(d);
  for (int g = 0; g < d->n; ++g) {
    auto lock = d->lock_queue(g, queues[g]);
    VkResult rg = (d->fn[g].*fn)(queues[g], n, batches[g], fences[g]);
    if (rg != VK_SUCCESS) {
      if (!g) return rg;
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
                                uint64_t timeout) try {
  WaitBudget budget{timeout};
  ArenaScope as;
  const VkSemaphore* handles[kMaxGpus];
  if (!wait_handles(d, info->semaphoreCount, info->pSemaphores, handles)) return VK_ERROR_DEVICE_LOST;
  bool all = !(info->flags & VK_SEMAPHORE_WAIT_ANY_BIT);
  return wait_mirrored(d->n, info->semaphoreCount, all, budget, [&](int g, uint32_t first, uint32_t n, uint64_t ns) {
    if (!(d->fn[g].*fn)) return VK_ERROR_DEVICE_LOST;
    VkSemaphoreWaitInfo subset = *info;
    subset.semaphoreCount = n;
    subset.pSemaphores = handles[g] + first;
    subset.pValues = info->pValues + first;
    return (d->fn[g].*fn)(d->dev[g], &subset, ns);
  });
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static VkResult semaphore_counter(Dev* d, PFN_vkGetSemaphoreCounterValue VkFns::*fn, VkSemaphore semaphore,
                                  uint64_t* value) {
  uint64_t common = UINT64_MAX;
  for (int g = 0; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkSemaphore handle = g ? c.h(semaphore) : semaphore;
    if (!handle || !(d->fn[g].*fn)) return VK_ERROR_DEVICE_LOST;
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
  const VkSemaphoreSignalInfo* signals[kMaxGpus] = {info};
  try {
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      signals[g] = x_VkSemaphoreSignalInfo(c, info, 1);
      if (c.missing || !(d->fn[g].*fn)) return VK_ERROR_DEVICE_LOST;
    }
  } catch (const std::bad_alloc&) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  for (int g = 0; g < d->n; ++g) {
    VkResult r = (d->fn[g].*fn)(d->dev[g], signals[g]);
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

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkGetEventStatus(VkDevice device, VkEvent event) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkGetEventStatus)(device, event);
  VkResult status = VK_EVENT_SET;
  for (int g = 0; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkEvent e = g ? c.h(event) : event;
    if (!e) return VK_ERROR_DEVICE_LOST;
    VkResult result = d->fn[g].vkGetEventStatus(d->dev[g], e);
    if (result != VK_EVENT_SET && result != VK_EVENT_RESET) return result;
    if (result == VK_EVENT_RESET) status = VK_EVENT_RESET;
  }
  return status;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t n,
                                                             const VkGraphicsPipelineCreateInfo* ci,
                                                             const VkAllocationCallbacks* a, VkPipeline* out) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkCreateGraphicsPipelines)(device, cache, n, ci, a, out);
  return create_pipelines(d, cache, n, ci, a, out, &VkFns::vkCreateGraphicsPipelines, x_VkGraphicsPipelineCreateInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t n,
                                                            const VkComputePipelineCreateInfo* ci,
                                                            const VkAllocationCallbacks* a, VkPipeline* out) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkCreateComputePipelines)(device, cache, n, ci, a, out);
  return create_pipelines(d, cache, n, ci, a, out, &VkFns::vkCreateComputePipelines, x_VkComputePipelineCreateInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* ai,
                                                            VkCommandBuffer* out) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAllocateCommandBuffers)(device, ai, out);
  return allocate_children(d, ai, ai->commandBufferCount, out, &VkCommandBufferAllocateInfo::commandPool,
                           &VkFns::vkAllocateCommandBuffers, x_VkCommandBufferAllocateInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateDescriptorPool(VkDevice device, const VkDescriptorPoolCreateInfo* ci,
                                                          const VkAllocationCallbacks* a, VkDescriptorPool* out) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkCreateDescriptorPool)(device, ci, a, out);
  // A later member can fail after a successful allocation. All underlying
  // pools need to support rolling back just that batch without a pool reset.
  VkDescriptorPoolCreateInfo internal = *ci;
  internal.flags |= VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  return create_group(d, &internal, a, out, &VkFns::vkCreateDescriptorPool, &VkFns::vkDestroyDescriptorPool,
                      x_VkDescriptorPoolCreateInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* ai,
                                                            VkDescriptorSet* out) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAllocateDescriptorSets)(device, ai, out);
  return allocate_children(d, ai, ai->descriptorSetCount, out, &VkDescriptorSetAllocateInfo::descriptorPool,
                           &VkFns::vkAllocateDescriptorSets, x_VkDescriptorSetAllocateInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkFreeDescriptorSets(VkDevice device, VkDescriptorPool pool, uint32_t n,
                                                        const VkDescriptorSet* sets) try {
  Dev* d = dev_of(device);
  if (!d) return FB(vkFreeDescriptorSets)(device, pool, n, sets);
  ArenaScope as;
  VkDescriptorPool pools[kMaxGpus] = {pool};
  const VkDescriptorSet* groups[kMaxGpus] = {sets};
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    pools[g] = c.h(pool);
    groups[g] = c.harr(sets, n);
    if (c.missing) return VK_ERROR_DEVICE_LOST;
  }
  VkResult result = VK_SUCCESS;
  for (int g = 0; g < d->n; ++g) {
    VkResult r = d->fn[g].vkFreeDescriptorSets(d->dev[g], pools[g], n, groups[g]);
    if (r != VK_SUCCESS) result = r;
  }
  d->forget(pool, n, sets);
  return result;
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkResetDescriptorPool(VkDevice device, VkDescriptorPool pool,
                                                         VkDescriptorPoolResetFlags flags) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkResetDescriptorPool)(device, pool, flags);
  VkResult result = d->fn[0].vkResetDescriptorPool(device, pool, flags);
  if (result != VK_SUCCESS) return result;
  d->forget(pool);
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkDescriptorPool member = c.h(pool);
    if (!member) return VK_ERROR_DEVICE_LOST;
    VkResult r = d->fn[g].vkResetDescriptorPool(d->dev[g], member, flags);
    if (r != VK_SUCCESS) result = r;
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkGetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* q) {
  Dev* d = dev_of(device);
  auto loader = FB(vkGetDeviceQueue);
  loader(device, family, index, q);
  if (!d || !d->mirror || !*q) return;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    uint32_t fg = c.qf(family);
    VkQueue qg = VK_NULL_HANDLE;
    loader(d->dev[g], fg, index, &qg);
    if (qg) d->dput(g, *q, qg);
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
    VkQueue qg = VK_NULL_HANDLE;
    loader(d->dev[g], &i, &qg);
    if (qg) d->dput(g, *q, qg);
  }
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueueSubmit(VkQueue queue, uint32_t n, const VkSubmitInfo* s, VkFence fence) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueueSubmit)(queue, n, s, fence);
  return submit_mirrored(d, &VkFns::vkQueueSubmit, x_VkSubmitInfo, queue, n, s, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueueBindSparse(VkQueue queue, uint32_t n, const VkBindSparseInfo* s,
                                                     VkFence fence) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueueBindSparse)(queue, n, s, fence);
  return submit_mirrored(d, &VkFns::vkQueueBindSparse, x_VkBindSparseInfo, queue, n, s, fence);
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
                                                   uint64_t timeout) try {
  Dev* d = dev_of(device);
  if (!d) return FB(vkWaitForFences)(device, n, f, all, timeout);
  WaitBudget budget{timeout};
  ArenaScope as;
  const VkFence* handles[kMaxGpus];
  if (!wait_handles(d, n, f, handles)) return VK_ERROR_DEVICE_LOST;
  return wait_mirrored(d->n, n, all != VK_FALSE, budget, [&](int g, uint32_t first, uint32_t count, uint64_t ns) {
    return d->fn[g].vkWaitForFences(d->dev[g], count, handles[g] + first, all, ns);
  });
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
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

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* ci,
                                                    const VkAllocationCallbacks* a, VkDeviceMemory* out) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAllocateMemory)(device, ci, a, out);
  for (int g = 1; g < d->n; ++g) {
    if (ci->memoryTypeIndex >= d->mt_map[g].size() || d->mt_map[g][ci->memoryTypeIndex] == UINT32_MAX) {
      *out = VK_NULL_HANDLE;
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
  }
  return create_group(d, ci, a, out, &VkFns::vkAllocateMemory, &VkFns::vkFreeMemory, x_VkMemoryAllocateInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkMapMemory(VkDevice device, VkDeviceMemory mem, VkDeviceSize off, VkDeviceSize size,
                                               VkMemoryMapFlags flags, void** pp) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkMapMemory)(device, mem, off, size, flags, pp);
  VkResult r = d->fn[0].vkMapMemory(device, mem, off, size, flags, pp);
  return r == VK_SUCCESS ? map_twins(d, mem, off, size, pp) : r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkMapMemory2(VkDevice device, const VkMemoryMapInfo* info, void** pp) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkMapMemory2)(device, info, pp);
  VkResult r = d->fn[0].vkMapMemory2(device, info, pp);
  return r == VK_SUCCESS ? map_twins(d, info->memory, info->offset, info->size, pp) : r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkMapMemory2KHR(VkDevice device, const VkMemoryMapInfo* info, void** pp) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkMapMemory2KHR)(device, info, pp);
  VkResult r = d->fn[0].vkMapMemory2KHR(device, info, pp);
  return r == VK_SUCCESS ? map_twins(d, info->memory, info->offset, info->size, pp) : r;
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkUnmapMemory(VkDevice device, VkDeviceMemory mem) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkUnmapMemory)(device, mem);
  unmap_twins(d, mem, true);
  d->fn[0].vkUnmapMemory(device, mem);
}

static VkResult unmap_memory2(Dev* d, PFN_vkUnmapMemory2 fn, const VkMemoryUnmapInfo* info) {
  // A failed unmap leaves the original mapping intact on the primary.
  {
    std::lock_guard lk(d->mem_mu);
    auto it = d->mapped.find(info->memory);
    if (it != d->mapped.end() && it->second.coherent) copy_to_twins(d, it->second, 0, it->second.size);
  }
  VkResult r = fn(d->dev[0], info);
  if (r == VK_SUCCESS) unmap_twins(d, info->memory, false);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkUnmapMemory2(VkDevice device, const VkMemoryUnmapInfo* info) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkUnmapMemory2)(device, info);
  return unmap_memory2(d, d->fn[0].vkUnmapMemory2, info);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkUnmapMemory2KHR(VkDevice device, const VkMemoryUnmapInfo* info) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkUnmapMemory2KHR)(device, info);
  return unmap_memory2(d, d->fn[0].vkUnmapMemory2KHR, info);
}

// Preserve the original batch on every member. A VK_WHOLE_SIZE range
// ends at the end of the current mapping, which may be a suballocation.
static VkResult mapped_ranges(Dev* d, uint32_t n, const VkMappedMemoryRange* ranges, bool flush) try {
  if (!n || !ranges) return VK_ERROR_VALIDATION_FAILED_EXT;
  struct Slice {
    MappedRange map;
    VkDeviceSize offset, size;
  };
  std::vector<Slice> slices;
  slices.reserve(n);
  std::vector<VkMappedMemoryRange> translated(ranges, ranges + n);
  {
    std::lock_guard lk(d->mem_mu);
    for (uint32_t i = 0; i < n; ++i) {
      const auto& r = ranges[i];
      auto it = d->mapped.find(r.memory);
      if (it == d->mapped.end() || r.offset < it->second.offset) return VK_ERROR_VALIDATION_FAILED_EXT;
      const auto& m = it->second;
      const VkDeviceSize off = r.offset - m.offset;
      if (off >= m.size) return VK_ERROR_VALIDATION_FAILED_EXT;
      const VkDeviceSize bytes = r.size == VK_WHOLE_SIZE ? m.size - off : r.size;
      if (!bytes || bytes > m.size - off) return VK_ERROR_VALIDATION_FAILED_EXT;
      slices.push_back({m, off, bytes});
    }
    if (flush)
      for (const auto& s : slices) copy_to_twins(d, s.map, s.offset, s.size);
  }
  for (int g = 0; g < d->n; ++g) {
    for (uint32_t i = 0; i < n; ++i) translated[i].memory = slices[i].map.memory[g];
    auto fn = flush ? d->fn[g].vkFlushMappedMemoryRanges : d->fn[g].vkInvalidateMappedMemoryRanges;
    VkResult r = fn(d->dev[g], n, translated.data());
    if (r != VK_SUCCESS) return r;
  }
  if (!flush) {
    // All member invalidations must succeed before reading any host bytes.
    for (const auto& s : slices) verify_range(d, s.map, size_t(s.offset), size_t(s.size), "invalidate");
  }
  return VK_SUCCESS;
} catch (const std::bad_alloc&) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkFlushMappedMemoryRanges(VkDevice device, uint32_t n,
                                                             const VkMappedMemoryRange* ranges) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkFlushMappedMemoryRanges)(device, n, ranges);
  return mapped_ranges(d, n, ranges, true);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkInvalidateMappedMemoryRanges(VkDevice device, uint32_t n,
                                                                  const VkMappedMemoryRange* ranges) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkInvalidateMappedMemoryRanges)(device, n, ranges);
  return mapped_ranges(d, n, ranges, false);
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
    std::lock_guard lk(d->mem_mu);
    d->allocations.erase(mem);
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
    if (!d) return FB(NAME)(device, info, r);                                                                \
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
VYR_REQ2(vkGetBufferMemoryRequirements2KHR, VkBufferMemoryRequirementsInfo2, x_VkBufferMemoryRequirementsInfo2)
VYR_REQ2(vkGetImageMemoryRequirements2KHR, VkImageMemoryRequirementsInfo2, x_VkImageMemoryRequirementsInfo2)
VYR_REQ2(vkGetDeviceBufferMemoryRequirementsKHR, VkDeviceBufferMemoryRequirements, x_VkDeviceBufferMemoryRequirements)
VYR_REQ2(vkGetDeviceImageMemoryRequirementsKHR, VkDeviceImageMemoryRequirements, x_VkDeviceImageMemoryRequirements)
#undef VYR_REQ2

// --- swapchains: presented by GPU0; each other GPU renders into twin images ---
VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* ci,
                                                        const VkAllocationCallbacks* a, VkSwapchainKHR* sc) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkCreateSwapchainKHR)(device, ci, a, sc);
  Dev::Swapchain state;
  state.ci = *ci;
  state.ci.pNext = nullptr;
  state.ci.pQueueFamilyIndices = nullptr;
  try {
    if (ci->imageSharingMode == VK_SHARING_MODE_CONCURRENT)
      state.families.assign(ci->pQueueFamilyIndices, ci->pQueueFamilyIndices + ci->queueFamilyIndexCount);
  } catch (const std::bad_alloc&) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  VkResult r = d->fn[0].vkCreateSwapchainKHR(device, ci, a, sc);
  if (r != VK_SUCCESS) return r;
  try {
    std::lock_guard lk(d->sc_mu);
    d->swapchains.emplace(*sc, std::move(state));
  } catch (const std::bad_alloc&) {
    d->fn[0].vkDestroySwapchainKHR(device, *sc, a);
    *sc = VK_NULL_HANDLE;
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  return r;
}

static void destroy_swap_image(Dev* d, Dev::SwapTwin& t) {
  d->erase(HT_VkImage, reinterpret_cast<uint64_t>(t.img[0]));
  for (int g = 1; g < d->n; ++g) {
    if (t.img[g]) d->fn[g].vkDestroyImage(d->dev[g], t.img[g], nullptr);
    if (t.mem[g]) d->fn[g].vkFreeMemory(d->dev[g], t.mem[g], nullptr);
  }
}

VKAPI_ATTR void VKAPI_CALL Vyr_vkDestroySwapchainKHR(VkDevice device, VkSwapchainKHR sc, const VkAllocationCallbacks* a) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkDestroySwapchainKHR)(device, sc, a);
  std::vector<Dev::SwapTwin> images;
  {
    std::lock_guard lk(d->sc_mu);
    auto it = d->swapchains.find(sc);
    if (it != d->swapchains.end()) {
      images = std::move(it->second.images);
      d->swapchains.erase(it);
    }
  }
  // The original handles are retained even if enumeration later fails.
  for (auto& t : images) destroy_swap_image(d, t);
  d->fn[0].vkDestroySwapchainKHR(device, sc, a);
}

static VkResult create_swap_image(Dev* d, int g, const Dev::Swapchain& state, Dev::SwapTwin& t) {
  const auto& ci = state.ci;
  VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  if (ci.flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) ic.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  ic.imageType = VK_IMAGE_TYPE_2D;
  ic.format = ci.imageFormat;
  ic.extent = {ci.imageExtent.width, ci.imageExtent.height, 1};
  ic.mipLevels = 1;
  ic.arrayLayers = ci.imageArrayLayers;
  ic.samples = VK_SAMPLE_COUNT_1_BIT;
  ic.tiling = VK_IMAGE_TILING_OPTIMAL;
  ic.usage = ci.imageUsage;
  ic.sharingMode = ci.imageSharingMode;
  ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  ArenaScope as;
  Ctx c{d, g, &arena()};
  ic.queueFamilyIndexCount = uint32_t(state.families.size());
  ic.pQueueFamilyIndices = state.families.data();
  c.sharing(ic.sharingMode, ic.queueFamilyIndexCount, ic.pQueueFamilyIndices);
  VkImage image = VK_NULL_HANDLE;
  VkResult r = d->fn[g].vkCreateImage(d->dev[g], &ic, nullptr, &image);
  if (r != VK_SUCCESS) return r;
  t.img[g] = image;
  VkMemoryRequirements mr{};
  d->fn[g].vkGetImageMemoryRequirements(d->dev[g], image, &mr);
  uint32_t type = UINT32_MAX;
  for (uint32_t k = 0; k < d->mt_flags_g[g].size(); ++k) {
    if (!(mr.memoryTypeBits & (1u << k))) continue;
    if (type == UINT32_MAX) type = k;
    if (d->mt_flags_g[g][k] & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      type = k;
      break;
    }
  }
  if (type == UINT32_MAX) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, type};
  VkDeviceMemory memory = VK_NULL_HANDLE;
  r = d->fn[g].vkAllocateMemory(d->dev[g], &ai, nullptr, &memory);
  if (r != VK_SUCCESS) return r;
  t.mem[g] = memory;
  return d->fn[g].vkBindImageMemory(d->dev[g], image, memory, 0);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR sc, uint32_t* n,
                                                           VkImage* images) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkGetSwapchainImagesKHR)(device, sc, n, images);
  VkResult r = d->fn[0].vkGetSwapchainImagesKHR(device, sc, n, images);
  if (r < 0 || !images || !*n) return r;
  std::lock_guard lk(d->sc_mu);
  auto it = d->swapchains.find(sc);
  if (it == d->swapchains.end()) return r;
  auto& state = it->second;
  auto& tw = state.images;
  const size_t previous = tw.size();
  if (previous >= *n) return r;
  VkResult result = VK_SUCCESS;
  try {
    tw.reserve(*n);
    while (tw.size() < *n && result == VK_SUCCESS) {
      auto& t = tw.emplace_back();
      t.img[0] = images[tw.size() - 1];
      for (int g = 1; g < d->n; ++g) {
        result = create_swap_image(d, g, state, t);
        if (result != VK_SUCCESS) {
          vlog("swapchain image %zu failed on GPU%d: %d", tw.size() - 1, g, result);
          break;
        }
        d->put(HT_VkImage, g, reinterpret_cast<uint64_t>(t.img[0]), reinterpret_cast<uint64_t>(t.img[g]));
      }
    }
  } catch (const std::bad_alloc&) {
    result = VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  if (result != VK_SUCCESS) {
    // Preserve images already returned by a successful partial enumeration.
    while (tw.size() > previous) {
      destroy_swap_image(d, tw.back());
      tw.pop_back();
    }
    return result;
  }
  vlog("swapchain: %u images, twin images created on the other GPU(s)", *n);
  return r;  // including VK_INCOMPLETE for a short application array
}

// Signals the twins of the acquire semaphore/fence with an empty submission:
// the presentation engine signals only GPU0's objects.
static VkResult signal_twins(Dev* d, VkSemaphore sem, VkFence fence, VkResult acquired) {
  if ((acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR) || !d->mirror) return acquired;
  for (int g = 1; g < d->n; ++g) {
    Ctx c{d, g, &arena()};
    VkQueue q = d->acquire_queue[g];
    VkSemaphore s = c.h(sem);
    VkFence f = c.h(fence);
    if (!q || c.missing) return VK_ERROR_DEVICE_LOST;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.signalSemaphoreCount = s ? 1 : 0;
    si.pSignalSemaphores = &s;
    auto lock = d->lock_queue(g, q);
    VkResult r = d->fn[g].vkQueueSubmit(q, 1, &si, f);
    if (r != VK_SUCCESS) {
      vlog("acquire signal failed on GPU%d after primary acquisition: %d", g, r);
      return VK_ERROR_DEVICE_LOST;
    }
  }
  return acquired;
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAcquireNextImageKHR(VkDevice device, VkSwapchainKHR sc, uint64_t timeout,
                                                         VkSemaphore sem, VkFence fence, uint32_t* idx) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAcquireNextImageKHR)(device, sc, timeout, sem, fence, idx);
  VkResult r = d->fn[0].vkAcquireNextImageKHR(device, sc, timeout, sem, fence, idx);
  return signal_twins(d, sem, fence, r);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkAcquireNextImage2KHR(VkDevice device, const VkAcquireNextImageInfoKHR* info,
                                                          uint32_t* idx) {
  Dev* d = dev_of(device);
  if (!d) return FB(vkAcquireNextImage2KHR)(device, info, idx);
  VkResult r = d->fn[0].vkAcquireNextImage2KHR(device, info, idx);
  return signal_twins(d, info->semaphore, info->fence, r);
}

VKAPI_ATTR VkResult VKAPI_CALL Vyr_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
  Dev* d = dev_of(queue);
  if (!d) return FB(vkQueuePresentKHR)(queue, info);
  const auto* completion = present_fences(*info);
  if (completion && (completion->swapchainCount != info->swapchainCount || !completion->pFences))
    return VK_ERROR_VALIDATION_FAILED_EXT;
  const uint32_t nf = completion ? completion->swapchainCount : 0;
  if (!info->waitSemaphoreCount && !nf) return d->fn[0].vkQueuePresentKHR(queue, info);
  ArenaScope as;
  VkQueue queues[kMaxGpus]{};
  VkSubmitInfo waits[kMaxGpus]{};
  const VkFence* fences[kMaxGpus]{};
  try {
    uint32_t n = info->waitSemaphoreCount;
    VkPipelineStageFlags* stages = nullptr;
    if (n) {
      stages = static_cast<VkPipelineStageFlags*>(arena().get(sizeof(VkPipelineStageFlags) * size_t(n)));
      std::fill_n(stages, n, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    for (int g = 1; g < d->n; ++g) {
      Ctx c{d, g, &arena()};
      queues[g] = c.h(queue);
      auto& si = waits[g];
      si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      si.waitSemaphoreCount = n;
      si.pWaitSemaphores = c.harr(info->pWaitSemaphores, n);
      si.pWaitDstStageMask = stages;
      if (nf) fences[g] = c.harr(completion->pFences, nf);
      if (c.missing) return VK_ERROR_DEVICE_LOST;
    }
  } catch (const std::bad_alloc&) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  VkResult r = d->fn[0].vkQueuePresentKHR(queue, info);
  if (!present_enqueued(r)) return r;
  for (int g = 1; g < d->n; ++g) {
    auto lock = d->lock_queue(g, queues[g]);
    VkResult rg = submit_present_sync(waits[g], nf, fences[g], [&](const VkSubmitInfo* batch, VkFence fence) {
      return d->fn[g].vkQueueSubmit(queues[g], batch ? 1u : 0u, batch, fence);
    });
    if (rg != VK_SUCCESS) {
      vlog("present synchronization failed on GPU%d: %d", g, rg);
      return VK_ERROR_DEVICE_LOST;
    }
  }
  return r;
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
