// VyrGPU Vulkan shim - object mirroring runtime (stage 2).
//
// The application's handles are GPU0's real handles. Every object the
// application creates is created again on each other member GPU ("twin"), and
// per-type maps translate a GPU0 handle into the twin. Device commands are
// wrapped by generated code (vk_mirror.inc): the call runs on GPU0 unchanged,
// then once per other GPU with every handle, queue family index and memory
// type index translated, including inside structs and pNext chains.
#pragma once

#include <windows.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vyrvk {

constexpr int kMaxGpus = 4;

void vlog(const char* fmt, ...);

#include "vk_mirror_types.inc"  // HandleType enum, handle_type<T>(), struct VkFns

// Per-call scratch memory for translated structs. Thread-local and released
// when the outermost wrapper returns.
class Arena {
 public:
  void* get(size_t n) {
    if (n > SIZE_MAX - 15) throw std::bad_alloc();
    n = (n + 15) & ~size_t(15);
    if (blocks_.empty() || n > cap_ - used_) {
      const size_t next = n > kBlock ? n : kBlock;
      blocks_.push_back(std::make_unique<char[]>(next));
      cap_ = next;
      used_ = 0;
    }
    void* p = blocks_.back().get() + used_;
    used_ += n;
    return p;
  }
  void reset() {
    if (blocks_.size() > 1) blocks_.erase(blocks_.begin(), blocks_.end() - 1);
    used_ = 0;
  }

 private:
  static constexpr size_t kBlock = 64 * 1024;
  std::vector<std::unique_ptr<char[]>> blocks_;
  size_t cap_ = 0, used_ = 0;
};

struct Dev;

// Translation context for one member GPU g (g >= 1).
struct Ctx {
  Dev* d;
  int g;
  Arena* a;
  bool missing = false;

  template <class T>
  T* alloc(uint64_t n) {
    if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    return static_cast<T*>(a->get(sizeof(T) * size_t(n ? n : 1)));
  }
  // Only GPU0 owns presentable images. Member images are ordinary images.
  static VkImageLayout layout(VkImageLayout l) {
    return l == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || l == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR ?
               VK_IMAGE_LAYOUT_GENERAL : l;
  }
  template <class T>
  T h(T x);  // non-dispatchable handle
  VkCommandBuffer h(VkCommandBuffer x);
  VkQueue h(VkQueue x);
  VkDevice h(VkDevice x);
  VkPhysicalDevice h(VkPhysicalDevice x);
  template <class T>
  const T* harr(const T* p, uint64_t n) {
    if (!p || !n) return p;
    T* o = alloc<T>(n);
    for (uint64_t i = 0; i < n; ++i) o[i] = h(p[i]);
    return o;
  }
  uint32_t qf(uint32_t f);
  void sharing(VkSharingMode& mode, uint32_t& count, const uint32_t*& families);
  const uint32_t* qfarr(const uint32_t* p, uint64_t n) {
    if (!p || !n) return p;
    uint32_t* o = alloc<uint32_t>(n);
    for (uint64_t i = 0; i < n; ++i) o[i] = qf(p[i]);
    return o;
  }
  uint32_t mt(uint32_t t);
  const void* chain(const void* p);
};

struct MappedRange {
  VkDeviceMemory mem0;
  void* p0;
  void* pg[kMaxGpus];
  VkDeviceSize offset, size;
  bool coherent;
};

struct TemplateLayout;

struct Dev {
  VkDevice dev[kMaxGpus] = {};
  VkPhysicalDevice pd[kMaxGpus] = {};
  int n = 1;
  bool mirror = false;  // VYR_MODE=broadcast: twins exist and execute every submission
  VkFns fn[kMaxGpus];
  std::vector<uint32_t> qf_map[kMaxGpus];  // GPU0 queue family -> member family
  std::vector<uint32_t> mt_map[kMaxGpus];  // GPU0 memory type -> member type
  std::vector<VkMemoryPropertyFlags> mt_flags;  // GPU0 memory type flags
  std::vector<VkMemoryPropertyFlags> mt_flags_g[kMaxGpus];  // memory type flags of each GPU
  VkQueue acquire_queue[kMaxGpus] = {};  // populated before publishing the device
  std::mutex acquire_mu[kMaxGpus];

  // The program synchronizes its own queue accesses. It cannot see the
  // empty submits that mirror image acquisition on a member queue.
  std::unique_lock<std::mutex> lock_queue(int g, VkQueue q) {
    std::unique_lock lk(acquire_mu[g], std::defer_lock);
    if (q && q == acquire_queue[g]) lk.lock();
    return lk;
  }

  std::shared_mutex mu;
  std::unordered_map<uint64_t, uint64_t> map[kHandleTypes][kMaxGpus];
  std::unordered_map<void*, void*> dmap[kMaxGpus];  // VkQueue / VkCommandBuffer twins
  std::unordered_map<VkCommandPool, std::unordered_set<VkCommandBuffer>> command_buffers;
  std::unordered_map<VkDescriptorPool, std::unordered_set<VkDescriptorSet>> descriptor_sets;

  std::mutex mem_mu;
  struct Allocation {
    VkDeviceSize size;
    bool coherent;
  };
  std::unordered_map<VkDeviceMemory, Allocation> allocations;
  std::unordered_map<VkDeviceMemory, MappedRange> mapped;
  std::unordered_map<VkDescriptorUpdateTemplate, std::shared_ptr<const TemplateLayout>> templates;

  // Swapchain twins: GPU0 swapchain image -> per-GPU image + memory.
  struct SwapTwin {
    VkImage img[kMaxGpus] = {};
    VkDeviceMemory mem[kMaxGpus] = {};
  };
  struct Swapchain {
    VkSwapchainCreateInfoKHR ci{};
    std::vector<uint32_t> families;
    std::vector<SwapTwin> images;
  };
  std::mutex sc_mu;
  std::unordered_map<VkSwapchainKHR, Swapchain> swapchains;

  uint64_t get(HandleType t, int g, uint64_t v) {
    if (!v) return 0;
    std::shared_lock lk(mu);
    auto it = map[t][g].find(v);
    return it == map[t][g].end() ? 0 : it->second;
  }
  void put(HandleType t, int g, uint64_t v0, uint64_t vg) {
    std::unique_lock lk(mu);
    map[t][g][v0] = vg;
  }
  void erase(HandleType t, uint64_t v0) {
    std::unique_lock lk(mu);
    for (int g = 1; g < n; ++g) map[t][g].erase(v0);
  }
  void* dget(int g, void* p) {
    std::shared_lock lk(mu);
    auto it = dmap[g].find(p);
    return it == dmap[g].end() ? nullptr : it->second;
  }
  void dput(int g, void* p0, void* pg) {
    std::unique_lock lk(mu);
    dmap[g][p0] = pg;
  }
  template <class Pool>
  auto& children() {
    if constexpr (std::is_same_v<Pool, VkCommandPool>) return command_buffers;
    else return descriptor_sets;
  }
  template <class Pool, class Handle>
  void publish(Pool pool, uint32_t count, Handle** groups) {
    std::unique_lock lk(mu);
    auto& owned = children<Pool>()[pool];
    for (uint32_t i = 0; i < count; ++i) {
      auto h = groups[0][i];
      owned.insert(h);
      for (int g = 1; g < n; ++g) {
        if constexpr (std::is_same_v<Handle, VkCommandBuffer>) dmap[g][h] = groups[g][i];
        else map[HT_VkDescriptorSet][g][reinterpret_cast<uint64_t>(h)] = reinterpret_cast<uint64_t>(groups[g][i]);
      }
    }
  }
  // Pool destruction frees all children. A descriptor pool reset also
  // frees its children, whereas a command pool reset keeps them alive.
  template <class Pool, class Handle = std::conditional_t<std::is_same_v<Pool, VkCommandPool>,
                                                          VkCommandBuffer, VkDescriptorSet>>
  void forget(Pool pool, uint32_t count = 0, const Handle* handles = nullptr) {
    std::unique_lock lk(mu);
    auto& pools = children<Pool>();
    auto it = pools.find(pool);
    if (it == pools.end()) return;
    auto remove = [&](Handle h) {
      for (int g = 1; g < n; ++g) {
        if constexpr (std::is_same_v<Handle, VkCommandBuffer>) dmap[g].erase(h);
        else map[HT_VkDescriptorSet][g].erase(reinterpret_cast<uint64_t>(h));
      }
    };
    if (handles) {
      for (uint32_t i = 0; i < count; ++i)
        if (it->second.erase(handles[i])) remove(handles[i]);
      if (!it->second.empty()) return;
    } else {
      for (auto h : it->second) remove(h);
    }
    pools.erase(it);
  }
};

// Dispatchable handles of one device share the loader dispatch key (their
// first pointer-sized word); it identifies the device of a queue or command
// buffer without a lookup per handle.
Dev* dev_of(const void* dispatchable);
bool register_dev(Dev* d);
void unregister_dev(Dev* d);

Arena& arena();
struct ArenaScope {
  ArenaScope();
  ~ArenaScope();
};

template <class T>
T Ctx::h(T x) {
  uint64_t v = d->get(handle_type<T>(), g, reinterpret_cast<uint64_t>(x));
  if (x && !v) {
    missing = true;
    vlog("no twin for handle type %d on GPU%d", int(handle_type<T>()), g);
  }
  return reinterpret_cast<T>(v);
}
inline VkCommandBuffer Ctx::h(VkCommandBuffer x) {
  auto result = static_cast<VkCommandBuffer>(d->dget(g, x));
  if (x && !result) missing = true;
  return result;
}
inline VkQueue Ctx::h(VkQueue x) {
  auto result = static_cast<VkQueue>(d->dget(g, x));
  if (x && !result) missing = true;
  return result;
}
inline VkDevice Ctx::h(VkDevice) { return d->dev[g]; }
inline VkPhysicalDevice Ctx::h(VkPhysicalDevice) { return d->pd[g]; }
inline uint32_t Ctx::qf(uint32_t f) {
  if (f == VK_QUEUE_FAMILY_IGNORED || f == VK_QUEUE_FAMILY_EXTERNAL || f == VK_QUEUE_FAMILY_FOREIGN_EXT) return f;
  return f < d->qf_map[g].size() ? d->qf_map[g][f] : f;
}
inline uint32_t Ctx::mt(uint32_t t) { return t < d->mt_map[g].size() ? d->mt_map[g][t] : t; }

// Output structs have a non-const pNext; input structs a const one.
inline void set_next(const void*& p, const void* v) { p = v; }
inline void set_next(void*& p, const void* v) { p = const_cast<void*>(v); }

// Hand-written parts (vk_mirror_custom.cpp) called by generated code.
void custom_VkWriteDescriptorSet(Ctx& c, VkWriteDescriptorSet& w);
void custom_VkPipelineCacheCreateInfo(Ctx& c, VkPipelineCacheCreateInfo& ci);
// vkGetInstanceProcAddr can publish extension trampolines while another
// thread is dispatching to a non-virtual device.
struct FallbackTable {
  std::atomic<void*> slots[kCommands] = {};
  void* operator[](size_t i) const { return slots[i].load(std::memory_order_acquire); }
  void set(size_t i, void* entry) { slots[i].store(entry, std::memory_order_release); }
};
extern FallbackTable g_fallback;
PFN_vkVoidFunction wrapped_fn(const char* name, int* index);

}  // namespace vyrvk
