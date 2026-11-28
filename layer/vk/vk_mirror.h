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
#include <unordered_map>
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
    n = (n + 15) & ~size_t(15);
    if (blocks_.empty() || used_ + n > cap_) {
      cap_ = n > kBlock ? n : kBlock;
      blocks_.push_back(std::make_unique<char[]>(cap_));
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

  template <class T>
  T* alloc(uint64_t n) {
    return static_cast<T*>(a->get(sizeof(T) * size_t(n ? n : 1)));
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

struct TemplateEntry {
  VkDescriptorType type;
  uint32_t count;
  size_t offset, stride;
};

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
  std::vector<uint32_t> qf_count[kMaxGpus];  // queues per family on each GPU
  VkQueue any_queue[kMaxGpus] = {};  // a twin queue per GPU, for internal submissions

  std::shared_mutex mu;
  std::unordered_map<uint64_t, uint64_t> map[kHandleTypes][kMaxGpus];
  std::unordered_map<void*, void*> dmap[kMaxGpus];  // VkQueue / VkCommandBuffer twins

  std::mutex mem_mu;
  std::unordered_map<VkDeviceMemory, MappedRange> mapped;
  std::unordered_map<VkDescriptorUpdateTemplate, std::vector<TemplateEntry>> templates;

  // Swapchain twins: GPU0 swapchain image -> per-GPU image + memory.
  struct SwapTwin {
    VkImage img[kMaxGpus];
    VkDeviceMemory mem[kMaxGpus];
  };
  std::mutex sc_mu;
  std::unordered_map<VkSwapchainKHR, VkSwapchainCreateInfoKHR> swapchains;
  std::unordered_map<VkSwapchainKHR, std::vector<SwapTwin>> swap_twins;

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
  void derase(void* p0) {
    std::unique_lock lk(mu);
    for (int g = 1; g < n; ++g) dmap[g].erase(p0);
  }
};

// Dispatchable handles of one device share the loader dispatch key (their
// first pointer-sized word); it identifies the device of a queue or command
// buffer without a lookup per handle.
Dev* dev_of(const void* dispatchable);
void register_dev(Dev* d);
void unregister_dev(Dev* d);

Arena& arena();
struct ArenaScope {
  ArenaScope();
  ~ArenaScope();
};

template <class T>
T Ctx::h(T x) {
  uint64_t v = d->get(handle_type<T>(), g, reinterpret_cast<uint64_t>(x));
  if (x && !v) vlog("no twin for handle type %d on GPU%d", int(handle_type<T>()), g);
  return reinterpret_cast<T>(v);
}
inline VkCommandBuffer Ctx::h(VkCommandBuffer x) { return static_cast<VkCommandBuffer>(d->dget(g, x)); }
inline VkQueue Ctx::h(VkQueue x) { return static_cast<VkQueue>(d->dget(g, x)); }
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
void after_create(Dev* d, const char* cmd, VkDevice dev0, const void* create_info, uint64_t handle0);
extern void* g_fallback[];
PFN_vkVoidFunction wrapped_fn(const char* name, int* index);

}  // namespace vyrvk
