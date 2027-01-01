// vk_spin: a plain Vulkan conformance app that knows nothing about VyrGPU.
//
// It loads "vulkan-1.dll" by name at run time (as games and engines do), picks
// the first discrete GPU, and renders a textured, rotating triangle grid
// offscreen. Every frame:
//   * per-frame constants go through a persistently mapped, host-coherent
//     uniform buffer;
//   * the texture and vertex buffer were uploaded once through staging
//     buffers and vkCmdCopyBuffer / vkCmdCopyBufferToImage;
//   * descriptors are written with a descriptor update template;
//   * the frame is copied to a host-visible buffer, mapped and hashed.
// It prints one hash per run (FNV-1a over all frames) and the last frame's hash.
//
// usage: vk_spin [--frames N] [--gpu NAME] [--sync]
#include <windows.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vk_spin_shaders.h"

#define CHECK(x)                                                                \
  do {                                                                          \
    VkResult r_ = (x);                                                          \
    if (r_ != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s failed: %d (line %d)\n", #x, int(r_), __LINE__);     \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;
#define IFN(n) static PFN_##n n
#define DFN(n) static PFN_##n n
IFN(vkCreateInstance);
IFN(vkEnumeratePhysicalDevices);
IFN(vkGetPhysicalDeviceProperties);
IFN(vkGetPhysicalDeviceQueueFamilyProperties);
IFN(vkGetPhysicalDeviceMemoryProperties);
IFN(vkEnumerateDeviceExtensionProperties);
IFN(vkCreateDevice);
IFN(vkDestroyInstance);
DFN(vkGetDeviceQueue);
DFN(vkDestroyDevice);
DFN(vkCreateBuffer);
DFN(vkDestroyBuffer);
DFN(vkGetBufferMemoryRequirements);
DFN(vkAllocateMemory);
DFN(vkFreeMemory);
DFN(vkBindBufferMemory);
DFN(vkMapMemory);
DFN(vkUnmapMemory);
DFN(vkCreateImage);
DFN(vkDestroyImage);
DFN(vkGetImageMemoryRequirements);
DFN(vkBindImageMemory);
DFN(vkCreateImageView);
DFN(vkDestroyImageView);
DFN(vkCreateSampler);
DFN(vkDestroySampler);
DFN(vkCreateRenderPass);
DFN(vkDestroyRenderPass);
DFN(vkCreateFramebuffer);
DFN(vkDestroyFramebuffer);
DFN(vkCreateShaderModule);
DFN(vkDestroyShaderModule);
DFN(vkCreateDescriptorSetLayout);
DFN(vkDestroyDescriptorSetLayout);
DFN(vkCreatePipelineLayout);
DFN(vkDestroyPipelineLayout);
DFN(vkCreateGraphicsPipelines);
DFN(vkDestroyPipeline);
DFN(vkCreateDescriptorPool);
DFN(vkDestroyDescriptorPool);
DFN(vkAllocateDescriptorSets);
DFN(vkCreateDescriptorUpdateTemplate);
DFN(vkDestroyDescriptorUpdateTemplate);
DFN(vkUpdateDescriptorSetWithTemplate);
DFN(vkCreateCommandPool);
DFN(vkDestroyCommandPool);
DFN(vkAllocateCommandBuffers);
DFN(vkBeginCommandBuffer);
DFN(vkEndCommandBuffer);
DFN(vkResetCommandBuffer);
DFN(vkCmdPipelineBarrier);
DFN(vkCmdPipelineBarrier2KHR);
DFN(vkCmdCopyBuffer);
DFN(vkCmdCopyBufferToImage);
DFN(vkCmdCopyImageToBuffer);
DFN(vkCmdBeginRenderPass);
DFN(vkCmdEndRenderPass);
DFN(vkCmdBindPipeline);
DFN(vkCmdBindDescriptorSets);
DFN(vkCmdBindVertexBuffers);
DFN(vkCmdPushConstants);
DFN(vkCmdDraw);
DFN(vkCreateFence);
DFN(vkDestroyFence);
DFN(vkResetFences);
DFN(vkWaitForFences);
DFN(vkQueueSubmit);
DFN(vkDeviceWaitIdle);

static VkPhysicalDevice g_pd;
static VkDevice g_dev;
static VkPhysicalDeviceMemoryProperties g_mem;

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < g_mem.memoryTypeCount; ++i)
    if ((bits >> i & 1) && (g_mem.memoryTypes[i].propertyFlags & want) == want) return i;
  fprintf(stderr, "no memory type for flags 0x%x\n", want);
  exit(1);
}

struct Buffer {
  VkBuffer b;
  VkDeviceMemory m;
  VkMemoryPropertyFlags properties;
};
static Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags,
                          bool prefer_noncoherent = false) {
  Buffer o{};
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE};
  CHECK(vkCreateBuffer(g_dev, &ci, nullptr, &o.b));
  VkMemoryRequirements r;
  vkGetBufferMemoryRequirements(g_dev, o.b, &r);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size, mem_type(r.memoryTypeBits, flags)};
  if (prefer_noncoherent) {
    for (uint32_t i = 0; i < g_mem.memoryTypeCount; ++i) {
      const auto props = g_mem.memoryTypes[i].propertyFlags;
      if ((r.memoryTypeBits >> i & 1) && (props & flags) == flags &&
          !(props & (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD))) {
        ai.memoryTypeIndex = i;
        break;
      }
    }
  }
  o.properties = g_mem.memoryTypes[ai.memoryTypeIndex].propertyFlags;
  CHECK(vkAllocateMemory(g_dev, &ai, nullptr, &o.m));
  CHECK(vkBindBufferMemory(g_dev, o.b, o.m, 0));
  return o;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags sa,
                    VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = sa;
  b.dstAccessMask = da;
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCmdPipelineBarrier2KHR) {
    VkImageMemoryBarrier2 image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    image.srcStageMask = ss;
    image.srcAccessMask = sa;
    image.dstStageMask = ds;
    image.dstAccessMask = da;
    image.oldLayout = from;
    image.newLayout = to;
    image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image.image = img;
    image.subresourceRange = b.subresourceRange;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &image;
    vkCmdPipelineBarrier2KHR(cb, &dependency);
    return;
  }
  vkCmdPipelineBarrier(cb, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static void require(bool ok, const char* what) {
  if (!ok) {
    fprintf(stderr, "Sync check failed: %s\n", what);
    exit(1);
  }
}

// Keep one instance alive through two create/destroy cycles. Resolve each
// command on its own instance, and enumerate groups first on the new ones.
static void check_instances(HMODULE vk, const VkInstanceCreateInfo& ci, VkInstance first,
                            const std::vector<VkPhysicalDevice>& original) {
  for (int pass = 0; pass < 2; ++pass) {
    VkInstance second = VK_NULL_HANDLE;
    CHECK(vkCreateInstance(&ci, nullptr, &second));
    auto groups =
        reinterpret_cast<PFN_vkEnumeratePhysicalDeviceGroups>(gipa(second, "vkEnumeratePhysicalDeviceGroups"));
    auto devices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(second, "vkEnumeratePhysicalDevices"));
    auto destroy = pass ? reinterpret_cast<PFN_vkDestroyInstance>(GetProcAddress(vk, "vkDestroyInstance"))
                        : reinterpret_cast<PFN_vkDestroyInstance>(gipa(second, "vkDestroyInstance"));
    require(groups && devices && destroy, "second instance dispatch");
    uint32_t count = 0;
    CHECK(groups(second, &count, nullptr));
    require(count > 0, "missing physical device groups");
    std::vector<VkPhysicalDeviceGroupProperties> list(count);
    for (auto& group : list) group.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
    CHECK(groups(second, &count, list.data()));
    uint32_t n = 0;
    CHECK(devices(second, &n, nullptr));
    require(n == original.size(), "inconsistent physical device count");
    std::vector<VkPhysicalDevice> current(n);
    CHECK(devices(second, &n, current.data()));
    require(n == original.size(), "short physical device list");
    for (auto pd : current) {
      require(std::find(original.begin(), original.end(), pd) == original.end(), "device from another instance");
      uint32_t matches = 0;
      for (const auto& group : list)
        for (uint32_t j = 0; j < group.physicalDeviceCount; ++j)
          if (pd == group.physicalDevices[j]) ++matches;
      require(matches == 1, "physical device group membership");
    }
    destroy(second, nullptr);
    CHECK(vkEnumeratePhysicalDevices(first, &n, current.data()));
    require(n == original.size() && current == original, "first instance changed after destroying the second");
  }
  printf("Instance isolation and group checks passed\n");
}

// Mix KHR and core calls so a signal sent to just one GPU cannot pass a
// mirrored wait through the other entry point. Keep all waits bounded here.
static void check_sync(VkInstance inst, VkQueue queue, uint32_t family, bool map2, bool copy2, VkDeviceSize atom) {
  VkFence fences[2];
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  CHECK(vkCreateFence(g_dev, &fci, nullptr, &fences[0]));
  fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  CHECK(vkCreateFence(g_dev, &fci, nullptr, &fences[1]));
  CHECK(vkWaitForFences(g_dev, 2, fences, VK_FALSE, 0));
  require(vkWaitForFences(g_dev, 2, fences, VK_TRUE, 0) == VK_TIMEOUT, "only one fence is ready");
  CHECK(vkResetFences(g_dev, 1, &fences[1]));
  require(vkWaitForFences(g_dev, 2, fences, VK_FALSE, 0) == VK_TIMEOUT, "both fences reset");

#define SYNC_FN(n) auto n = reinterpret_cast<PFN_##n>(gdpa(g_dev, #n)); require(n != nullptr, #n)
  SYNC_FN(vkCreateSemaphore);
  SYNC_FN(vkDestroySemaphore);
  SYNC_FN(vkSignalSemaphore);
  SYNC_FN(vkSignalSemaphoreKHR);
  SYNC_FN(vkWaitSemaphores);
  SYNC_FN(vkWaitSemaphoresKHR);
  SYNC_FN(vkGetSemaphoreCounterValue);
  // Exercise instance-resolved extension dispatch for a device, a queue
  // and (via vkCmdPipelineBarrier2KHR) a command buffer.
  auto vkGetSemaphoreCounterValueKHR =
      reinterpret_cast<PFN_vkGetSemaphoreCounterValueKHR>(gipa(inst, "vkGetSemaphoreCounterValueKHR"));
  auto vkQueueSubmit2KHR = reinterpret_cast<PFN_vkQueueSubmit2KHR>(gipa(inst, "vkQueueSubmit2KHR"));
  require(vkGetSemaphoreCounterValueKHR && vkQueueSubmit2KHR, "instance extension dispatch");
  SYNC_FN(vkGetDeviceQueue2);
  SYNC_FN(vkQueueWaitIdle);
  SYNC_FN(vkGetFenceStatus);
  SYNC_FN(vkFlushMappedMemoryRanges);
  SYNC_FN(vkInvalidateMappedMemoryRanges);
  SYNC_FN(vkCreateEvent);
  SYNC_FN(vkDestroyEvent);
  SYNC_FN(vkSetEvent);
  SYNC_FN(vkResetEvent);
  SYNC_FN(vkGetEventStatus);
  SYNC_FN(vkCmdSetEvent2KHR);
  SYNC_FN(vkCmdResetEvent2KHR);
  SYNC_FN(vkCmdWaitEvents2KHR);
  SYNC_FN(vkFreeCommandBuffers);
#undef SYNC_FN
  VkDeviceQueueInfo2 qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2, nullptr, 0, family, 0};
  VkQueue same = VK_NULL_HANDLE;
  vkGetDeviceQueue2(g_dev, &qi, &same);
  require(queue && queue == same, "queue lookup through both entry points");
  require(vkGetFenceStatus(g_dev, fences[1]) == VK_NOT_READY, "reset fence status");
  VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE};
  VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
  VkSemaphore sem[2];
  for (auto& s : sem) CHECK(vkCreateSemaphore(g_dev, &ci, nullptr, &s));
  uint64_t targets[] = {7, 3};
  VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, VK_SEMAPHORE_WAIT_ANY_BIT, 2, sem, targets};
  require(vkWaitSemaphoresKHR(g_dev, &wait, 0) == VK_TIMEOUT, "neither timeline reached its target");
  VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, sem[1], targets[1]};
  CHECK(vkSignalSemaphoreKHR(g_dev, &signal));
  CHECK(vkWaitSemaphores(g_dev, &wait, 0));
  uint64_t value = 0;
  CHECK(vkGetSemaphoreCounterValue(g_dev, sem[1], &value));
  require(value == targets[1], "core query after KHR signal");
  wait.flags = 0;
  require(vkWaitSemaphores(g_dev, &wait, 1'000'000) == VK_TIMEOUT, "first timeline still pending");
  signal.semaphore = sem[0];
  signal.value = targets[0];
  CHECK(vkSignalSemaphore(g_dev, &signal));
  CHECK(vkWaitSemaphoresKHR(g_dev, &wait, 0));
  CHECK(vkGetSemaphoreCounterValueKHR(g_dev, sem[0], &value));
  require(value == targets[0], "KHR query after core signal");

  VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  VkEvent event, reset;
  CHECK(vkCreateEvent(g_dev, &eci, nullptr, &event));
  CHECK(vkCreateEvent(g_dev, &eci, nullptr, &reset));
  CHECK(vkSetEvent(g_dev, reset));
  require(vkGetEventStatus(g_dev, reset) == VK_EVENT_SET, "host event signal");
  // Distinct nonzero offsets and lengths exercise partial coherent maps
  // without relying on the driver's allocation padding or initial contents.
  constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  Buffer src = make_buffer(512, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host);
  Buffer dst = make_buffer(512, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
  uint8_t expected[244];
  for (size_t i = 0; i < sizeof(expected); ++i) expected[i] = uint8_t(i * 13 + 19);
  void* mapped = nullptr;
  if (map2) {
    auto map = reinterpret_cast<PFN_vkMapMemory2KHR>(gdpa(g_dev, "vkMapMemory2KHR"));
    auto unmap = reinterpret_cast<PFN_vkUnmapMemory2KHR>(gdpa(g_dev, "vkUnmapMemory2KHR"));
    require(map && unmap, "enabled KHR mapping functions");
    VkMemoryMapInfo info{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO, nullptr, 0, src.m, 4, 252};
    CHECK(map(g_dev, &info, &mapped));
    memcpy(mapped, expected, sizeof(expected));
    VkMemoryUnmapInfo release{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO, nullptr, 0, src.m};
    CHECK(unmap(g_dev, &release));
  } else {
    CHECK(vkMapMemory(g_dev, src.m, 4, 252, 0, &mapped));
    memcpy(mapped, expected, sizeof(expected));
    vkUnmapMemory(g_dev, src.m);
  }
  // Map [1,6) inside a larger allocation. Only [2,3) and [4,6) take
  // part in the transfer. The latter range ends at the mapping boundary.
  const VkDeviceSize unit = atom < 4 ? 4 : atom;
  constexpr auto visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
  Buffer upload = make_buffer(7 * unit, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, visible, true);
  Buffer result = make_buffer(7 * unit, VK_BUFFER_USAGE_TRANSFER_DST_BIT, visible, true);
  std::vector<uint8_t> pattern(size_t(3 * unit));
  for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = uint8_t(i * 7 + i / unit + 23);
  CHECK(vkMapMemory(g_dev, upload.m, unit, 5 * unit, 0, &mapped));
  auto* bytes = static_cast<uint8_t*>(mapped);
  memcpy(bytes + unit, pattern.data(), size_t(unit));
  memcpy(bytes + 3 * unit, pattern.data() + unit, size_t(2 * unit));
  VkMappedMemoryRange ranges[] = {
      {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, upload.m, 2 * unit, unit},
      {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, upload.m, 4 * unit, VK_WHOLE_SIZE}};
  CHECK(vkFlushMappedMemoryRanges(g_dev, 2, ranges));
  vkUnmapMemory(g_dev, upload.m);

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(g_dev, &pci, nullptr, &pool));
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(g_dev, &ai, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CHECK(vkBeginCommandBuffer(cmd, &begin));
  VkBufferCopy regions[] = {{2 * unit, 2 * unit, unit}, {4 * unit, 4 * unit, 2 * unit}};
  vkCmdCopyBuffer(cmd, upload.b, result.b, 2, regions);
  if (copy2) {
    auto copy = reinterpret_cast<PFN_vkCmdCopyBuffer2KHR>(gdpa(g_dev, "vkCmdCopyBuffer2KHR"));
    require(copy != nullptr, "enabled KHR copy command");
    VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2, nullptr, 4, 8, sizeof(expected)};
    VkCopyBufferInfo2 info{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2, nullptr, src.b, dst.b, 1, &region};
    copy(cmd, &info);
  } else {
    VkBufferCopy region{4, 8, sizeof(expected)};
    vkCmdCopyBuffer(cmd, src.b, dst.b, 1, &region);
  }
  VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dependency.memoryBarrierCount = 1;
  dependency.pMemoryBarriers = &memory;
  vkCmdSetEvent2KHR(cmd, event, &dependency);
  vkCmdWaitEvents2KHR(cmd, 1, &event, &dependency);
  vkCmdResetEvent2KHR(cmd, reset, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
  memory.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  memory.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  memory.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  memory.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  vkCmdPipelineBarrier2KHR(cmd, &dependency);
  CHECK(vkEndCommandBuffer(cmd));

  // A KHR submission must advance the fence, event and timeline on every
  // member, even if the application waits through core entry points.
  ++targets[1];
  VkSemaphoreSubmitInfo next{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, sem[1], targets[1],
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
  VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 1};
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &command;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &next;
  CHECK(vkQueueSubmit2KHR(queue, 1, &submit, fences[1]));
  CHECK(vkWaitForFences(g_dev, 2, fences, VK_FALSE, 5'000'000'000ull));
  CHECK(vkWaitSemaphores(g_dev, &wait, 0));
  CHECK(vkGetFenceStatus(g_dev, fences[1]));
  CHECK(vkQueueWaitIdle(queue));
  CHECK(vkMapMemory(g_dev, dst.m, 8, sizeof(expected), 0, &mapped));
  require(memcmp(mapped, expected, sizeof(expected)) == 0, "partial mapping readback");
  vkUnmapMemory(g_dev, dst.m);
  CHECK(vkMapMemory(g_dev, result.m, unit, 5 * unit, 0, &mapped));
  for (auto& range : ranges) range.memory = result.m;
  CHECK(vkInvalidateMappedMemoryRanges(g_dev, 2, ranges));
  bytes = static_cast<uint8_t*>(mapped);
  require(!memcmp(bytes + unit, pattern.data(), size_t(unit)), "explicit invalidation size");
  require(!memcmp(bytes + 3 * unit, pattern.data() + unit, size_t(2 * unit)), "whole mapped tail");
  vkUnmapMemory(g_dev, result.m);
  auto memory_kind = [](const Buffer& b) {
    return b.properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ? "coherent" : "noncoherent";
  };
  printf("Mapped range checks passed (unit %llu, source %s, destination %s)\n",
         (unsigned long long)unit, memory_kind(upload), memory_kind(result));
  require(vkGetEventStatus(g_dev, event) == VK_EVENT_SET, "KHR device event signal");
  require(vkGetEventStatus(g_dev, reset) == VK_EVENT_RESET, "KHR device event reset");
  CHECK(vkResetEvent(g_dev, event));
  require(vkGetEventStatus(g_dev, event) == VK_EVENT_RESET, "host event reset");
  vkFreeCommandBuffers(g_dev, pool, 1, &cmd);
  vkDestroyCommandPool(g_dev, pool, nullptr);
  for (Buffer* b : {&src, &dst, &upload, &result}) {
    vkDestroyBuffer(g_dev, b->b, nullptr);
    vkFreeMemory(g_dev, b->m, nullptr);
  }
  vkDestroyEvent(g_dev, reset, nullptr);
  vkDestroyEvent(g_dev, event, nullptr);
  for (auto f : fences) vkDestroyFence(g_dev, f, nullptr);
  for (auto s : sem) vkDestroySemaphore(g_dev, s, nullptr);
  printf("Queue, fence, event and timeline checks passed\n");
}

int main(int argc, char** argv) {
  int frames = 120;
  bool sync = false;
  const char* want = nullptr;  // --gpu NAME: first device whose name contains NAME
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--sync")) sync = true;
    else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) want = argv[++i];
  }
  constexpr uint32_t W = 256, H = 256, TEX = 64, GRID = 12;

  HMODULE vk = LoadLibraryW(L"vulkan-1.dll");
  if (!vk) {
    fprintf(stderr, "vulkan-1.dll not found\n");
    return 1;
  }
  gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(vk, "vkGetInstanceProcAddr"));
#define LOADI(n) n = reinterpret_cast<PFN_##n>(gipa(inst, #n))
  VkInstance inst = VK_NULL_HANDLE;
  LOADI(vkCreateInstance);
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "vk_spin", 1, nullptr, 0, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
  CHECK(vkCreateInstance(&ici, nullptr, &inst));
  LOADI(vkEnumeratePhysicalDevices);
  LOADI(vkGetPhysicalDeviceProperties);
  LOADI(vkGetPhysicalDeviceQueueFamilyProperties);
  LOADI(vkGetPhysicalDeviceMemoryProperties);
  LOADI(vkEnumerateDeviceExtensionProperties);
  LOADI(vkCreateDevice);
  LOADI(vkDestroyInstance);
  gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));

  uint32_t n = 0;
  CHECK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
  if (!n) {
    fprintf(stderr, "No Vulkan physical devices\n");
    return 1;
  }
  std::vector<VkPhysicalDevice> pds(n);
  CHECK(vkEnumeratePhysicalDevices(inst, &n, pds.data()));
  pds.resize(n);
  require(!pds.empty(), "empty physical device list");
  if (sync) check_instances(vk, ici, inst, pds);
  VkPhysicalDeviceProperties props{};
  for (auto pd : pds) {
    vkGetPhysicalDeviceProperties(pd, &props);
    if (want ? strstr(props.deviceName, want) != nullptr : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      g_pd = pd;
      break;
    }
  }
  if (!g_pd && want) {
    fprintf(stderr, "Requested GPU not found: %s\n", want);
    return 1;
  }
  if (!g_pd) g_pd = pds[0], vkGetPhysicalDeviceProperties(g_pd, &props);
  printf("GPU: %s\n", props.deviceName);
  vkGetPhysicalDeviceMemoryProperties(g_pd, &g_mem);
  vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &n, nullptr);
  std::vector<VkQueueFamilyProperties> fams(n);
  vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &n, fams.data());
  uint32_t qf = 0;
  while (qf < n && !(fams[qf].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++qf;
  if (qf == n) {
    fprintf(stderr, "The selected GPU has no graphics queue\n");
    return 1;
  }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf, 1, &prio};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci};
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
                                                     nullptr, VK_TRUE};
  VkPhysicalDeviceSynchronization2Features sync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
                                                 &timeline, VK_TRUE};
  std::vector<const char*> extensions{VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,
                                      VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME};
  bool map2 = false, copy2 = false, template_khr = false;
  if (sync) {
    uint32_t count = 0;
    CHECK(vkEnumerateDeviceExtensionProperties(g_pd, nullptr, &count, nullptr));
    std::vector<VkExtensionProperties> available(count);
    CHECK(vkEnumerateDeviceExtensionProperties(g_pd, nullptr, &count, available.data()));
    auto enable = [&](const char* name) {
      for (const auto& ext : available) {
        if (strcmp(ext.extensionName, name)) continue;
        extensions.push_back(name);
        return true;
      }
      return false;
    };
    map2 = enable(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
    copy2 = enable(VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME);
    template_khr = enable(VK_KHR_DESCRIPTOR_UPDATE_TEMPLATE_EXTENSION_NAME);
    printf("Optional KHR paths: map_memory2=%d copy_commands2=%d descriptor_update_template=%d\n",
           int(map2), int(copy2), int(template_khr));
    dci.pNext = &sync2;
    dci.enabledExtensionCount = uint32_t(extensions.size());
    dci.ppEnabledExtensionNames = extensions.data();
  }
  CHECK(vkCreateDevice(g_pd, &dci, nullptr, &g_dev));
#define LOADD(n) n = reinterpret_cast<PFN_##n>(gdpa(g_dev, #n))
  LOADD(vkGetDeviceQueue); LOADD(vkDestroyDevice); LOADD(vkCreateBuffer); LOADD(vkDestroyBuffer);
  LOADD(vkGetBufferMemoryRequirements); LOADD(vkAllocateMemory); LOADD(vkFreeMemory); LOADD(vkBindBufferMemory);
  LOADD(vkMapMemory); LOADD(vkUnmapMemory); LOADD(vkCreateImage); LOADD(vkDestroyImage);
  LOADD(vkGetImageMemoryRequirements); LOADD(vkBindImageMemory); LOADD(vkCreateImageView); LOADD(vkDestroyImageView);
  LOADD(vkCreateSampler); LOADD(vkDestroySampler); LOADD(vkCreateRenderPass); LOADD(vkDestroyRenderPass);
  LOADD(vkCreateFramebuffer); LOADD(vkDestroyFramebuffer); LOADD(vkCreateShaderModule); LOADD(vkDestroyShaderModule);
  LOADD(vkCreateDescriptorSetLayout); LOADD(vkDestroyDescriptorSetLayout); LOADD(vkCreatePipelineLayout);
  LOADD(vkDestroyPipelineLayout); LOADD(vkCreateGraphicsPipelines); LOADD(vkDestroyPipeline);
  LOADD(vkCreateDescriptorPool); LOADD(vkDestroyDescriptorPool); LOADD(vkAllocateDescriptorSets);
  LOADD(vkCreateDescriptorUpdateTemplate); LOADD(vkDestroyDescriptorUpdateTemplate);
  LOADD(vkUpdateDescriptorSetWithTemplate); LOADD(vkCreateCommandPool); LOADD(vkDestroyCommandPool);
  LOADD(vkAllocateCommandBuffers); LOADD(vkBeginCommandBuffer); LOADD(vkEndCommandBuffer);
  LOADD(vkResetCommandBuffer); LOADD(vkCmdPipelineBarrier); LOADD(vkCmdCopyBuffer); LOADD(vkCmdCopyBufferToImage);
  LOADD(vkCmdCopyImageToBuffer); LOADD(vkCmdBeginRenderPass); LOADD(vkCmdEndRenderPass); LOADD(vkCmdBindPipeline);
  LOADD(vkCmdBindDescriptorSets); LOADD(vkCmdBindVertexBuffers); LOADD(vkCmdPushConstants); LOADD(vkCmdDraw);
  LOADD(vkCreateFence); LOADD(vkDestroyFence); LOADD(vkResetFences); LOADD(vkWaitForFences); LOADD(vkQueueSubmit);
  LOADD(vkDeviceWaitIdle);
  VkQueue q;
  vkGetDeviceQueue(g_dev, qf, 0, &q);
  if (sync) {
    LOADI(vkCmdPipelineBarrier2KHR);
    require(vkCmdPipelineBarrier2KHR != nullptr, "instance vkCmdPipelineBarrier2KHR");
    check_sync(inst, q, qf, map2, copy2, props.limits.nonCoherentAtomSize);
    LOADD(vkCmdPipelineBarrier2KHR);
    require(vkCmdPipelineBarrier2KHR != nullptr, "device vkCmdPipelineBarrier2KHR");
    if (template_khr) {
      vkCreateDescriptorUpdateTemplate =
          reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplateKHR>(gdpa(g_dev, "vkCreateDescriptorUpdateTemplateKHR"));
      auto update = gdpa(g_dev, "vkUpdateDescriptorSetWithTemplateKHR");
      vkUpdateDescriptorSetWithTemplate = reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplateKHR>(update);
      if (!vkCreateDescriptorUpdateTemplate || !vkUpdateDescriptorSetWithTemplate) {
        fprintf(stderr, "Missing KHR descriptor template entry points\n");
        return 1;
      }
    }
  }

  constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  constexpr VkMemoryPropertyFlags kLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

  // Geometry: GRID x GRID small quads with texture coordinates.
  std::vector<float> verts;
  for (uint32_t y = 0; y < GRID; ++y)
    for (uint32_t x = 0; x < GRID; ++x) {
      float x0 = -1 + 2.0f * x / GRID, y0 = -1 + 2.0f * y / GRID, s = 1.6f / GRID;
      float u0 = float(x) / GRID, v0 = float(y) / GRID, t = 1.0f / GRID;
      float q6[6][4] = {{x0, y0, u0, v0}, {x0 + s, y0, u0 + t, v0}, {x0, y0 + s, u0, v0 + t},
                        {x0 + s, y0, u0 + t, v0}, {x0 + s, y0 + s, u0 + t, v0 + t}, {x0, y0 + s, u0, v0 + t}};
      for (auto& v : q6) verts.insert(verts.end(), v, v + 4);
    }
  const VkDeviceSize vb_size = verts.size() * sizeof(float);
  std::vector<uint8_t> texels(TEX * TEX * 4);
  for (uint32_t i = 0; i < TEX * TEX; ++i) {
    uint32_t x = i % TEX, y = i / TEX;
    texels[i * 4 + 0] = uint8_t(x * 4);
    texels[i * 4 + 1] = uint8_t(y * 4);
    texels[i * 4 + 2] = uint8_t(((x / 8 + y / 8) & 1) ? 255 : 40);
    texels[i * 4 + 3] = 255;
  }

  Buffer vb = make_buffer(vb_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, kLocal);
  Buffer staging = make_buffer(vb_size + texels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHost);
  Buffer ubo = make_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, kHost);
  Buffer readback = make_buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHost);
  void* p = nullptr;
  CHECK(vkMapMemory(g_dev, staging.m, 0, VK_WHOLE_SIZE, 0, &p));
  memcpy(p, verts.data(), size_t(vb_size));
  memcpy(static_cast<char*>(p) + vb_size, texels.data(), texels.size());
  vkUnmapMemory(g_dev, staging.m);
  float* uptr = nullptr;  // persistently mapped
  CHECK(vkMapMemory(g_dev, ubo.m, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&uptr)));

  auto make_image = [&](uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage* img, VkDeviceMemory* mem,
                        VkImageView* view) {
    VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D;
    ic.format = VK_FORMAT_R8G8B8A8_UNORM;
    ic.extent = {w, h, 1};
    ic.mipLevels = ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT;
    ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = usage;
    CHECK(vkCreateImage(g_dev, &ic, nullptr, img));
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(g_dev, *img, &r);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, r.size, mem_type(r.memoryTypeBits, kLocal)};
    CHECK(vkAllocateMemory(g_dev, &ai, nullptr, mem));
    CHECK(vkBindImageMemory(g_dev, *img, *mem, 0));
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, *img, VK_IMAGE_VIEW_TYPE_2D,
                             VK_FORMAT_R8G8B8A8_UNORM};
    vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    CHECK(vkCreateImageView(g_dev, &vc, nullptr, view));
  };
  VkImage color, tex;
  VkDeviceMemory color_m, tex_m;
  VkImageView color_v, tex_v;
  make_image(W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &color, &color_m, &color_v);
  make_image(TEX, TEX, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &tex, &tex_m, &tex_v);
  VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
  sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  VkSampler sampler;
  CHECK(vkCreateSampler(g_dev, &sc, nullptr, &sampler));

  VkAttachmentDescription att{0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
                              VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                              VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
  VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkSubpassDescription sub{0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, nullptr, 1, &ref};
  VkSubpassDependency to_copy{0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT};
  VkRenderPassCreateInfo rpc{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sub, 1, &to_copy};
  VkRenderPass rp;
  CHECK(vkCreateRenderPass(g_dev, &rpc, nullptr, &rp));
  VkFramebufferCreateInfo fc{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, rp, 1, &color_v, W, H, 1};
  VkFramebuffer fb;
  CHECK(vkCreateFramebuffer(g_dev, &fc, nullptr, &fb));

  VkDescriptorSetLayoutBinding binds[2] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT}};
  VkDescriptorSetLayoutCreateInfo dlc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, binds};
  VkDescriptorSetLayout dsl;
  CHECK(vkCreateDescriptorSetLayout(g_dev, &dlc, nullptr, &dsl));
  VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
  VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
  VkPipelineLayout pl;
  CHECK(vkCreatePipelineLayout(g_dev, &plc, nullptr, &pl));

  VkShaderModule vs, fs;
  VkShaderModuleCreateInfo smc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(kSpinVert), kSpinVert};
  CHECK(vkCreateShaderModule(g_dev, &smc, nullptr, &vs));
  smc.codeSize = sizeof(kSpinFrag);
  smc.pCode = kSpinFrag;
  CHECK(vkCreateShaderModule(g_dev, &smc, nullptr, &fs));
  VkPipelineShaderStageCreateInfo st[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main"}};
  VkVertexInputBindingDescription vbd{0, 16, VK_VERTEX_INPUT_RATE_VERTEX};
  VkVertexInputAttributeDescription vad[2] = {{0, 0, VK_FORMAT_R32G32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32_SFLOAT, 8}};
  VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1,
                                          &vbd, 2, vad};
  VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
                                            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
  VkViewport vp{0, 0, float(W), float(H), 0, 1};
  VkRect2D sci{{0, 0}, {W, H}};
  VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1,
                                        &sci};
  VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState cba{};
  cba.colorWriteMask = 0xF;
  VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount = 1;
  cb.pAttachments = &cba;
  VkGraphicsPipelineCreateInfo gpc{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gpc.stageCount = 2;
  gpc.pStages = st;
  gpc.pVertexInputState = &vi;
  gpc.pInputAssemblyState = &ia;
  gpc.pViewportState = &vps;
  gpc.pRasterizationState = &rs;
  gpc.pMultisampleState = &ms;
  gpc.pColorBlendState = &cb;
  gpc.layout = pl;
  gpc.renderPass = rp;
  VkPipeline pipe;
  if (sync) {
    VkGraphicsPipelineCreateInfo batch[] = {gpc, gpc};
    VkPipelineRasterizationStateCreateInfo other = rs;
    other.cullMode = VK_CULL_MODE_FRONT_AND_BACK;
    batch[0].pRasterizationState = &other;
    VkPipeline pipes[2]{};
    CHECK(vkCreateGraphicsPipelines(g_dev, VK_NULL_HANDLE, 2, batch, nullptr, pipes));
    vkDestroyPipeline(g_dev, pipes[0], nullptr);
    pipe = pipes[1];
  } else {
    CHECK(vkCreateGraphicsPipelines(g_dev, VK_NULL_HANDLE, 1, &gpc, nullptr, &pipe));
  }

  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
  VkDescriptorPoolCreateInfo dpc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, ps};
  if (sync) {
    dpc.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpc.maxSets = ps[0].descriptorCount = ps[1].descriptorCount = 2;
  }
  VkDescriptorPool dp;
  CHECK(vkCreateDescriptorPool(g_dev, &dpc, nullptr, &dp));
  if (sync) {
    auto release = reinterpret_cast<PFN_vkFreeDescriptorSets>(gdpa(g_dev, "vkFreeDescriptorSets"));
    auto reset = reinterpret_cast<PFN_vkResetDescriptorPool>(gdpa(g_dev, "vkResetDescriptorPool"));
    if (!release || !reset) return 1;
    VkDescriptorSetLayout layouts[] = {dsl, dsl};
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 2, layouts};
    VkDescriptorSet sets[2];
    CHECK(vkAllocateDescriptorSets(g_dev, &alloc, sets));
    CHECK(release(g_dev, dp, 1, sets));
    CHECK(reset(g_dev, dp, 0));
  }
  VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
  VkDescriptorSet set;
  CHECK(vkAllocateDescriptorSets(g_dev, &dsa, &set));
  // Deliberately store the entries out of order with a gap. The shadow
  // template packs them in binding order, independently of this layout.
  struct {
    VkDescriptorImageInfo img;
    uint64_t padding;
    VkDescriptorBufferInfo ub;
  } tdata{{sampler, tex_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}, 0, {ubo.b, 0, 32}};
  VkDescriptorUpdateTemplateEntry te[2] = {
      {0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, offsetof(decltype(tdata), ub), sizeof(VkDescriptorBufferInfo)},
      {1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, offsetof(decltype(tdata), img),
       sizeof(VkDescriptorImageInfo)}};
  VkDescriptorUpdateTemplateCreateInfo tci{VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO};
  tci.descriptorUpdateEntryCount = 2;
  tci.pDescriptorUpdateEntries = te;
  tci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
  tci.descriptorSetLayout = dsl;
  VkDescriptorUpdateTemplate tmpl;
  CHECK(vkCreateDescriptorUpdateTemplate(g_dev, &tci, nullptr, &tmpl));
  vkUpdateDescriptorSetWithTemplate(g_dev, set, tmpl, &tdata);

  VkCommandPoolCreateInfo cpc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                              VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(g_dev, &cpc, nullptr, &pool));
  VkCommandBufferAllocateInfo cba_i{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                    VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(g_dev, &cba_i, &cmd));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  CHECK(vkCreateFence(g_dev, &fci, nullptr, &fence));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                              VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
  auto submit = [&] {
    CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    CHECK(vkQueueSubmit(q, 1, &si, fence));
    CHECK(vkWaitForFences(g_dev, 1, &fence, VK_TRUE, sync ? 10'000'000'000ull : UINT64_MAX));
    CHECK(vkResetFences(g_dev, 1, &fence));
    CHECK(vkResetCommandBuffer(cmd, 0));
  };

  // One-time upload of the vertex buffer and the texture.
  CHECK(vkBeginCommandBuffer(cmd, &bi));
  VkBufferCopy bc{0, 0, vb_size};
  vkCmdCopyBuffer(cmd, staging.b, vb.b, 1, &bc);
  VkMemoryBarrier to_vertex{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0,
                       1, &to_vertex, 0, nullptr, 0, nullptr);
  barrier(cmd, tex, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkBufferImageCopy bic{vb_size, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {TEX, TEX, 1}};
  vkCmdCopyBufferToImage(cmd, staging.b, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
  barrier(cmd, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  submit();

  uint64_t run_hash = 1469598103934665603ull, last = 0;
  LARGE_INTEGER f0, f1, freq;
  QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&f0);
  for (int f = 0; f < frames; ++f) {
    float a = 0.05f * f;
    float ud[8] = {std::cos(a), std::sin(a), float(f), 0, 0.1f * std::sin(0.3f * f), 0.1f * std::cos(0.2f * f), 0, 0};
    memcpy(uptr, ud, sizeof(ud));
    CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkClearValue clear{};
    clear.color = {{0.1f, 0.1f * (f % 8), 0.3f, 1.0f}};
    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, rp, fb, {{0, 0}, {W, H}}, 1, &clear};
    vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &set, 0, nullptr);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb.b, &off);
    float tint[4] = {1.0f, 0.5f + 0.5f * float(f % 2), 1.0f, 1.0f};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, tint);
    vkCmdDraw(cmd, uint32_t(verts.size() / 4), 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    VkBufferImageCopy rc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {W, H, 1}};
    vkCmdCopyImageToBuffer(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.b, 1, &rc);
    VkMemoryBarrier to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &to_host, 0, nullptr, 0, nullptr);
    submit();
    void* rp_ptr = nullptr;
    // Exclude any padding required by a member's allocation alignment.
    CHECK(vkMapMemory(g_dev, readback.m, 0, W * H * 4, 0, &rp_ptr));
    uint64_t h = 1469598103934665603ull;
    auto* px = static_cast<const uint8_t*>(rp_ptr);
    for (uint32_t i = 0; i < W * H * 4; ++i) h = (h ^ px[i]) * 1099511628211ull;
    vkUnmapMemory(g_dev, readback.m);
    run_hash = (run_hash ^ h) * 1099511628211ull;
    last = h;
  }
  QueryPerformanceCounter(&f1);
  double elapsed = 1000.0 * double(f1.QuadPart - f0.QuadPart) / double(freq.QuadPart);
  printf("Rendered %d frames in %.1f ms; last frame hash %016llx; run hash %016llx\n", frames, elapsed,
         (unsigned long long)last, (unsigned long long)run_hash);

  CHECK(vkDeviceWaitIdle(g_dev));
  vkUnmapMemory(g_dev, ubo.m);
  vkDestroyFence(g_dev, fence, nullptr);
  vkDestroyCommandPool(g_dev, pool, nullptr);
  vkDestroyDescriptorUpdateTemplate(g_dev, tmpl, nullptr);
  vkDestroyDescriptorPool(g_dev, dp, nullptr);
  vkDestroyPipeline(g_dev, pipe, nullptr);
  vkDestroyShaderModule(g_dev, vs, nullptr);
  vkDestroyShaderModule(g_dev, fs, nullptr);
  vkDestroyPipelineLayout(g_dev, pl, nullptr);
  vkDestroyDescriptorSetLayout(g_dev, dsl, nullptr);
  vkDestroyFramebuffer(g_dev, fb, nullptr);
  vkDestroyRenderPass(g_dev, rp, nullptr);
  vkDestroySampler(g_dev, sampler, nullptr);
  vkDestroyImageView(g_dev, color_v, nullptr);
  vkDestroyImageView(g_dev, tex_v, nullptr);
  vkDestroyImage(g_dev, color, nullptr);
  vkDestroyImage(g_dev, tex, nullptr);
  vkFreeMemory(g_dev, color_m, nullptr);
  vkFreeMemory(g_dev, tex_m, nullptr);
  for (Buffer* b : {&vb, &staging, &ubo, &readback}) {
    vkDestroyBuffer(g_dev, b->b, nullptr);
    vkFreeMemory(g_dev, b->m, nullptr);
  }
  vkDestroyDevice(g_dev, nullptr);
  vkDestroyInstance(inst, nullptr);
  return 0;
}
