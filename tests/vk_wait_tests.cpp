// Deterministic checks for Vulkan mirror helpers.
#define VK_NO_PROTOTYPES
#include "vk_descriptors.h"
#include "vk_queues.h"
#include "vk_wait.h"

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using vyrvk::wait_mirrored;

struct Budget {
  uint64_t ns;
  uint64_t remaining() const { return ns; }
};

static void require(bool ok, const char* what) {
  if (!ok) {
    fprintf(stderr, "Failed: %s\n", what);
    exit(1);
  }
}

static void check_families() {
  VkQueueFamilyProperties graphics{}, compute{}, transfer{};
  graphics.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
  compute.queueFlags = VK_QUEUE_COMPUTE_BIT;
  transfer.queueFlags = VK_QUEUE_TRANSFER_BIT;
  graphics.queueCount = compute.queueCount = transfer.queueCount = 1;
  VkDeviceQueueCreateInfo queues[2]{};
  queues[0].queueCount = queues[1].queueCount = 1;
  queues[1].queueFamilyIndex = 1;
  VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 2, queues};
  auto map = vyrvk::match_families({transfer, graphics}, {graphics, compute}, ci);
  require(map == std::vector<uint32_t>{1, 0}, "keep distinct queues when a transfer family is missing");
  map = vyrvk::match_families({transfer, graphics}, {graphics, transfer}, ci);
  require(map == std::vector<uint32_t>{1, 0}, "prefer exact family capabilities");
  require(vyrvk::match_families({transfer, graphics}, {graphics}, ci).empty(), "reject queue aliasing");
  ci.queueCreateInfoCount = 1;
  auto large = graphics;
  large.queueCount = queues[0].queueCount = 65;
  require(vyrvk::match_families({large}, {graphics}, ci).empty(), "do not clamp queue indices");
  require(vyrvk::match_families({large}, {large}, ci).size() == 1, "preserve all requested queues");
  queues[0].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
  require(vyrvk::match_families({large}, {large}, ci).empty(), "protected queue needs a protected family");

  const uint32_t shared[] = {0, 1, 2, 3};
  uint32_t scratch[4];
  const uint32_t* families = shared;
  auto mode = VK_SHARING_MODE_CONCURRENT;
  uint32_t count = 4;
  vyrvk::translate_sharing({2, 2, UINT32_MAX, 0}, mode, count, families, scratch);
  require(mode == VK_SHARING_MODE_CONCURRENT && count == 2 && families[0] == 2 && families[1] == 0,
          "keep only distinct member families");
  families = shared;
  count = 3;
  vyrvk::translate_sharing({2, 2, UINT32_MAX}, mode, count, families, scratch);
  require(mode == VK_SHARING_MODE_EXCLUSIVE && !count && !families, "one member family needs no sharing list");
}

static void check_templates() {
  vyrvk::TemplateLayout layout;
  VkDescriptorUpdateTemplateEntry texel{0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0, 0};
  require(layout.append(texel) && layout.bytes == sizeof(VkBufferView), "only one handle in a texel entry");
  texel.descriptorCount = 3;
  require(layout.append(texel) && layout.sources[1].stride == 0 &&
              layout.entries[1].offset == sizeof(VkBufferView) && layout.entries[1].stride == sizeof(VkBufferView),
          "reuse the input without translating an already translated handle");
  VkDescriptorUpdateTemplateEntry block{1, 0, 4, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 64, SIZE_MAX};
  require(layout.append(block) && layout.sources.back().stride == 1, "inline data ignores stride");
  VkDescriptorUpdateTemplateEntry buffer{2, 0, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256, 64};
  require(layout.append(buffer) && layout.entries.back().offset % alignof(VkDescriptorBufferInfo) == 0 &&
              layout.entries.back().stride == sizeof(VkDescriptorBufferInfo),
          "align each compact array while preserving the original stride");
  buffer.offset = SIZE_MAX - 1;
  require(!layout.append(buffer), "reject an overflowing descriptor offset");
  buffer.offset = 0;
  buffer.stride = SIZE_MAX;
  require(!layout.append(buffer), "reject an overflowing descriptor stride");
}

static void check_presentation() {
  int tokens[2]{};
  VkFence a = reinterpret_cast<VkFence>(&tokens[0]), b = reinterpret_cast<VkFence>(&tokens[1]);
  VkFence fences[] = {VK_NULL_HANDLE, a, VK_NULL_HANDLE, b};
  VkSwapchainPresentFenceInfoEXT completion{VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT, nullptr, 4, fences};
  VkPresentIdKHR ids{VK_STRUCTURE_TYPE_PRESENT_ID_KHR, &completion};
  VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, &ids};
  require(vyrvk::present_fences(info) == &completion, "find EXT fences behind another present structure");
  ids.pNext = nullptr;
  require(!vyrvk::present_fences(info), "presentation without fences");
  require(vyrvk::present_enqueued(VK_SUCCESS) && vyrvk::present_enqueued(VK_SUBOPTIMAL_KHR) &&
              vyrvk::present_enqueued(VK_ERROR_OUT_OF_DATE_KHR) && vyrvk::present_enqueued(VK_ERROR_SURFACE_LOST_KHR) &&
              vyrvk::present_enqueued(VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) &&
              vyrvk::present_enqueued(VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT),
          "surface errors can occur after submission");
  require(!vyrvk::present_enqueued(VK_ERROR_OUT_OF_HOST_MEMORY) &&
              !vyrvk::present_enqueued(VK_ERROR_OUT_OF_DEVICE_MEMORY) &&
              !vyrvk::present_enqueued(VK_ERROR_DEVICE_LOST),
          "do not consume waits after a failed submission");

  VkSubmitInfo waits{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  waits.waitSemaphoreCount = 1;
  using Call = std::pair<const VkSubmitInfo*, VkFence>;
  std::vector<Call> calls;
  auto submit = [&](const VkSubmitInfo* batch, VkFence fence) {
    calls.emplace_back(batch, fence);
    return VK_SUCCESS;
  };
  require(vyrvk::submit_present_sync(waits, 4, fences, submit) == VK_SUCCESS &&
              calls == std::vector<Call>{{&waits, a}, {nullptr, b}},
          "one binary wait followed by the other present fence");
  calls.clear();
  require(vyrvk::submit_present_sync(waits, 1, fences, submit) == VK_SUCCESS &&
              calls == std::vector<Call>{{&waits, VK_NULL_HANDLE}},
          "wait without a present fence");
  calls.clear();
  waits.waitSemaphoreCount = 0;
  require(vyrvk::submit_present_sync(waits, 0, nullptr, submit) == VK_SUCCESS && calls.empty(),
          "no empty submission needed");
  require(vyrvk::submit_present_sync(waits, 4, fences, submit) == VK_SUCCESS &&
              calls == std::vector<Call>{{nullptr, a}, {nullptr, b}},
          "signal present fences even without semaphores");
  int attempts = 0;
  auto fail = [&](const VkSubmitInfo*, VkFence) {
    ++attempts;
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  };
  require(vyrvk::submit_present_sync(waits, 4, fences, fail) == VK_ERROR_OUT_OF_DEVICE_MEMORY && attempts == 1,
          "stop on the first failed signal");
}

int main() {
  check_presentation();
  check_families();
  check_templates();
  // GPU0 finished A and GPU1 finished B. Neither logical object is ready.
  bool ready[2][2] = {{true, false}, {false, true}};
  auto poll = [&](int g, uint32_t i, uint32_t count, uint64_t ns) {
    require(ns == 0 && count == 1, "wait-any polls one object without blocking");
    return ready[g][i] ? VK_SUCCESS : VK_TIMEOUT;
  };
  require(wait_mirrored(2, 2, false, Budget{0}, poll) == VK_TIMEOUT, "crossed completions");

  // B finishes while the host is blocked on A. Recheck every candidate
  // before reporting a timeout, even when the last slice used the budget.
  Budget budget{500};
  auto progress = [&](int g, uint32_t i, uint32_t count, uint64_t ns) {
    if (!ns) return poll(g, i, count, ns);
    require(ns == budget.ns, "bounded wait-any");
    budget.ns = 0;
    ready[0][1] = true;
    return VK_TIMEOUT;
  };
  require(wait_mirrored(2, 2, false, budget, progress) == VK_SUCCESS, "second object wins");
  require(wait_mirrored(2, 2, false, Budget{0}, poll) == VK_SUCCESS, "second object already complete");

  budget.ns = 100;
  auto partial = [&](int g, uint32_t first, uint32_t count, uint64_t ns) {
    require(first == 0 && count == 2, "native wait-all batch");
    require(ns == (g == 0 ? 100 : 30), "one timeout across both GPUs");
    budget.ns = g == 0 ? 30 : 0;
    return g == 0 ? VK_SUCCESS : VK_TIMEOUT;
  };
  require(wait_mirrored(2, 2, true, budget, partial) == VK_TIMEOUT, "shared budget exhausted");

  auto lost = [](int g, uint32_t, uint32_t, uint64_t ns) {
    require(ns != UINT64_MAX, "do not block forever on the first GPU");
    return g == 0 ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
  };
  require(wait_mirrored(2, 1, false, Budget{UINT64_MAX}, lost) == VK_ERROR_DEVICE_LOST, "single-object loss");
  require(wait_mirrored(2, 2, false, Budget{UINT64_MAX}, lost) == VK_ERROR_DEVICE_LOST, "wait-any loss");
  puts("Mirrored wait checks passed");
}
