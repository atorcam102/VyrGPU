// Host waits for one logical Vulkan device backed by independent queues.
#pragma once

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace vyrvk {

inline const VkSwapchainPresentFenceInfoKHR* present_fences(const VkPresentInfoKHR& info) {
  for (auto* p = static_cast<const VkBaseInStructure*>(info.pNext); p; p = p->pNext)
    if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR)
      return reinterpret_cast<const VkSwapchainPresentFenceInfoKHR*>(p);  // also the EXT alias
  return nullptr;
}

inline bool present_enqueued(VkResult r) {
  // WSI can reject an image after the queue operations have been accepted.
  return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR ||
         r == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT || r == VK_ERROR_SURFACE_LOST_KHR ||
         r == VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT;
}

// Each binary semaphore can be waited on once. The first non-null fence
// covers that wait, then later fences follow it on the same queue.
template <class Submit>
VkResult submit_present_sync(const VkSubmitInfo& waits, uint32_t count, const VkFence* fences, Submit submit) {
  const VkSubmitInfo* batch = waits.waitSemaphoreCount ? &waits : nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    if (!fences[i]) continue;
    VkResult r = submit(batch, fences[i]);
    if (r != VK_SUCCESS) return r;
    batch = nullptr;
  }
  return batch ? submit(batch, VK_NULL_HANDLE) : VK_SUCCESS;
}

struct WaitBudget {
  uint64_t timeout;
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

  uint64_t remaining() const {
    using namespace std::chrono;
    if (!timeout || timeout == UINT64_MAX) return timeout;
    // Subtract elapsed time instead of adding an unsigned timeout to a signed clock.
    uint64_t elapsed = duration_cast<nanoseconds>(steady_clock::now() - start).count();
    return elapsed < timeout ? timeout - elapsed : 0;
  }
};

// wait(gpu, first, count, ns) waits for a contiguous subset on one GPU.
// Keep native waits for the common single-object and wait-all cases.
template <class Budget, class Wait>
VkResult wait_mirrored(int members, uint32_t count, bool all, const Budget& budget, Wait wait) {
  if (all || count == 1) {
    // A long wait on one GPU must not hide device loss on another forever.
    constexpr uint64_t kCheckInterval = 100'000'000;
    for (;;) {
      bool ready = true;
      for (int g = 0; g < members; ++g) {
        uint64_t ns = ready ? std::min(budget.remaining(), kCheckInterval) : 0;
        VkResult r = wait(g, 0, count, ns);
        if (r == VK_TIMEOUT) ready = false;
        else if (r != VK_SUCCESS) return r;
      }
      if (ready) return VK_SUCCESS;
      if (!budget.remaining()) return VK_TIMEOUT;
    }
  }

  // Wait-any needs one index complete on *every* GPU. Independent native
  // wait-any calls could succeed for different indices. Block briefly on a
  // pending member between scans so other indices can still win the race.
  constexpr uint64_t kRescanInterval = 1'000'000;
  for (;;) {
    int pending = -1;
    uint32_t index = 0;
    for (uint32_t i = 0; i < count; ++i) {
      bool ready = true;
      for (int g = 0; g < members; ++g) {
        VkResult r = wait(g, i, 1, 0);
        if (r == VK_TIMEOUT) {
          ready = false;
          if (pending < 0) {
            pending = g;
            index = i;
          }
        } else if (r != VK_SUCCESS) {
          return r;
        }
      }
      if (ready) return VK_SUCCESS;
    }
    uint64_t ns = std::min(budget.remaining(), kRescanInterval);
    if (!ns) return VK_TIMEOUT;
    VkResult r = wait(pending, index, 1, ns);
    if (r != VK_SUCCESS && r != VK_TIMEOUT) return r;
  }
}

}  // namespace vyrvk
