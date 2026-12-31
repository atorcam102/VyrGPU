// Match queue families once, before creating a member device.
#pragma once

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <vector>

namespace vyrvk {

inline VkQueueFlags queue_capabilities(VkQueueFlags flags) {
  // Graphics and compute queues implicitly support transfer operations.
  if (flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) flags |= VK_QUEUE_TRANSFER_BIT;
  return flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT |
                  VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR);
}

// Two independently synchronized application queues must never alias the
// same member queue. Keep each requested family's indices and flags intact.
// Prefer exact matches, then allow a superset. A later, more constrained
// family can displace an earlier one if it has another compatible candidate.
inline std::vector<uint32_t> match_families(const std::vector<VkQueueFamilyProperties>& primary,
                                            const std::vector<VkQueueFamilyProperties>& member,
                                            const VkDeviceCreateInfo& ci) {
  std::vector<uint32_t> counts(primary.size()), mapping(primary.size(), UINT32_MAX);
  std::vector<VkQueueFlags> required(primary.size());
  for (uint32_t i = 0; i < primary.size(); ++i) required[i] = queue_capabilities(primary[i].queueFlags);
  for (uint32_t i = 0; i < ci.queueCreateInfoCount; ++i) {
    const auto& q = ci.pQueueCreateInfos[i];
    if (q.queueFamilyIndex >= primary.size() || !q.queueCount) return {};
    auto& count = counts[q.queueFamilyIndex];
    if (q.queueCount > primary[q.queueFamilyIndex].queueCount - count) return {};
    count += q.queueCount;
    if (q.flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) required[q.queueFamilyIndex] |= VK_QUEUE_PROTECTED_BIT;
  }
  std::vector<uint32_t> owner(member.size(), UINT32_MAX);
  std::vector<bool> visited(member.size());
  auto place = [&](auto&& self, uint32_t i) -> bool {
    for (int pass = 0; pass < 2; ++pass) {
      for (uint32_t j = 0; j < member.size(); ++j) {
        if (visited[j] || counts[i] > member[j].queueCount) continue;
        auto have = queue_capabilities(member[j].queueFlags) | (member[j].queueFlags & VK_QUEUE_PROTECTED_BIT);
        if ((have & required[i]) != required[i]) continue;
        if (!pass && queue_capabilities(have) != queue_capabilities(required[i])) continue;
        visited[j] = true;
        if (owner[j] != UINT32_MAX && !self(self, owner[j])) continue;
        owner[j] = i;
        mapping[i] = j;
        return true;
      }
    }
    return false;
  };
  for (uint32_t i = 0; i < primary.size(); ++i) {
    if (!counts[i]) continue;
    std::fill(visited.begin(), visited.end(), false);
    if (!place(place, i)) return {};
  }
  // Preserve translations for unrequested families mentioned by objects
  // such as buffers with concurrent sharing. They consume no queue slots.
  for (uint32_t i = 0; i < primary.size(); ++i) {
    if (counts[i]) continue;
    for (uint32_t j = 0; j < member.size(); ++j) {
      if ((queue_capabilities(member[j].queueFlags) & required[i]) != required[i]) continue;
      mapping[i] = j;
      break;
    }
  }
  return mapping;
}

// Families without queues can coincide on the member or be absent. Vulkan
// requires unique, valid indices even for entries the application never uses.
inline void translate_sharing(const std::vector<uint32_t>& mapping, VkSharingMode& mode, uint32_t& count,
                              const uint32_t*& families, uint32_t* scratch) {
  if (mode != VK_SHARING_MODE_CONCURRENT) return;
  uint32_t used = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (families[i] >= mapping.size()) continue;
    const uint32_t f = mapping[families[i]];
    if (f != UINT32_MAX && std::find(scratch, scratch + used, f) == scratch + used) scratch[used++] = f;
  }
  if (used < 2) mode = VK_SHARING_MODE_EXCLUSIVE;
  count = used < 2 ? 0 : used;
  families = count ? scratch : nullptr;
}

}  // namespace vyrvk
