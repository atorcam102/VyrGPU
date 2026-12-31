// The application's descriptor template can contain gaps, repeated offsets,
// or several entries that read the same data. Give each member a compact,
// non-overlapping layout. Only the data named by an entry may be read.
#pragma once

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vyrvk {

inline size_t descriptor_size(VkDescriptorType type) {
  switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
    case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
    case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM:
      return sizeof(VkDescriptorImageInfo);
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(VkDescriptorBufferInfo);
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return sizeof(VkBufferView);
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return sizeof(VkAccelerationStructureKHR);
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_NV:
      return sizeof(VkAccelerationStructureNV);
    case VK_DESCRIPTOR_TYPE_TENSOR_ARM:
      return sizeof(VkTensorViewARM);
    case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 1;
    default:
      return 0;
  }
}

struct TemplateLayout {
  struct Source {
    size_t offset, stride;
  };
  std::vector<Source> sources;
  std::vector<VkDescriptorUpdateTemplateEntry> entries;
  size_t bytes = 0;

  bool append(VkDescriptorUpdateTemplateEntry entry) {
    const size_t elem = descriptor_size(entry.descriptorType);
    const size_t count = entry.descriptorCount;
    if (!elem || !count || bytes > SIZE_MAX - 7) return false;
    if (entry.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) entry.stride = 1;
    if (entry.offset > SIZE_MAX - elem ||
        (count > 1 && entry.stride > (SIZE_MAX - elem - entry.offset) / (count - 1))) return false;
    const size_t start = (bytes + 7) & ~size_t(7);
    if (count > (SIZE_MAX - start) / elem) return false;
    sources.push_back({entry.offset, entry.stride});
    entry.offset = start;
    entry.stride = elem;
    entries.push_back(entry);
    bytes = start + count * elem;
    return true;
  }
};

}  // namespace vyrvk
