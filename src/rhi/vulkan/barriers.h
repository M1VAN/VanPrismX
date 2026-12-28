#pragma once

#include <volk.h>

#include <span>

namespace vpx::rhi {

// Stateless Synchronization2 barrier builder. Always sets VK_QUEUE_FAMILY_IGNORED
// so callers never accidentally zero-initialize queue family indices to 0.
[[nodiscard]] constexpr VkImageMemoryBarrier2 MakeImageBarrier(
    VkImage image,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStageMask,
    VkAccessFlags2 srcAccessMask,
    VkPipelineStageFlags2 dstStageMask,
    VkAccessFlags2 dstAccessMask,
    VkImageSubresourceRange subresourceRange = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0u,
        .levelCount = 1u,
        .baseArrayLayer = 0u,
        .layerCount = 1u
    }
) noexcept {
    return VkImageMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = srcStageMask,
        .srcAccessMask = srcAccessMask,
        .dstStageMask = dstStageMask,
        .dstAccessMask = dstAccessMask,
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = subresourceRange
    };
}

inline void CmdImageBarriers(
    VkCommandBuffer cmd,
    std::span<const VkImageMemoryBarrier2> barriers
) noexcept {
    if (barriers.empty()) {
        return;
    }
    const VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
        .pImageMemoryBarriers = barriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

inline void CmdImageBarrier(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStageMask,
    VkAccessFlags2 srcAccessMask,
    VkPipelineStageFlags2 dstStageMask,
    VkAccessFlags2 dstAccessMask,
    VkImageSubresourceRange subresourceRange = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0u,
        .levelCount = 1u,
        .baseArrayLayer = 0u,
        .layerCount = 1u
    }
) noexcept {
    const VkImageMemoryBarrier2 barrier = MakeImageBarrier(
        image,
        oldLayout,
        newLayout,
        srcStageMask,
        srcAccessMask,
        dstStageMask,
        dstAccessMask,
        subresourceRange
    );
    CmdImageBarriers(cmd, { &barrier, 1u });
}

[[nodiscard]] constexpr VkBufferMemoryBarrier2 MakeBufferBarrier(
    VkBuffer buffer,
    VkPipelineStageFlags2 srcStageMask,
    VkAccessFlags2 srcAccessMask,
    VkPipelineStageFlags2 dstStageMask,
    VkAccessFlags2 dstAccessMask,
    VkDeviceSize offset = 0u,
    VkDeviceSize size = VK_WHOLE_SIZE,
    uint32_t srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
    uint32_t dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED
) noexcept {
    return VkBufferMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = srcStageMask,
        .srcAccessMask = srcAccessMask,
        .dstStageMask = dstStageMask,
        .dstAccessMask = dstAccessMask,
        .srcQueueFamilyIndex = srcQueueFamilyIndex,
        .dstQueueFamilyIndex = dstQueueFamilyIndex,
        .buffer = buffer,
        .offset = offset,
        .size = size
    };
}

inline void CmdBufferBarriers(
    VkCommandBuffer cmd,
    std::span<const VkBufferMemoryBarrier2> barriers
) noexcept {
    if (barriers.empty()) {
        return;
    }
    const VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
        .pBufferMemoryBarriers = barriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

inline void CmdBufferBarrier(
    VkCommandBuffer cmd,
    VkBuffer buffer,
    VkPipelineStageFlags2 srcStageMask,
    VkAccessFlags2 srcAccessMask,
    VkPipelineStageFlags2 dstStageMask,
    VkAccessFlags2 dstAccessMask,
    VkDeviceSize offset = 0u,
    VkDeviceSize size = VK_WHOLE_SIZE,
    uint32_t srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
    uint32_t dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED
) noexcept {
    const VkBufferMemoryBarrier2 barrier = MakeBufferBarrier(
        buffer,
        srcStageMask,
        srcAccessMask,
        dstStageMask,
        dstAccessMask,
        offset,
        size,
        srcQueueFamilyIndex,
        dstQueueFamilyIndex
    );
    CmdBufferBarriers(cmd, { &barrier, 1u });
}

[[nodiscard]] constexpr VkMemoryBarrier2 MakeMemoryBarrier(
    VkPipelineStageFlags2 srcStageMask,
    VkAccessFlags2 srcAccessMask,
    VkPipelineStageFlags2 dstStageMask,
    VkAccessFlags2 dstAccessMask
) noexcept {
    return VkMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = srcStageMask,
        .srcAccessMask = srcAccessMask,
        .dstStageMask = dstStageMask,
        .dstAccessMask = dstAccessMask
    };
}

inline void CmdMemoryBarrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStageMask,
    VkAccessFlags2 srcAccessMask,
    VkPipelineStageFlags2 dstStageMask,
    VkAccessFlags2 dstAccessMask
) noexcept {
    const VkMemoryBarrier2 barrier = MakeMemoryBarrier(srcStageMask, srcAccessMask, dstStageMask, dstAccessMask);
    const VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers = &barrier
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace vpx::rhi
