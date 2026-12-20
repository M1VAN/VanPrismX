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

} // namespace vpx::rhi
