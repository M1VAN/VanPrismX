#include "renderer/passes/blit_pass.h"
#include "core/logging.h"
#include "core/profiler.h"

namespace vpx::renderer {

std::string_view BlitPassErrorToString(BlitPassError error) noexcept {
    switch (error) {
        case BlitPassError::InitializationFailed: return "BlitPass initialization failed";
    }
    return "Unknown BlitPass error";
}

BlitPass::BlitPass(PrivateToken) noexcept {}

BlitPass::BlitPass(BlitPass&& other) noexcept
    : m_context(other.m_context)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
}

BlitPass& BlitPass::operator=(BlitPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_debugName = std::move(other.m_debugName);
        other.m_context = nullptr;
    }
    return *this;
}

void BlitPass::Destroy() noexcept {
    m_context = nullptr;
}

std::expected<std::unique_ptr<BlitPass>, BlitPassError>
BlitPass::Create(const rhi::Context& context, const BlitPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("BlitPass::Create", ::vpx::profile_color::Pipeline);

    auto pass = std::make_unique<BlitPass>(PrivateToken{});
    pass->m_context = &context;
    pass->m_debugName = info.debugName;

    VPX_LOG_INFO(Render, "Initialized Blit Pass [{}]", pass->m_debugName);
    return pass;
}

void BlitPass::Execute(VkCommandBuffer cmd, const BlitPassParams& params) noexcept {
    if (params.dstSwapchainImage == VK_NULL_HANDLE || params.dstExtent.width == 0 || params.dstExtent.height == 0) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("BlitPass::Execute", ::vpx::profile_color::Renderer);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "HDR to Swapchain Blit");

    // Transition HDR source buffer -> TRANSFER_SRC_OPTIMAL
    params.srcHdrColor.TransitionLayout(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    // Transition Swapchain destination image: UNDEFINED -> TRANSFER_DST_OPTIMAL
    // srcStageMask matches imageAvailableSemaphore wait stage (BLIT_BIT) to chain execution dependency from acquire
    VkImageMemoryBarrier2 swapchainToDstBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
        .srcAccessMask = 0,
        .dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = params.dstSwapchainImage,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    VkDependencyInfo swapchainDstDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &swapchainToDstBarrier
    };
    vkCmdPipelineBarrier2(cmd, &swapchainDstDep);

    // Hardware Filtered Blit (Supports scalling: srcHdrColor dimensions -> destination extent)
    VkImageBlit2 blitRegion{
        .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
        .pNext = nullptr,
        .srcSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1
        },
        .srcOffsets = {
            { 0, 0, 0 },
            { static_cast<int32_t>(params.srcHdrColor.GetWidth()),
              static_cast<int32_t>(params.srcHdrColor.GetHeight()), 1 }
        },
        .dstSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1
        },
        .dstOffsets = {
            { 0, 0, 0 },
            { static_cast<int32_t>(params.dstExtent.width),
              static_cast<int32_t>(params.dstExtent.height), 1 }
        }
    };

    VkBlitImageInfo2 blitInfo{
        .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
        .pNext = nullptr,
        .srcImage = params.srcHdrColor.GetImage(),
        .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .dstImage = params.dstSwapchainImage,
        .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .regionCount = 1,
        .pRegions = &blitRegion,
        .filter = VK_FILTER_LINEAR
    };
    vkCmdBlitImage2(cmd, &blitInfo);

    // Transition Swapchain image -> COLOR_ATTACHMENT_OPTIMAL for UI Pass
    VkImageMemoryBarrier2 swapchainToColorBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, // 👈 Required for loadOp = LOAD
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = params.dstSwapchainImage,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    VkDependencyInfo swapchainColorDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &swapchainToColorBarrier
    };
    vkCmdPipelineBarrier2(cmd, &swapchainColorDep);
}

} // End of namespace vpx::renderer
