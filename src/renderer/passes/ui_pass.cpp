#include "renderer/passes/ui_pass.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "ui/imgui_layer.h"

namespace vpx::renderer {

std::string_view UiPassErrorToString(UiPassError error) noexcept {
    switch (error) {
        case UiPassError::InitializationFailed: return "UiPass initialization failed";
    }
    return "Unknown UiPass error";
}

UiPass::UiPass(PrivateToken) noexcept {}

UiPass::UiPass(UiPass&& other) noexcept
    : m_context(other.m_context)
    , m_imguiLayer(other.m_imguiLayer)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
    other.m_imguiLayer = nullptr;
}

UiPass& UiPass::operator=(UiPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_imguiLayer = other.m_imguiLayer;
        m_debugName = std::move(other.m_debugName);
        other.m_context = nullptr;
        other.m_imguiLayer = nullptr;
    }
    return *this;
}

void UiPass::Destroy() noexcept {
    m_imguiLayer = nullptr;
    m_context = nullptr;
}

std::expected<std::unique_ptr<UiPass>, UiPassError>
UiPass::Create(const rhi::Context& context, const UiPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("UiPass::Create", ::vpx::profile_color::Pipeline);

    if (info.imguiLayer == nullptr) {
        VPX_LOG_ERROR(Render, "UiPass::Create failed: imguiLayer must not be null");
        return std::unexpected(UiPassError::InitializationFailed);
    }

    auto pass = std::make_unique<UiPass>(PrivateToken{});
    pass->m_context = &context;
    pass->m_imguiLayer = info.imguiLayer;
    pass->m_debugName = info.debugName;

    VPX_LOG_INFO(Render, "Initialized UI Pass [{}]", pass->m_debugName);
    return pass;
}

void UiPass::Execute(VkCommandBuffer cmd, const UiPassParams& params) noexcept {
    if (params.dstSwapchainImage == VK_NULL_HANDLE ||
        params.dstSwapchainImageView == VK_NULL_HANDLE ||
        params.screenExtent.width == 0 ||
        params.screenExtent.height == 0) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("UiPass::Execute", ::vpx::profile_color::Renderer);

    // Render ImGui Overlay (if enabled)
    if (params.enabled && m_imguiLayer != nullptr) {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Dear ImGui UI");

        VkRenderingAttachmentInfo swapchainAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .pNext = nullptr,
            .imageView = params.dstSwapchainImageView,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,   // 👈 Preserves the blitted HDR scene underneath
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {}
        };

        VkRenderingInfo uiRenderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderArea = { .offset = {0, 0}, .extent = params.screenExtent },
            .layerCount = 1,
            .viewMask = 0,
            .colorAttachmentCount = 1,
            .pColorAttachments = &swapchainAttachment,
            .pDepthAttachment = nullptr,
            .pStencilAttachment = nullptr
        };

        vkCmdBeginRendering(cmd, &uiRenderingInfo);
        m_imguiLayer->Render(cmd);
        vkCmdEndRendering(cmd);
    }

    // Post-Render Barrier: COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR for WSI presentation
    VkImageMemoryBarrier2 postRenderBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
        .dstAccessMask = 0,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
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

    VkDependencyInfo postDependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &postRenderBarrier
    };
    vkCmdPipelineBarrier2(cmd, &postDependencyInfo);
}

} // End of namespace vpx::renderer
