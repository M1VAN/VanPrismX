#include "renderer/passes/ui_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"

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
    , m_debugName(std::move(other.m_debugName)) {
    other.m_context = nullptr;
}

UiPass& UiPass::operator=(UiPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_debugName = std::move(other.m_debugName);
        other.m_context = nullptr;
    }
    return *this;
}

void UiPass::Destroy() noexcept {
    m_context = nullptr;
}

std::expected<std::unique_ptr<UiPass>, UiPassError>
UiPass::Create(const rhi::Context& context, const UiPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("UiPass::Create", ::vpx::profile_color::k_Pipeline);

    auto pass = std::make_unique<UiPass>(PrivateToken{});
    pass->m_context = &context;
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

    VPX_PROFILE_ZONE_COLOR("UiPass::Execute", ::vpx::profile_color::k_Renderer);

    // Render UI overlay via non-owning callback (if enabled and provided)
    if (params.enabled && params.recordUi.IsValid()) {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Dear ImGui UI");

        VkRenderingAttachmentInfo swapchainAttachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .pNext = nullptr,
            .imageView = params.dstSwapchainImageView,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, // Preserves the tone-mapped scene underneath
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
        params.recordUi.record(cmd, params.recordUi.userData);
        vkCmdEndRendering(cmd);
    }

    // Barrier: Swapchain image, COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR,
    // make color attachment writes visible before WSI presentation semaphore signal.
    rhi::CmdImageBarrier(
        cmd,
        params.dstSwapchainImage,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE
    );
}

} // End of namespace vpx::renderer
