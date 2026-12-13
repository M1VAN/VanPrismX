#include "renderer/passes/tonemap_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

#include <array>
#include <utility>

namespace vpx::renderer {

namespace {

bool IsSrgbFormat(VkFormat format) noexcept {
    switch (format) {
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
            return true;
        default:
            return false;
    }
}

} // namespace

std::string_view ToneMapPassErrorToString(ToneMapPassError error) noexcept {
    switch (error) {
        case ToneMapPassError::DescriptorSetLayoutFailed: return "Failed to create ToneMapPass push descriptor set layout";
        case ToneMapPassError::SamplerCreationFailed:     return "Failed to create ToneMapPass linear clamp sampler";
        case ToneMapPassError::PipelineCreationFailed:    return "Failed to create ToneMapPass mesh shader pipeline";
    }
    return "Unknown ToneMapPass error";
}

ToneMapPass::ToneMapPass(PrivateToken) noexcept {}

ToneMapPass::ToneMapPass(ToneMapPass&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_pushDescLayout(std::exchange(other.m_pushDescLayout, VK_NULL_HANDLE))
    , m_linearClampSampler(std::move(other.m_linearClampSampler))
    , m_pipeline(std::move(other.m_pipeline))
    , m_isSrgbTarget(other.m_isSrgbTarget)
    , m_debugName(std::move(other.m_debugName)) {}

ToneMapPass& ToneMapPass::operator=(ToneMapPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_pushDescLayout = std::exchange(other.m_pushDescLayout, VK_NULL_HANDLE);
        m_linearClampSampler = std::move(other.m_linearClampSampler);
        m_pipeline = std::move(other.m_pipeline);
        m_isSrgbTarget = other.m_isSrgbTarget;
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void ToneMapPass::Destroy() noexcept {
    m_pipeline.reset();
    m_linearClampSampler.reset();
    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE && m_pushDescLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_context->GetDevice(), m_pushDescLayout, nullptr);
        m_pushDescLayout = VK_NULL_HANDLE;
    }
    m_context = nullptr;
}

std::expected<std::unique_ptr<ToneMapPass>, ToneMapPassError>
ToneMapPass::Create(const rhi::Context& context, const ToneMapPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("ToneMapPass::Create", ::vpx::profile_color::Pipeline);

    auto pass = std::make_unique<ToneMapPass>(PrivateToken{});
    auto initRes = pass->InitInternal(context, info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return pass;
}

std::expected<void, ToneMapPassError> ToneMapPass::InitInternal(
    const rhi::Context& context,
    const ToneMapPassCreateInfo& info
) noexcept {
    m_context = &context;
    m_debugName = info.debugName;
    m_isSrgbTarget = IsSrgbFormat(info.colorFormat);

    const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
        }
    }};

    VkDescriptorSetLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()
    };
    VkResult layoutRes = vkCreateDescriptorSetLayout(context.GetDevice(), &layoutInfo, nullptr, &m_pushDescLayout);
    VPX_VK_CHECK(layoutRes, "vkCreateDescriptorSetLayout (ToneMapPass)");
    if (layoutRes != VK_SUCCESS) {
        return std::unexpected(ToneMapPassError::DescriptorSetLayoutFailed);
    }
#ifndef NDEBUG
    if (vkSetDebugUtilsObjectNameEXT != nullptr) {
        const std::string layoutName = m_debugName + "_PushDescLayout";
        VkDebugUtilsObjectNameInfoEXT nameInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
            .objectHandle = reinterpret_cast<uint64_t>(m_pushDescLayout),
            .pObjectName = layoutName.c_str()
        };
        vkSetDebugUtilsObjectNameEXT(context.GetDevice(), &nameInfo);
    }
#endif

    auto sampRes = rhi::Sampler::Create({
        .context = &context,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxAnisotropy = 1.0f,
        .maxLod = 0.0f,
        .debugName = "ToneMapPass_LinearClampSampler"
    });
    if (!sampRes.has_value()) {
        return std::unexpected(ToneMapPassError::SamplerCreationFailed);
    }
    m_linearClampSampler = std::move(sampRes.value());

    auto pipeRes = rhi::Pipeline::Create({
        .context = &context,
        .meshShaderPath = info.meshShaderPath,
        .fragmentShaderPath = info.fragmentShaderPath,
        .descriptorSetLayout = m_pushDescLayout,
        .colorFormat = info.colorFormat,
        .depthFormat = VK_FORMAT_UNDEFINED,
        .cullMode = VK_CULL_MODE_NONE,
        .depthTest = false,
        .depthWrite = false,
        .pushConstantSize = sizeof(ToneMapPushConstants),
        .pushConstantStages = VK_SHADER_STAGE_FRAGMENT_BIT
    });
    if (!pipeRes.has_value()) {
        VPX_LOG_ERROR(Render, "ToneMapPass pipeline creation failed: {}", rhi::PipelineErrorToString(pipeRes.error()));
        return std::unexpected(ToneMapPassError::PipelineCreationFailed);
    }
    m_pipeline = std::move(pipeRes.value());

    VPX_LOG_INFO(Render, "Initialized ToneMapPass [{}] (hardware sRGB: {})", m_debugName, m_isSrgbTarget);
    return {};
}

void ToneMapPass::Execute(VkCommandBuffer cmd, const ToneMapPassParams& params) noexcept {
    if (!m_pipeline || !m_linearClampSampler ||
        params.dstSwapchainImage == VK_NULL_HANDLE ||
        params.dstSwapchainImageView == VK_NULL_HANDLE ||
        params.dstExtent.width == 0 || params.dstExtent.height == 0) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("ToneMapPass::Execute", ::vpx::profile_color::Renderer);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Tone Mapping (Mesh Shader)");

    // Transition HDR scene buffer: GENERAL -> SHADER_READ_ONLY_OPTIMAL
    params.srcHdrColor.TransitionLayout(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // Barrier: swapchain image, UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL (chains from imageAvailableSemaphore wait at COLOR_ATTACHMENT_OUTPUT_BIT)
    VkImageMemoryBarrier2 toColor{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = params.dstSwapchainImage,
        .subresourceRange = VkImageSubresourceRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    VkDependencyInfo preDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &toColor
    };
    vkCmdPipelineBarrier2(cmd, &preDep);

    VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = params.dstSwapchainImageView,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE
    };
    VkRenderingInfo renderInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = { .offset = { 0, 0 }, .extent = params.dstExtent },
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment
    };

    vkCmdBeginRendering(cmd, &renderInfo);

    VkViewport viewport{
        .x = 0.0f,
        .y = 0.0f,
        .width = static_cast<float>(params.dstExtent.width),
        .height = static_cast<float>(params.dstExtent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };
    VkRect2D scissor{ .offset = { 0, 0 }, .extent = params.dstExtent };
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline->GetHandle());

    VkDescriptorImageInfo hdrInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = params.srcHdrColor.GetImageView(),
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    VkDescriptorImageInfo sampInfo{
        .sampler = m_linearClampSampler->GetHandle(),
        .imageView = VK_NULL_HANDLE,
        .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    const std::array<VkWriteDescriptorSet, 2> writes = {{
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &hdrInfo
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 1,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .pImageInfo = &sampInfo
        }
    }};
    vkCmdPushDescriptorSetKHR(
        cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline->GetLayout(), 0,
        static_cast<uint32_t>(writes.size()), writes.data()
    );

    const ToneMapPushConstants pc{
        .exposureEV = params.exposureEV,
        .toneMapMode = params.toneMapMode,
        .applyManualSrgb = m_isSrgbTarget ? 0u : 1u,
        ._pad = 0u
    };
    vkCmdPushConstants(
        cmd, m_pipeline->GetLayout(), VK_SHADER_STAGE_FRAGMENT_BIT,
        0, sizeof(ToneMapPushConstants), &pc
    );

    vkCmdDrawMeshTasksEXT(cmd, 1u, 1u, 1u);
    vkCmdEndRendering(cmd);

    // Barrier: swapchain image, COLOR_ATTACHMENT_WRITE -> COLOR_ATTACHMENT_READ|WRITE for UiPass (loadOp = LOAD)
    VkImageMemoryBarrier2 toUi{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = params.dstSwapchainImage,
        .subresourceRange = VkImageSubresourceRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    VkDependencyInfo postDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &toUi
    };
    vkCmdPipelineBarrier2(cmd, &postDep);
}

} // namespace vpx::renderer
