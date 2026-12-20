#include "renderer/passes/visibility_pass.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/vk_check.h"

#include <utility>

namespace vpx::renderer {

std::string_view VisibilityPassErrorToString(VisibilityPassError error) noexcept {
    switch (error) {
        case VisibilityPassError::PipelineCreationFailed: return "VisibilityPass mesh pipeline creation failed";
    }
    return "Unknown VisibilityPass error";
}

VisibilityPass::VisibilityPass(PrivateToken) noexcept {}

VisibilityPass::VisibilityPass(VisibilityPass&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_opaquePipeline(std::move(other.m_opaquePipeline))
    , m_maskPipeline(std::move(other.m_maskPipeline))
    , m_debugName(std::move(other.m_debugName)) {}

VisibilityPass& VisibilityPass::operator=(VisibilityPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_opaquePipeline = std::move(other.m_opaquePipeline);
        m_maskPipeline = std::move(other.m_maskPipeline);
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void VisibilityPass::Destroy() noexcept {
    m_maskPipeline.reset();
    m_opaquePipeline.reset();
    m_context = nullptr;
}

std::expected<std::unique_ptr<VisibilityPass>, VisibilityPassError>
VisibilityPass::Create(const rhi::Context& context, const VisibilityPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("VisibilityPass::Create", ::vpx::profile_color::Pipeline);

    auto pass = std::make_unique<VisibilityPass>(PrivateToken{});
    auto initRes = pass->InitInternal(context, info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return pass;
}

std::expected<void, VisibilityPassError>
VisibilityPass::InitInternal(const rhi::Context& context, const VisibilityPassCreateInfo& info) noexcept {
    m_context = &context;
    m_debugName = info.debugName;

    constexpr VkShaderStageFlags k_PushStages =
        VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;

    // 1. Opaque Pipeline (back-face culling ON, [earlydepthstencil], position-only mesh shader)
    rhi::PipelineCreateInfo opaqueInfo{
        .context = &context,
        .meshShaderPath = info.meshShaderPath,
        .fragmentShaderPath = info.fragmentShaderPath,
        .taskShaderPath = info.taskShaderPath,
        .descriptorSetLayout = VK_NULL_HANDLE,
        .colorFormat = info.colorFormat,
        .depthFormat = info.depthFormat,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .depthTest = true,
        .depthWrite = true,
        .depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL, // Reverse-Z
        .pushConstantSize = sizeof(MeshletPushConstants),
        .pushConstantStages = k_PushStages
    };
    auto opaqueRes = rhi::Pipeline::Create(opaqueInfo);
    if (!opaqueRes.has_value()) {
        VPX_LOG_ERROR(Render, "VisibilityPass: failed to create opaque pipeline '{}': {}",
                      info.debugName, rhi::PipelineErrorToString(opaqueRes.error()));
        return std::unexpected(VisibilityPassError::PipelineCreationFailed);
    }
    m_opaquePipeline = std::move(opaqueRes.value());

    // 2. Alpha-Mask Pipeline (VK_CULL_MODE_NONE for double-sided foliage, UV + bindless alpha discard)
    if (!info.maskMeshShaderPath.empty() && !info.maskFragmentShaderPath.empty()) {
        rhi::PipelineCreateInfo maskInfo = opaqueInfo;
        maskInfo.meshShaderPath = info.maskMeshShaderPath;
        maskInfo.fragmentShaderPath = info.maskFragmentShaderPath;
        maskInfo.descriptorSetLayout = info.bindlessSetLayout;
        maskInfo.cullMode = VK_CULL_MODE_NONE;

        auto maskRes = rhi::Pipeline::Create(maskInfo);
        if (!maskRes.has_value()) {
            VPX_LOG_ERROR(Render, "VisibilityPass: failed to create alpha-mask pipeline '{}': {}",
                          info.debugName, rhi::PipelineErrorToString(maskRes.error()));
            return std::unexpected(VisibilityPassError::PipelineCreationFailed);
        }
        m_maskPipeline = std::move(maskRes.value());
    }

    VPX_LOG_INFO(Render, "Initialized Visibility Pass [{}] (Opaque + Alpha-Mask)", m_debugName);
    return {};
}

void VisibilityPass::Execute(VkCommandBuffer cmd, const VisibilityPassParams& params) noexcept {
    if (!m_opaquePipeline || params.screenExtent.width == 0 || params.screenExtent.height == 0) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("VisibilityPass::Execute", ::vpx::profile_color::GpuMesh);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Visibility Rasterization");

    if (params.depthImage != VK_NULL_HANDLE) {
        // Barrier: depth buffer, UNDEFINED -> DEPTH_ATTACHMENT_OPTIMAL, prepare for Reverse-Z depth clear & test
        VkImageMemoryBarrier2 depthBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .pNext = nullptr,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.depthImage,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        };

        VkDependencyInfo depthInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &depthBarrier
        };
        vkCmdPipelineBarrier2(cmd, &depthInfo);
    }

    // UNDEFINED discard with execution dependency from prior frame's ResolvePass compute read
    rhi::CmdImageBarrier(
        cmd,
        params.visibilityBuffer.GetImage(),
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
    );

    VkRenderingAttachmentInfo visAttachment = params.visibilityBuffer.GetColorAttachmentInfo(
        VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE
    );

    VkRenderingAttachmentInfo depthAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .pNext = nullptr,
        .imageView = params.depthImageView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {
            .depthStencil = {
                .depth = 0.0f, // Reverse-Z: far plane clear
                .stencil = 0
            }
        }
    };

    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderArea = { .offset = { 0, 0 }, .extent = params.screenExtent },
        .layerCount = 1,
        .viewMask = 0,
        .colorAttachmentCount = 1,
        .pColorAttachments = &visAttachment,
        .pDepthAttachment = &depthAttachment,
        .pStencilAttachment = nullptr
    };

    vkCmdBeginRendering(cmd, &renderingInfo);

    VkViewport viewport{
        .x = 0.0f,
        .y = 0.0f,
        .width = static_cast<float>(params.screenExtent.width),
        .height = static_cast<float>(params.screenExtent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };
    VkRect2D scissor{ .offset = { 0, 0 }, .extent = params.screenExtent };
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    constexpr VkShaderStageFlags k_PushStages =
        VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;

    // 1. Opaque Pass: [0 .. opaqueMeshletCount)
    if (params.opaqueMeshletCount > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_opaquePipeline->GetHandle());

        MeshletPushConstants opaquePC = params.pushConstants;
        opaquePC.meshletOffset = 0u;
        opaquePC.meshletCount = params.opaqueMeshletCount;
        vkCmdPushConstants(
            cmd, m_opaquePipeline->GetLayout(), k_PushStages, 0, sizeof(MeshletPushConstants), &opaquePC
        );

        vkCmdDrawMeshTasksIndirectCountEXT(
            cmd,
            params.indirectBuffer,
            params.opaqueIndirectOffset,
            params.countBuffer,
            params.opaqueCountOffset,
            1u,
            params.stride
        );
    }

    // 2. Alpha-Mask Pass: [opaqueMeshletCount .. opaqueMeshletCount + maskMeshletCount)
    if (params.maskMeshletCount > 0u && m_maskPipeline) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_maskPipeline->GetHandle());

        if (params.bindlessDescriptorSet != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                m_maskPipeline->GetLayout(),
                0,
                1,
                &params.bindlessDescriptorSet,
                0,
                nullptr
            );
        }

        MeshletPushConstants maskPC = params.pushConstants;
        maskPC.meshletOffset = params.opaqueMeshletCount;
        maskPC.meshletCount = params.maskMeshletCount;
        vkCmdPushConstants(
            cmd, m_maskPipeline->GetLayout(), k_PushStages, 0, sizeof(MeshletPushConstants), &maskPC
        );

        vkCmdDrawMeshTasksIndirectCountEXT(
            cmd,
            params.indirectBuffer,
            params.maskIndirectOffset,
            params.countBuffer,
            params.maskCountOffset,
            1u,
            params.stride
        );
    }

    vkCmdEndRendering(cmd);
}

} // End of namespace vpx::renderer
