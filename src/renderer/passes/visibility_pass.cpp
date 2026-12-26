#include "renderer/passes/visibility_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/vk_check.h"

#include <array>
#include <utility>

namespace vpx::renderer {

namespace {

void RecordVisibilityPreBarriers(VkCommandBuffer cmd, const VisibilityPassParams& params, bool isPhase2) noexcept {
    const VkImageMemoryBarrier2 visBarrier = isPhase2
        // B5b: Phase 2 LOAD_OP_LOAD same-layout WRITE -> READ|WRITE barrier on VisibilityBuffer
        ? rhi::MakeImageBarrier(
              params.visibilityBuffer.GetImage(),
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
          )
        // B2b: Phase 1 UNDEFINED discard with execution dep from prior frame's ResolvePass compute read
        : rhi::MakeImageBarrier(
              params.visibilityBuffer.GetImage(),
              VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
              VK_ACCESS_2_NONE,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
          );

    if (params.depthImage == VK_NULL_HANDLE) {
        rhi::CmdImageBarriers(cmd, { &visBarrier, 1u });
        return;
    }

    const VkImageSubresourceRange depthRange{
        .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
        .baseMipLevel = 0u,
        .levelCount = 1u,
        .baseArrayLayer = 0u,
        .layerCount = 1u
    };

    const VkImageLayout oldDepthLayout = !isPhase2
        ? VK_IMAGE_LAYOUT_UNDEFINED
        : (params.depthWasReadByCompute
            ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
            : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);

    const VkPipelineStageFlags2 srcDepthStages = (!isPhase2 || params.depthWasReadByCompute)
        ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
        : (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT);

    // B2a (Phase 1) / B5a (Phase 2): Depth attachment pre-barrier batched with VisibilityBuffer
    const std::array<VkImageMemoryBarrier2, 2> preBarriers = {{
        rhi::MakeImageBarrier(
            params.depthImage,
            oldDepthLayout,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            srcDepthStages,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            depthRange
        ),
        visBarrier
    }};
    rhi::CmdImageBarriers(cmd, preBarriers);
}

} // namespace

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
        VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;

    // 1. Opaque Direct Mesh Pipeline (no Task Shader stage, back-face culling ON, [earlydepthstencil])
    rhi::PipelineCreateInfo opaqueInfo{
        .context = &context,
        .meshShaderPath = info.meshShaderPath,
        .fragmentShaderPath = info.fragmentShaderPath,
        .taskShaderPath = {},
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
    if (!m_opaquePipeline ||
        params.indirectBuffer == VK_NULL_HANDLE ||
        params.screenExtent.width == 0 || params.screenExtent.height == 0) {
        return;
    }

    const bool isPhase2 = (params.phase == VisibilityPassPhase::Phase2Load);

    VPX_PROFILE_ZONE_COLOR("VisibilityPass::Execute", ::vpx::profile_color::GpuMesh);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Visibility Rasterization");

    RecordVisibilityPreBarriers(cmd, params, isPhase2);

    const VkAttachmentLoadOp loadOp = isPhase2 ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;

    VkRenderingAttachmentInfo visAttachment = params.visibilityBuffer.GetColorAttachmentInfo(
        loadOp,
        VK_ATTACHMENT_STORE_OP_STORE
    );

    VkRenderingAttachmentInfo depthAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .pNext = nullptr,
        .imageView = params.depthImageView,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = loadOp,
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
        .pDepthAttachment = (params.depthImageView != VK_NULL_HANDLE) ? &depthAttachment : nullptr,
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
        VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;

    // 1. Opaque Direct Mesh Pass
    if (params.opaqueMeshletCount > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_opaquePipeline->GetHandle());

        MeshletPushConstants opaquePC = params.pushConstants;
        opaquePC.isPhase2 = isPhase2 ? 1u : 0u;
        opaquePC.counterSlot = isPhase2 ? 3u : 0u;
        opaquePC.isMaskPass = 0u;
        vkCmdPushConstants(
            cmd, m_opaquePipeline->GetLayout(), k_PushStages, 0, sizeof(MeshletPushConstants), &opaquePC
        );

        vkCmdDrawMeshTasksIndirectEXT(
            cmd,
            params.indirectBuffer,
            params.opaqueIndirectOffset,
            1u,
            params.stride
        );
    }

    // 2. Alpha-Mask Direct Mesh Pass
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
        maskPC.isPhase2 = isPhase2 ? 1u : 0u;
        maskPC.counterSlot = isPhase2 ? 4u : 1u;
        maskPC.isMaskPass = 1u;
        vkCmdPushConstants(
            cmd, m_maskPipeline->GetLayout(), k_PushStages, 0, sizeof(MeshletPushConstants), &maskPC
        );

        vkCmdDrawMeshTasksIndirectEXT(
            cmd,
            params.indirectBuffer,
            params.maskIndirectOffset,
            1u,
            params.stride
        );
    }

    vkCmdEndRendering(cmd);
}

} // End of namespace vpx::renderer
