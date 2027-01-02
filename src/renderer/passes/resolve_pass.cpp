#include "renderer/passes/resolve_pass.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"

#include <array>

namespace vpx::renderer {

std::string_view ResolvePassErrorToString(ResolvePassError error) noexcept {
    switch (error) {
        case ResolvePassError::DescriptorSetLayoutCreationFailed: return "ResolvePass descriptor set layout creation failed";
        case ResolvePassError::PipelineCreationFailed: return "ResolvePass compute pipeline creation failed";
    }
    return "Unknown ResolvePass error";
}

ResolvePass::ResolvePass(PrivateToken) noexcept {}

ResolvePass::ResolvePass(ResolvePass&& other) noexcept
    : m_context(other.m_context)
    , m_pipeline(std::move(other.m_pipeline))
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
}

ResolvePass& ResolvePass::operator=(ResolvePass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_pipeline = std::move(other.m_pipeline);
        m_debugName = std::move(other.m_debugName);
        other.m_context = nullptr;
    }
    return *this;
}

void ResolvePass::Destroy() noexcept {
    m_pipeline.reset();
    m_context = nullptr;
}

std::expected<std::unique_ptr<ResolvePass>, ResolvePassError>
ResolvePass::Create(const rhi::Context& context, const ResolvePassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("ResolvePass::Create", ::vpx::profile_color::k_Compute);

    auto pass = std::make_unique<ResolvePass>(PrivateToken{});
    auto initRes = pass->InitInternal(context, info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return pass;
}

std::expected<void, ResolvePassError>
ResolvePass::InitInternal(
    const rhi::Context& context,
    const ResolvePassCreateInfo& info
) noexcept {
    m_context = &context;
    m_debugName = info.debugName;

    // Set 0: Global BindlessHeap (external layout)
    // Set 1: Push Descriptors (Binding 0 = visibilityTexture, Binding 1 = outputHdrTexture)
    std::vector<VkDescriptorSetLayout> externalLayouts;
    if (info.bindlessSetLayout != VK_NULL_HANDLE) {
        externalLayouts.push_back(info.bindlessSetLayout);
    }

    rhi::ComputePipelineCreateInfo compInfo{
        .shaderPath = info.shaderPath,
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr
            },
            {
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr
            },
            {
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr
            }
        },
        .externalDescriptorSetLayouts = std::move(externalLayouts),
        .pushConstantSize = sizeof(ResolvePushConstants),
        .debugName = info.debugName
    };

    auto pipeRes = rhi::ComputePipeline::Create(context, compInfo);
    if (!pipeRes.has_value()) {
        VPX_LOG_ERROR(Render, "ResolvePass: failed to create resolve compute pipeline '{}' : {}", info.debugName, rhi::ComputePipelineErrorToString(pipeRes.error()));
        return std::unexpected(ResolvePassError::PipelineCreationFailed);
    }

    m_pipeline = std::move(pipeRes.value());
    VPX_LOG_INFO(Render, "Initialized Visibility Resolve Pass [{}]", m_debugName);
    return {};
}

namespace {

void PushResolveDescriptors(
    VkCommandBuffer cmd,
    VkPipelineLayout layout,
    uint32_t setIndex,
    VkImageView visView,
    VkImageView hdrView,
    VkImageView accumView
) noexcept {
    VkDescriptorImageInfo visImageInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = visView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    VkDescriptorImageInfo hdrImageInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = hdrView,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL
    };
    VkDescriptorImageInfo accumImageInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = accumView,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL
    };
    const VkWriteDescriptorSet descriptorWrites[3]{
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &visImageInfo
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 1,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &hdrImageInfo
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 2,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &accumImageInfo
        }
    };
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, setIndex, 3u, descriptorWrites);
}

} // namespace

void ResolvePass::Execute(VkCommandBuffer cmd, const ResolvePassParams& params) noexcept {
    VPX_PROFILE_ZONE_COLOR("ResolvePass::Execute", ::vpx::profile_color::k_Compute);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Visibility Buffer Resolve");

    if (!m_pipeline || params.screenExtent.width == 0 || params.screenExtent.height == 0) {
        return;
    }

    // When ShadowRayPass already transitioned VisibilityBuffer to SHADER_READ_ONLY_OPTIMAL,
    // only transition HdrColorBuffer to avoid a duplicate-layout VVL/SyncVal error.
    if (params.visBufferAlreadyShaderRead) {
        rhi::CmdImageBarrier(
            cmd,
            params.hdrColorBuffer.GetImage(),
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
    } else {
        const std::array<VkImageMemoryBarrier2, 2> preBarriers = {{
            rhi::MakeImageBarrier(
                params.visibilityBuffer.GetImage(),
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            ),
            rhi::MakeImageBarrier(
                params.hdrColorBuffer.GetImage(),
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            )
        }};
        rhi::CmdImageBarriers(cmd, preBarriers);
    }

    // Transition persistent FP32 progressive accumulation image when enabled
    const bool accumActive = (params.accumImage != VK_NULL_HANDLE &&
                              params.accumImageView != VK_NULL_HANDLE &&
                              params.accumFrameCount > 0u);
    if (accumActive) {
        if (params.accumFrameCount == 1u) {
            rhi::CmdImageBarrier(
                cmd,
                params.accumImage,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        } else {
            rhi::CmdImageBarrier(
                cmd,
                params.accumImage,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        }
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->GetHandle());

    if (params.bindlessDescriptorSet != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            m_pipeline->GetLayout(),
            0,
            1,
            &params.bindlessDescriptorSet,
            0,
            nullptr
        );
    }

    const uint32_t pushSetIndex = (params.bindlessDescriptorSet != VK_NULL_HANDLE) ? 1u : 0u;
    PushResolveDescriptors(
        cmd,
        m_pipeline->GetLayout(),
        pushSetIndex,
        params.visibilityBuffer.GetImageView(),
        params.hdrColorBuffer.GetImageView(),
        accumActive ? params.accumImageView : params.hdrColorBuffer.GetImageView()
    );

    ResolvePushConstants pushConstants{
        .frameUniformsAddr = params.frameUniformsAddress,
        .screenExtent = { params.screenExtent.width, params.screenExtent.height },
        .hizTexIdx = params.hizTexIdx,
        .hizMipPreview = params.hizMipPreview,
        .hizExtent = { params.hizExtent.width, params.hizExtent.height },
        .shadowMaskTexIdx = params.shadowMaskTexIdx,
        .restirDiTexIdx = params.restirDiTexIdx,
        .restirDupTexIdx = params.restirDupTexIdx,
        .diffuseGiTexIdx = params.diffuseGiTexIdx,
        .specularGiTexIdx = params.specularGiTexIdx,
        .guideNormalDepthTexIdx = params.guideNormalDepthTexIdx,
        .accumFrameCount = accumActive ? params.accumFrameCount : 0u,
        ._pad = 0u
    };

    vkCmdPushConstants(
        cmd,
        m_pipeline->GetLayout(),
        VK_SHADER_STAGE_COMPUTE_BIT,
        0,
        sizeof(ResolvePushConstants),
        &pushConstants
    );

    // 16x16 tiling, produce almost 30% higher CS SM Warp Occupancy compared to 8x8
    const uint32_t groupCountX = (params.screenExtent.width + 15) / 16;
    const uint32_t groupCountY = (params.screenExtent.height + 15) / 16;
    vkCmdDispatch(cmd, groupCountX, groupCountY, 1);
}

} // End of namespace vpx::renderer
