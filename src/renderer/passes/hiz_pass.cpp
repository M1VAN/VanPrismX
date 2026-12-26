#include "renderer/passes/hiz_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"

#include <array>
#include <format>
#include <utility>

namespace vpx::renderer {

namespace {

void PushAndDispatchHiZ(
    VkCommandBuffer cmd,
    const rhi::ComputePipeline& pipeline,
    VkImageView srcView,
    VkImageLayout srcLayout,
    VkImageView dstView,
    VkExtent2D srcExtent,
    VkExtent2D dstExtent
) noexcept {
    const VkDescriptorImageInfo srcInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = srcView,
        .imageLayout = srcLayout
    };
    const VkDescriptorImageInfo dstInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = dstView,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL
    };

    const std::array<VkWriteDescriptorSet, 2> writes = {{
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &srcInfo
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 1,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &dstInfo
        }
    }};

    vkCmdPushDescriptorSetKHR(
        cmd,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        pipeline.GetLayout(),
        0u,
        static_cast<uint32_t>(writes.size()),
        writes.data()
    );

    const HiZPassPushConstants pc{
        .srcExtent = { srcExtent.width, srcExtent.height },
        .dstExtent = { dstExtent.width, dstExtent.height }
    };
    vkCmdPushConstants(
        cmd,
        pipeline.GetLayout(),
        VK_SHADER_STAGE_COMPUTE_BIT,
        0u,
        sizeof(HiZPassPushConstants),
        &pc
    );

    const uint32_t groupsX = (dstExtent.width + 7u) / 8u;
    const uint32_t groupsY = (dstExtent.height + 7u) / 8u;
    vkCmdDispatch(cmd, groupsX, groupsY, 1u);
}

} // namespace

std::string_view HiZPassErrorToString(HiZPassError error) noexcept {
    switch (error) {
        case HiZPassError::PipelineCreationFailed: return "HiZPass compute pipeline creation failed";
    }
    return "Unknown HiZPass Error";
}

HiZPass::HiZPass(PrivateToken) noexcept {}

HiZPass::HiZPass(HiZPass&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_mip0Pipeline(std::move(other.m_mip0Pipeline))
    , m_downsamplePipeline(std::move(other.m_downsamplePipeline))
    , m_debugName(std::move(other.m_debugName)) {}

HiZPass& HiZPass::operator=(HiZPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_mip0Pipeline = std::move(other.m_mip0Pipeline);
        m_downsamplePipeline = std::move(other.m_downsamplePipeline);
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void HiZPass::Destroy() noexcept {
    m_downsamplePipeline.reset();
    m_mip0Pipeline.reset();
    m_context = nullptr;
}

std::expected<std::unique_ptr<HiZPass>, HiZPassError>
HiZPass::Create(const rhi::Context& context, const HiZPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("HiZPass::Create", ::vpx::profile_color::Compute);

    auto pass = std::make_unique<HiZPass>(PrivateToken{});
    auto initRes = pass->InitInternal(context, info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return pass;
}

std::expected<void, HiZPassError>
HiZPass::InitInternal(const rhi::Context& context, const HiZPassCreateInfo& info) noexcept {
    m_context = &context;
    m_debugName = info.debugName;

    const std::vector<VkDescriptorSetLayoutBinding> bindings = {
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
        }
    };

    const std::string mip0Name = std::format("{}_Mip0", m_debugName);
    auto mip0Res = rhi::ComputePipeline::Create(context, rhi::ComputePipelineCreateInfo{
        .shaderPath = info.mip0ShaderPath,
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = bindings,
        .pushConstantSize = sizeof(HiZPassPushConstants),
        .debugName = mip0Name
    });
    if (!mip0Res.has_value()) {
        VPX_LOG_ERROR(Render, "HiZPass: failed to create Mip0 pipeline '{}': {}",
                      mip0Name, rhi::ComputePipelineErrorToString(mip0Res.error()));
        return std::unexpected(HiZPassError::PipelineCreationFailed);
    }
    m_mip0Pipeline = std::move(mip0Res.value());

    const std::string dsName = std::format("{}_Downsample", m_debugName);
    auto dsRes = rhi::ComputePipeline::Create(context, rhi::ComputePipelineCreateInfo{
        .shaderPath = info.downsampleShaderPath,
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = bindings,
        .pushConstantSize = sizeof(HiZPassPushConstants),
        .debugName = dsName
    });
    if (!dsRes.has_value()) {
        VPX_LOG_ERROR(Render, "HiZPass: failed to create Downsample pipeline '{}': {}",
                      dsName, rhi::ComputePipelineErrorToString(dsRes.error()));
        m_mip0Pipeline.reset();
        return std::unexpected(HiZPassError::PipelineCreationFailed);
    }
    m_downsamplePipeline = std::move(dsRes.value());

    VPX_LOG_INFO(Render, "Initialized HiZPass [{}]", m_debugName);
    return {};
}

void HiZPass::Execute(VkCommandBuffer cmd, const HiZPassParams& params) noexcept {
    const uint32_t mipCount = params.hizPyramid.GetMipCount();
    const VkImage hizImage = params.hizPyramid.GetImage();
    if (!m_mip0Pipeline || !m_downsamplePipeline ||
        params.depthImageView == VK_NULL_HANDLE ||
        (params.transitionDepthToReadOnly && params.depthImage == VK_NULL_HANDLE) ||
        params.depthExtent.width == 0 || params.depthExtent.height == 0 ||
        hizImage == VK_NULL_HANDLE || mipCount == 0) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("HiZPass::Execute", ::vpx::profile_color::Compute);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "Hi-Z Pyramid Build");

    // Pre-barrier:
    // 1. Optional D32 depth: DEPTH_ATTACHMENT_OPTIMAL -> DEPTH_READ_ONLY_OPTIMAL (depth write -> compute sample)
    // 2. HiZPyramid all mips: UNDEFINED -> GENERAL (prior compute read WAR & prior HiZPass storage write WAW -> compute storage write)
    const VkImageSubresourceRange allHiZMips{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0u,
        .levelCount = mipCount,
        .baseArrayLayer = 0u,
        .layerCount = 1u
    };
    const VkImageMemoryBarrier2 hizInitBarrier = rhi::MakeImageBarrier(
        hizImage,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        allHiZMips
    );

    if (params.transitionDepthToReadOnly && params.depthImage != VK_NULL_HANDLE) {
        const VkImageSubresourceRange depthRange{
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0u,
            .levelCount = 1u,
            .baseArrayLayer = 0u,
            .layerCount = 1u
        };
        const std::array<VkImageMemoryBarrier2, 2> preBarriers = {{
            rhi::MakeImageBarrier(
                params.depthImage,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                depthRange
            ),
            hizInitBarrier
        }};
        rhi::CmdImageBarriers(cmd, preBarriers);
    } else {
        rhi::CmdImageBarriers(cmd, { &hizInitBarrier, 1u });
    }

    // 1. Mip 0: NPOT D32 depth -> Floor-POT HiZ Mip 0
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_mip0Pipeline->GetHandle());
    PushAndDispatchHiZ(
        cmd,
        *m_mip0Pipeline,
        params.depthImageView,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        params.hizPyramid.GetMipView(0u),
        params.depthExtent,
        params.hizPyramid.GetExtent()
    );

    // 2. Mips 1 .. mipCount-1: 2x2 MIN downsample chain
    if (mipCount > 1u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_downsamplePipeline->GetHandle());
        for (uint32_t mip = 1u; mip < mipCount; ++mip) {
            // Barrier: mip - 1, GENERAL -> SHADER_READ_ONLY_OPTIMAL (storage write -> sampled read)
            const VkImageSubresourceRange prevMipRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = mip - 1u,
                .levelCount = 1u,
                .baseArrayLayer = 0u,
                .layerCount = 1u
            };
            rhi::CmdImageBarrier(
                cmd,
                hizImage,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                prevMipRange
            );

            PushAndDispatchHiZ(
                cmd,
                *m_downsamplePipeline,
                params.hizPyramid.GetMipView(mip - 1u),
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                params.hizPyramid.GetMipView(mip),
                params.hizPyramid.GetMipExtent(mip - 1u),
                params.hizPyramid.GetMipExtent(mip)
            );
        }
    }

    // Post-barrier: transition ONLY the last mip from GENERAL -> SHADER_READ_ONLY_OPTIMAL
    // so all mips 0..mipCount-1 are uniformly in SHADER_READ_ONLY_OPTIMAL for bindless reads.
    const VkImageSubresourceRange lastMipRange{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = mipCount - 1u,
        .levelCount = 1u,
        .baseArrayLayer = 0u,
        .layerCount = 1u
    };
    rhi::CmdImageBarrier(
        cmd,
        hizImage,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        lastMipRange
    );
}

} // namespace vpx::renderer
