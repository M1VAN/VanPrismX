#include "renderer/passes/shadow_ray_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"

#include <array>
#include <utility>
#include <vector>

namespace vpx::renderer {

std::string_view ShadowRayPassErrorToString(ShadowRayPassError error) noexcept {
    switch (error) {
        case ShadowRayPassError::UnsupportedHardware:    return "Hardware does not support ray query";
        case ShadowRayPassError::PipelineCreationFailed: return "ShadowRayPass compute pipeline creation failed";
    }
    return "Unknown ShadowRayPass Error";
}

ShadowRayPass::ShadowRayPass(PrivateToken) noexcept {}

ShadowRayPass::ShadowRayPass(ShadowRayPass&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_pipeline(std::move(other.m_pipeline))
    , m_debugName(std::move(other.m_debugName)) {}

ShadowRayPass& ShadowRayPass::operator=(ShadowRayPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_pipeline = std::move(other.m_pipeline);
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void ShadowRayPass::Destroy() noexcept {
    m_pipeline.reset();
    m_context = nullptr;
}

std::expected<std::unique_ptr<ShadowRayPass>, ShadowRayPassError>
ShadowRayPass::Create(const rhi::Context& context, const ShadowRayPassCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("ShadowRayPass::Create", ::vpx::profile_color::k_Compute);

    if (!context.GetGpuInfo().rayTracing.rayQuerySupported) {
        return std::unexpected(ShadowRayPassError::UnsupportedHardware);
    }

    auto pass = std::make_unique<ShadowRayPass>(PrivateToken{});
    if (auto res = pass->InitInternal(context, info); !res.has_value()) {
        return std::unexpected(res.error());
    }
    return pass;
}

std::expected<void, ShadowRayPassError>
ShadowRayPass::InitInternal(const rhi::Context& context, const ShadowRayPassCreateInfo& info) noexcept {
    m_context = &context;
    m_debugName = info.debugName;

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
                .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr
            }
        },
        .externalDescriptorSetLayouts = std::move(externalLayouts),
        .pushConstantSize = sizeof(ShadowRayPushConstants),
        .debugName = info.debugName
    };

    auto pipeRes = rhi::ComputePipeline::Create(context, compInfo);
    if (!pipeRes.has_value()) {
        VPX_LOG_ERROR(Render, "ShadowRayPass: failed to create pipeline '{}': {}",
                      info.debugName, rhi::ComputePipelineErrorToString(pipeRes.error()));
        return std::unexpected(ShadowRayPassError::PipelineCreationFailed);
    }

    m_pipeline = std::move(pipeRes.value());
    VPX_LOG_INFO(Render, "Initialized ShadowRayPass [{}]", m_debugName);
    return {};
}

namespace {

void PushShadowDescriptors(
    VkCommandBuffer cmd,
    VkPipelineLayout layout,
    uint32_t setIndex,
    VkImageView visView,
    VkImageView maskView,
    VkAccelerationStructureKHR tlas
) noexcept {
    const VkDescriptorImageInfo visInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = visView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    const VkDescriptorImageInfo maskInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = maskView,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL
    };
    const VkWriteDescriptorSetAccelerationStructureKHR asWrite{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .pNext = nullptr,
        .accelerationStructureCount = 1u,
        .pAccelerationStructures = &tlas
    };
    const std::array<VkWriteDescriptorSet, 3> writes = {{
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 0u,
            .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &visInfo
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 1u,
            .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &maskInfo
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = &asWrite,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 2u,
            .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
        }
    }};
    vkCmdPushDescriptorSetKHR(
        cmd,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        layout,
        setIndex,
        static_cast<uint32_t>(writes.size()),
        writes.data()
    );
}

} // namespace

void ShadowRayPass::Execute(VkCommandBuffer cmd, const ShadowRayPassParams& params) noexcept {
    VPX_PROFILE_ZONE_COLOR("ShadowRayPass::Execute", ::vpx::profile_color::k_Compute);
    VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "RT: ShadowRayPass");

    if (!m_pipeline || params.tlas == VK_NULL_HANDLE ||
        params.shadowMask.GetImage() == VK_NULL_HANDLE ||
        params.shadowMask.GetImageView() == VK_NULL_HANDLE ||
        params.screenExtent.width == 0 || params.screenExtent.height == 0) {
        return;
    }

    // Pre-barriers: VisibilityBuffer -> SHADER_READ_ONLY_OPTIMAL, ShadowMask -> GENERAL.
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
            params.shadowMask.GetImage(),
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        )
    }};
    rhi::CmdImageBarriers(cmd, preBarriers);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline->GetHandle());
    if (params.bindlessDescriptorSet != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            m_pipeline->GetLayout(),
            0u,
            1u,
            &params.bindlessDescriptorSet,
            0u,
            nullptr
        );
    }

    const uint32_t pushSetIndex = (params.bindlessDescriptorSet != VK_NULL_HANDLE) ? 1u : 0u;
    PushShadowDescriptors(
        cmd,
        m_pipeline->GetLayout(),
        pushSetIndex,
        params.visibilityBuffer.GetImageView(),
        params.shadowMask.GetImageView(),
        params.tlas
    );

    const ShadowRayPushConstants pc{
        .frameUniformsAddr = params.frameUniformsAddress,
        .screenExtent = { params.screenExtent.width, params.screenExtent.height },
        .terminatorStrength = params.terminatorStrength
    };
    vkCmdPushConstants(
        cmd,
        m_pipeline->GetLayout(),
        VK_SHADER_STAGE_COMPUTE_BIT,
        0u,
        sizeof(ShadowRayPushConstants),
        &pc
    );

    const uint32_t groupX = (params.screenExtent.width + 7u) / 8u;
    const uint32_t groupY = (params.screenExtent.height + 7u) / 8u;
    vkCmdDispatch(cmd, groupX, groupY, 1u);

    // Post-barrier: ShadowMask GENERAL -> SHADER_READ_ONLY_OPTIMAL for ResolvePass sampling.
    rhi::CmdImageBarrier(
        cmd,
        params.shadowMask.GetImage(),
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );
}

} // namespace vpx::renderer
