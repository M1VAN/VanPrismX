#include "renderer/passes/rtgi_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"

#include <glm/glm.hpp>

#include <array>
#include <utility>
#include <vector>

namespace vpx::renderer {

namespace {

struct alignas(8) RtgiTracePushConstants {
    uint64_t frameUniformsAddr = 0;
    glm::uvec2 screenExtent{ 0, 0 };
    uint32_t _pad0 = 0;
    uint32_t _pad1 = 0;
};
static_assert(sizeof(RtgiTracePushConstants) == 24u);

struct alignas(8) HashGridResolvePushConstants {
    uint64_t hashGridAccumAddr = 0;
    uint64_t hashGridResolvedAddr = 0;
    uint32_t frameIndex = 0;
    uint32_t capacity = k_HashGridCapacity;
};
static_assert(sizeof(HashGridResolvePushConstants) == 24u);

} // namespace

std::string_view RtgiErrorToString(RtgiError error) noexcept {
    switch (error) {
        case RtgiError::InvalidExtent:              return "Invalid RTGI screen extent";
        case RtgiError::PipelineCreationFailed:     return "Failed to create RTGI or HashGrid compute pipeline";
        case RtgiError::ResourceCreationFailed:     return "Failed to allocate RTGI buffers or images";
        case RtgiError::BindlessRegistrationFailed: return "Failed to register RTGI targets in BindlessHeap";
    }
    return "Unknown RtgiError";
}

RtgiPass::RtgiPass(PrivateToken) noexcept {}

RtgiPass::RtgiPass(RtgiPass&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_bindlessHeap(std::exchange(other.m_bindlessHeap, nullptr))
    , m_debugName(std::move(other.m_debugName))
    , m_tracePipeline(std::move(other.m_tracePipeline))
    , m_resolveHashGridPipeline(std::move(other.m_resolveHashGridPipeline))
    , m_hashGridAccumBuffer(std::move(other.m_hashGridAccumBuffer))
    , m_hashGridResolvedBuffer(std::move(other.m_hashGridResolvedBuffer))
    , m_rawDiffuseGiImage(std::move(other.m_rawDiffuseGiImage))
    , m_rawSpecularGiImage(std::move(other.m_rawSpecularGiImage))
    , m_guideNormalDepthImage(std::move(other.m_guideNormalDepthImage))
    , m_rawDiffuseHandle(std::exchange(other.m_rawDiffuseHandle, {}))
    , m_rawSpecularHandle(std::exchange(other.m_rawSpecularHandle, {}))
    , m_guideHandle(std::exchange(other.m_guideHandle, {}))
    , m_width(std::exchange(other.m_width, 0u))
    , m_height(std::exchange(other.m_height, 0u))
    , m_needsHashGridClear(std::exchange(other.m_needsHashGridClear, true)) {}

RtgiPass& RtgiPass::operator=(RtgiPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_bindlessHeap = std::exchange(other.m_bindlessHeap, nullptr);
        m_debugName = std::move(other.m_debugName);
        m_tracePipeline = std::move(other.m_tracePipeline);
        m_resolveHashGridPipeline = std::move(other.m_resolveHashGridPipeline);
        m_hashGridAccumBuffer = std::move(other.m_hashGridAccumBuffer);
        m_hashGridResolvedBuffer = std::move(other.m_hashGridResolvedBuffer);
        m_rawDiffuseGiImage = std::move(other.m_rawDiffuseGiImage);
        m_rawSpecularGiImage = std::move(other.m_rawSpecularGiImage);
        m_guideNormalDepthImage = std::move(other.m_guideNormalDepthImage);
        m_rawDiffuseHandle = std::exchange(other.m_rawDiffuseHandle, {});
        m_rawSpecularHandle = std::exchange(other.m_rawSpecularHandle, {});
        m_guideHandle = std::exchange(other.m_guideHandle, {});
        m_width = std::exchange(other.m_width, 0u);
        m_height = std::exchange(other.m_height, 0u);
        m_needsHashGridClear = std::exchange(other.m_needsHashGridClear, true);
    }
    return *this;
}

std::expected<std::unique_ptr<RtgiPass>, RtgiError>
RtgiPass::Create(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const RtgiPassCreateInfo& info
) noexcept {
    auto pass = std::make_unique<RtgiPass>(PrivateToken{});
    if (auto res = pass->InitInternal(context, bindlessHeap, info); !res.has_value()) {
        return std::unexpected(res.error());
    }
    return pass;
}

void RtgiPass::Destroy() noexcept {
    DestroyScreenResources();
    m_hashGridResolvedBuffer.reset();
    m_hashGridAccumBuffer.reset();
    m_resolveHashGridPipeline.reset();
    m_tracePipeline.reset();
    m_bindlessHeap = nullptr;
    m_context = nullptr;
}

void RtgiPass::DestroyScreenResources() noexcept {
    if (m_bindlessHeap != nullptr) {
        if (m_rawDiffuseHandle.IsValid()) {
            m_bindlessHeap->UnregisterImmediate(m_rawDiffuseHandle);
            m_rawDiffuseHandle = {};
        }
        if (m_rawSpecularHandle.IsValid()) {
            m_bindlessHeap->UnregisterImmediate(m_rawSpecularHandle);
            m_rawSpecularHandle = {};
        }
        if (m_guideHandle.IsValid()) {
            m_bindlessHeap->UnregisterImmediate(m_guideHandle);
            m_guideHandle = {};
        }
    }
    m_guideNormalDepthImage.reset();
    m_rawSpecularGiImage.reset();
    m_rawDiffuseGiImage.reset();
    m_width = 0u;
    m_height = 0u;
}

std::expected<void, RtgiError> RtgiPass::InitInternal(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const RtgiPassCreateInfo& info
) noexcept {
    VPX_PROFILE_ZONE_COLOR("RtgiPass::InitInternal", ::vpx::profile_color::k_Compute);
    if (info.width == 0u || info.height == 0u) {
        return std::unexpected(RtgiError::InvalidExtent);
    }

    m_context = &context;
    m_bindlessHeap = &bindlessHeap;
    m_debugName = info.debugName;

    if (auto res = CreatePipelines(info); !res.has_value()) {
        return std::unexpected(res.error());
    }

    const size_t hashGridBytes = static_cast<size_t>(k_HashGridCapacity) * sizeof(GpuHashGridAccumCell);
    auto accumBuf = rhi::Buffer::Create({
        .context = m_context,
        .size = hashGridBytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "SHaRC_HashGridAccumBuffer"
    });
    auto resolvedBuf = rhi::Buffer::Create({
        .context = m_context,
        .size = hashGridBytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "SHaRC_HashGridResolvedBuffer"
    });
    if (!accumBuf.has_value() || !resolvedBuf.has_value()) {
        return std::unexpected(RtgiError::ResourceCreationFailed);
    }
    m_hashGridAccumBuffer = std::move(accumBuf.value());
    m_hashGridResolvedBuffer = std::move(resolvedBuf.value());
    m_needsHashGridClear = true;

    if (auto res = CreateScreenResources(info.width, info.height); !res.has_value()) {
        return std::unexpected(res.error());
    }

    VPX_LOG_INFO(Render, "Initialized RtgiPass [{}] ({}x{}, SHaRC HashGrid: {} MiB x 2)",
                 m_debugName, m_width, m_height, hashGridBytes / (1024u * 1024u));
    return {};
}

std::expected<void, RtgiError> RtgiPass::CreatePipelines(const RtgiPassCreateInfo& info) noexcept {
    const std::vector<VkDescriptorSetLayout> bindlessLayouts = (info.bindlessSetLayout != VK_NULL_HANDLE)
        ? std::vector<VkDescriptorSetLayout>{ info.bindlessSetLayout }
        : std::vector<VkDescriptorSetLayout>{};

    const std::string traceName = m_debugName + "_Trace";
    rhi::ComputePipelineCreateInfo traceInfo{
        .shaderPath = info.shaderDir / "rtgi_trace.comp.spv",
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            { .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
        },
        .externalDescriptorSetLayouts = bindlessLayouts,
        .pushConstantSize = sizeof(RtgiTracePushConstants),
        .debugName = traceName
    };
    auto traceRes = rhi::ComputePipeline::Create(*m_context, traceInfo);
    if (!traceRes.has_value()) {
        return std::unexpected(RtgiError::PipelineCreationFailed);
    }
    m_tracePipeline = std::move(traceRes.value());

    const std::string resolveName = m_debugName + "_HashGridResolve";
    rhi::ComputePipelineCreateInfo resolveInfo{
        .shaderPath = info.shaderDir / "hash_grid_resolve.comp.spv",
        .entryPoint = "main",
        .usePushDescriptors = false,
        .pushConstantSize = sizeof(HashGridResolvePushConstants),
        .debugName = resolveName
    };
    auto resolveRes = rhi::ComputePipeline::Create(*m_context, resolveInfo);
    if (!resolveRes.has_value()) {
        return std::unexpected(RtgiError::PipelineCreationFailed);
    }
    m_resolveHashGridPipeline = std::move(resolveRes.value());
    return {};
}

std::expected<void, RtgiError> RtgiPass::CreateScreenResources(uint32_t width, uint32_t height) noexcept {
    auto diffImg = rhi::Image::Create({
        .context = m_context,
        .width = width,
        .height = height,
        .mipLevels = 1u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "RTGI_RawDiffuseGI"
    });
    auto specImg = rhi::Image::Create({
        .context = m_context,
        .width = width,
        .height = height,
        .mipLevels = 1u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "RTGI_RawSpecularGI"
    });
    auto guideImg = rhi::Image::Create({
        .context = m_context,
        .width = width,
        .height = height,
        .mipLevels = 1u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "RTGI_GuideNormalDepth"
    });
    if (!diffImg.has_value() || !specImg.has_value() || !guideImg.has_value()) {
        return std::unexpected(RtgiError::ResourceCreationFailed);
    }
    m_rawDiffuseGiImage = std::move(diffImg.value());
    m_rawSpecularGiImage = std::move(specImg.value());
    m_guideNormalDepthImage = std::move(guideImg.value());

    auto diffReg = m_bindlessHeap->RegisterTexture(m_rawDiffuseGiImage->GetView());
    if (!diffReg.has_value()) {
        return std::unexpected(RtgiError::BindlessRegistrationFailed);
    }
    m_rawDiffuseHandle = diffReg.value();

    auto specReg = m_bindlessHeap->RegisterTexture(m_rawSpecularGiImage->GetView());
    if (!specReg.has_value()) {
        m_bindlessHeap->UnregisterImmediate(m_rawDiffuseHandle);
        m_rawDiffuseHandle = {};
        return std::unexpected(RtgiError::BindlessRegistrationFailed);
    }
    m_rawSpecularHandle = specReg.value();

    auto guideReg = m_bindlessHeap->RegisterTexture(m_guideNormalDepthImage->GetView());
    if (!guideReg.has_value()) {
        m_bindlessHeap->UnregisterImmediate(m_rawSpecularHandle);
        m_bindlessHeap->UnregisterImmediate(m_rawDiffuseHandle);
        m_rawSpecularHandle = {};
        m_rawDiffuseHandle = {};
        return std::unexpected(RtgiError::BindlessRegistrationFailed);
    }
    m_guideHandle = guideReg.value();

    m_width = width;
    m_height = height;
    return {};
}

std::expected<void, RtgiError> RtgiPass::Resize(uint32_t width, uint32_t height) noexcept {
    if (width == 0u || height == 0u) {
        return std::unexpected(RtgiError::InvalidExtent);
    }
    if (width == m_width && height == m_height) {
        return {};
    }
    DestroyScreenResources();
    return CreateScreenResources(width, height);
}

void RtgiPass::Execute(VkCommandBuffer cmd, const RtgiExecuteParams& params) noexcept {
    VPX_PROFILE_ZONE_COLOR("RtgiPass::Execute", ::vpx::profile_color::k_Compute);
    if (!m_tracePipeline || !m_resolveHashGridPipeline ||
        !m_rawDiffuseGiImage || !m_rawSpecularGiImage || !m_guideNormalDepthImage ||
        !m_hashGridAccumBuffer || !m_hashGridResolvedBuffer ||
        params.tlas == VK_NULL_HANDLE ||
        params.screenExtent.width == 0u || params.screenExtent.height == 0u ||
        params.screenExtent.width != m_width || params.screenExtent.height != m_height) {
        return;
    }

    // 1. Optional Hash Grid Zero-Fill on startup or scene swap (prevents stale indoor GI bleeding)
    if (m_needsHashGridClear) {
        // Cross-frame WAR barrier before vkCmdFillBuffer against any prior frame compute access.
        rhi::CmdBufferBarrier(
            cmd, m_hashGridAccumBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        rhi::CmdBufferBarrier(
            cmd, m_hashGridResolvedBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );

        vkCmdFillBuffer(cmd, m_hashGridAccumBuffer->GetHandle(), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, m_hashGridResolvedBuffer->GetHandle(), 0u, VK_WHOLE_SIZE, 0u);

        rhi::CmdBufferBarrier(
            cmd, m_hashGridAccumBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
        rhi::CmdBufferBarrier(
            cmd, m_hashGridResolvedBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
        m_needsHashGridClear = false;
    } else if (params.enableHashGrid) {
        // Cross-frame barriers: prior frame HashGridResolve writes -> current frame RTGI trace reads/writes.
        rhi::CmdBufferBarrier(
            cmd, m_hashGridResolvedBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        rhi::CmdBufferBarrier(
            cmd, m_hashGridAccumBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
    }

    // Ensure VisibilityBuffer is in SHADER_READ_ONLY_OPTIMAL if neither ShadowRayPass nor RestirDiPass transitioned it
    if (!params.visBufferAlreadyShaderRead) {
        rhi::CmdImageBarrier(
            cmd, params.visibilityBuffer.GetImage(),
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        );
    }

    // Transition GI outputs UNDEFINED -> GENERAL (with cross-frame WAR against prior frame ResolvePass COMPUTE reads)
    const std::array<VkImageMemoryBarrier2, 3> preImgBarriers = {{
        rhi::MakeImageBarrier(
            m_rawDiffuseGiImage->GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        rhi::MakeImageBarrier(
            m_rawSpecularGiImage->GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        rhi::MakeImageBarrier(
            m_guideNormalDepthImage->GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        )
    }};
    rhi::CmdImageBarriers(cmd, preImgBarriers);

    // 2. Dispatch 1-Bounce Diffuse + Specular RTGI Trace
    {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "RTGI_1BounceTrace");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_tracePipeline->GetHandle());
        if (params.bindlessDescriptorSet != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(
                cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_tracePipeline->GetLayout(),
                0u, 1u, &params.bindlessDescriptorSet, 0u, nullptr
            );
        }

        const VkDescriptorImageInfo visInfo{
            .imageView = params.visibilityBuffer.GetImageView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkWriteDescriptorSetAccelerationStructureKHR asInfo{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1u,
            .pAccelerationStructures = &params.tlas
        };
        const VkDescriptorImageInfo diffOutInfo{
            .imageView = m_rawDiffuseGiImage->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL
        };
        const VkDescriptorImageInfo specOutInfo{
            .imageView = m_rawSpecularGiImage->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL
        };
        const VkDescriptorImageInfo guideOutInfo{
            .imageView = m_guideNormalDepthImage->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL
        };
        const std::array<VkWriteDescriptorSet, 5> writes = {{
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &visInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &asInfo, .dstBinding = 1u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &diffOutInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &specOutInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &guideOutInfo }
        }};
        vkCmdPushDescriptorSetKHR(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_tracePipeline->GetLayout(),
            1u, static_cast<uint32_t>(writes.size()), writes.data()
        );

        const RtgiTracePushConstants pc{
            .frameUniformsAddr = params.frameUniformsAddress,
            .screenExtent = { params.screenExtent.width, params.screenExtent.height },
            ._pad0 = 0u,
            ._pad1 = 0u
        };
        vkCmdPushConstants(cmd, m_tracePipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (params.screenExtent.width + 7u) / 8u, (params.screenExtent.height + 7u) / 8u, 1u);
    }

    // 3. Dispatch SHaRC Hash Grid EMA Resolve & Eviction (in-place resets accum cells for next frame)
    if (params.enableHashGrid) {
        rhi::CmdBufferBarrier(
            cmd, m_hashGridAccumBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
        rhi::CmdBufferBarrier(
            cmd, m_hashGridResolvedBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );

        {
            VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "SHaRC_HashGridResolve");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolveHashGridPipeline->GetHandle());
            const HashGridResolvePushConstants pc{
                .hashGridAccumAddr = m_hashGridAccumBuffer->GetDeviceAddress(),
                .hashGridResolvedAddr = m_hashGridResolvedBuffer->GetDeviceAddress(),
                .frameIndex = params.frameCounter,
                .capacity = k_HashGridCapacity
            };
            vkCmdPushConstants(cmd, m_resolveHashGridPipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (k_HashGridCapacity + 63u) / 64u, 1u, 1u);
        }
    }

    // 4. Transition GI targets GENERAL -> SHADER_READ_ONLY_OPTIMAL for ResolvePass
    const std::array<VkImageMemoryBarrier2, 3> postImgBarriers = {{
        rhi::MakeImageBarrier(
            m_rawDiffuseGiImage->GetHandle(),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        ),
        rhi::MakeImageBarrier(
            m_rawSpecularGiImage->GetHandle(),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        ),
        rhi::MakeImageBarrier(
            m_guideNormalDepthImage->GetHandle(),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        )
    }};
    rhi::CmdImageBarriers(cmd, postImgBarriers);
}

} // namespace vpx::renderer
