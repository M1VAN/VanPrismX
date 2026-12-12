#include "renderer/scene/meshlet_culler.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/frame_data.h"

#include <algorithm>
#include <utility>
#include <cstddef>

namespace vpx::renderer {

std::string_view MeshletCullerErrorToString(MeshletCullerError error) noexcept {
    switch (error) {
        case MeshletCullerError::BufferAllocationFailed: return "Failed to allocate GPU culling or indirect draw buffers";
    }
    return "Unknown MeshletCullerError";
}

MeshletCuller::MeshletCuller(PrivateToken) noexcept {}

MeshletCuller::MeshletCuller(MeshletCuller&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_cullingParamsBuffer(std::move(other.m_cullingParamsBuffer))
    , m_cullingOutputBuffer(std::move(other.m_cullingOutputBuffer))
    , m_cullingReadbackBuffer(std::move(other.m_cullingReadbackBuffer))
    , m_indirectBuffer(std::move(other.m_indirectBuffer))
    , m_countBuffer(std::move(other.m_countBuffer))
    , m_frozenCullingParams(other.m_frozenCullingParams)
    , m_settings(other.m_settings)
    , m_lastVisibleMeshlets(other.m_lastVisibleMeshlets)
    , m_maxDrawCount(other.m_maxDrawCount)
    , m_debugName(std::move(other.m_debugName)) {
}

MeshletCuller& MeshletCuller::operator=(MeshletCuller &&other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_cullingParamsBuffer = std::move(other.m_cullingParamsBuffer);
        m_cullingOutputBuffer = std::move(other.m_cullingOutputBuffer);
        m_cullingReadbackBuffer = std::move(other.m_cullingReadbackBuffer);
        m_indirectBuffer = std::move(other.m_indirectBuffer);
        m_countBuffer = std::move(other.m_countBuffer);
        m_frozenCullingParams = other.m_frozenCullingParams;
        m_settings = other.m_settings;
        m_lastVisibleMeshlets = other.m_lastVisibleMeshlets;
        m_maxDrawCount = other.m_maxDrawCount;
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void MeshletCuller::Destroy() noexcept {
    m_countBuffer.reset();
    m_indirectBuffer.reset();
    m_cullingReadbackBuffer.reset();
    m_cullingOutputBuffer.reset();
    m_cullingParamsBuffer.reset();
    m_context = nullptr;
}

std::expected<std::unique_ptr<MeshletCuller>, MeshletCullerError>
MeshletCuller::Create(const rhi::Context& context, const MeshletCullerCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletCuller::Create", ::vpx::profile_color::Renderer);

    auto culler = std::make_unique<MeshletCuller>(PrivateToken{});
    culler->m_context = &context;
    culler->m_maxDrawCount = (info.maxDrawCount > 0) ? info.maxDrawCount : 1;
    culler->m_debugName = info.debugName;

    auto allocRes = culler->AllocateBuffers(context);
    if (!allocRes.has_value()) {
        return std::unexpected(allocRes.error());
    }

    VPX_LOG_INFO(Render, "Initialized '{}' (maxDrawCount: {})", culler->m_debugName, culler->m_maxDrawCount);
    return culler;
}

std::expected<void, MeshletCullerError> MeshletCuller::AllocateBuffers(const rhi::Context &context) noexcept {
    auto cpRes = rhi::Buffer::Create({
        .context = &context,
        .size = rhi::k_MaxFramesInFlight * sizeof(GpuCullingParams),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = m_debugName + "_ParamsBuffer"
    });
    if (!cpRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_cullingParamsBuffer = std::move(cpRes.value());

    auto coRes = rhi::Buffer::Create({
        .context = &context,
        .size = rhi::k_MaxFramesInFlight * k_SlotAlignment,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_OutputBuffer"
    });
    if (!coRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_cullingOutputBuffer = std::move(coRes.value());

    auto rbRes = rhi::Buffer::Create({
        .context = &context,
        .size = rhi::k_MaxFramesInFlight * k_SlotAlignment,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .memoryType = rhi::BufferMemoryType::Readback,
        .debugName = m_debugName + "_ReadbackBuffer"
    });
    if (!rbRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_cullingReadbackBuffer = std::move(rbRes.value());


    constexpr VkBufferUsageFlags k_IndirectUsage =
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    auto indRes = rhi::Buffer::Create({
        .context = &context,
        .size = rhi::k_MaxFramesInFlight * m_maxDrawCount * sizeof(VkDrawMeshTasksIndirectCommandEXT),
        .usage = k_IndirectUsage,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = m_debugName + "_IndirectCmdBuffer"
    });
    if (!indRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_indirectBuffer = std::move(indRes.value());

    auto cntRes = rhi::Buffer::Create({
        .context = &context,
        .size = rhi::k_MaxFramesInFlight * k_SlotAlignment,
        .usage = k_IndirectUsage,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = m_debugName + "_DrawCountBuffer"
    });
    if (!cntRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_countBuffer = std::move(cntRes.value());

    return {};
}

uint32_t MeshletCuller::ReadbackTelemetry(uint32_t frameIndex) noexcept {
    if (!m_cullingReadbackBuffer) {
        return 0;
    }

    const size_t slotOffset = frameIndex * k_SlotAlignment;
    m_cullingReadbackBuffer->Invalidate(sizeof(GpuCullingOutputs), slotOffset);

    const auto* basePtr = static_cast<const std::byte*>(m_cullingReadbackBuffer->GetMappedData());
    if (basePtr) {
        const void* slotPtr = basePtr + slotOffset;
        const auto* output = static_cast<const GpuCullingOutputs*>(slotPtr);
        m_lastVisibleMeshlets = output->visibleMeshlets;
    }
    return m_lastVisibleMeshlets;
}

MeshletPushConstants MeshletCuller::Prepare(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    const Camera &camera,
    const MeshletModel &model,
    const glm::mat4 &mvp,
    const glm::mat4 &modelMatrix,
    float time
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletCuller::Prepare", ::vpx::profile_color::Renderer);

    GpuCullingParams currentParams{ .cameraPos = glm::vec4(camera.GetPosition(), 1.0f) };
    const auto planes = camera.GetFrustumPlanes();
    std::ranges::copy(planes, currentParams.frustumPlanes);

    if (!m_settings.freezeView) {
        m_frozenCullingParams = currentParams;
    }

    m_cullingParamsBuffer->Upload(&m_frozenCullingParams, sizeof(GpuCullingParams), frameIndex * sizeof(GpuCullingParams));
    vkCmdFillBuffer(cmd, m_cullingOutputBuffer->GetHandle(), frameIndex * k_SlotAlignment, sizeof(GpuCullingOutputs), 0);

    const uint32_t totalMeshlets = model.GetTotalMeshlets();
    const VkDrawMeshTasksIndirectCommandEXT indirectCmd{
        .groupCountX = (totalMeshlets + 31u) / 32u,
        .groupCountY = 1u,
        .groupCountZ = 1u
    };
    const uint32_t drawCount = (totalMeshlets > 0) ? 1u : 0u;
    m_indirectBuffer->Upload(&indirectCmd, sizeof(indirectCmd), GetIndirectOffset(frameIndex));
    m_countBuffer->Upload(&drawCount, sizeof(drawCount), GetCountOffset(frameIndex));

    // Synchronize host uploads (culling params + indirect cmd/count) and transfer fill (telemetry reset)
    VkMemoryBarrier2 cullingBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
    };
    VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = nullptr,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &cullingBarrier
    };
    vkCmdPipelineBarrier2(cmd, &dependencyInfo);

    uint32_t cullingFlags = 0;
    if (m_settings.enableFrustum) cullingFlags |= (1u << 0);
    if (m_settings.enableCone)    cullingFlags |= (1u << 1);
    if (m_settings.freezeView)    cullingFlags |= (1u << 2);

    return MeshletPushConstants{
        .modelViewProjection = mvp,
        .modelMatrix = modelMatrix,
        .vertexBufferAddress = model.GetVertexPositionBufferAddress(),
        .meshletBufferAddress = model.GetMeshletBufferAddress(),
        .meshletVerticesAddress = model.GetMeshletVerticesAddress(),
        .meshletTrianglesAddress = model.GetMeshletTrianglesAddress(),
        .meshletBoundsAddress = model.GetMeshletBoundsAddress(),
        .cullingParamsAddress = GetCullingParamsAddress(frameIndex),
        .cullingOutputAddress = GetCullingOutputAddress(frameIndex),
        .time = time,
        .totalMeshlets = totalMeshlets,
        .instanceID = 0,
        .materialID = 0,
        .cullingFlags = cullingFlags,
        ._pad = 0
    };
}

void MeshletCuller::RecordTelemetryCopy(VkCommandBuffer cmd, uint32_t frameIndex) const noexcept {
    if (!m_cullingOutputBuffer || !m_cullingReadbackBuffer) {
        return;
    }

    // 1. Wait for Task Shader InterlockedAdd to finish before DMA copy
    VkMemoryBarrier2 preCopyBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT
    };
    VkDependencyInfo preCopyDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = nullptr,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &preCopyBarrier
    };
    vkCmdPipelineBarrier2(cmd, &preCopyDep);

    // 2. Copy 4-byte GpuCullingOutputs from DeviceLocal VRAM to Host-Cached Readback RAM
    const VkDeviceSize slotOffset = frameIndex * k_SlotAlignment;
    VkBufferCopy2 copyRegion{
        .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
        .pNext = nullptr,
        .srcOffset = slotOffset,
        .dstOffset = slotOffset,
        .size = sizeof(GpuCullingOutputs)
    };
    VkCopyBufferInfo2 copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
        .pNext = nullptr,
        .srcBuffer = m_cullingOutputBuffer->GetHandle(),
        .dstBuffer = m_cullingReadbackBuffer->GetHandle(),
        .regionCount = 1,
        .pRegions = &copyRegion
    };
    vkCmdCopyBuffer2(cmd, &copyInfo);

    // 3. Make DMA copy visible to Host CPU readback once frame timeline semaphore signals
    VkMemoryBarrier2 postCopyBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT
    };
    VkDependencyInfo postCopyDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = nullptr,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &postCopyBarrier
    };
    vkCmdPipelineBarrier2(cmd, &postCopyDep);
}

} // End of namespace vpx::renderer
