#include "renderer/scene/meshlet_culler.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "renderer/scene/camera.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <format>
#include <utility>

namespace vpx::renderer {

namespace {

[[nodiscard]] VkBufferMemoryBarrier2 MakeBufferBarrier(
    VkBuffer buffer,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess,
    VkDeviceSize offset = 0u,
    VkDeviceSize size = VK_WHOLE_SIZE
) noexcept {
    return VkBufferMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = srcStage,
        .srcAccessMask = srcAccess,
        .dstStageMask = dstStage,
        .dstAccessMask = dstAccess,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = buffer,
        .offset = offset,
        .size = size
    };
}

} // namespace

std::string_view MeshletCullerErrorToString(MeshletCullerError error) noexcept {
    switch (error) {
        case MeshletCullerError::BufferAllocationFailed: return "Failed to allocate GPU culling or indirect draw buffers";
        case MeshletCullerError::PipelineCreationFailed: return "Failed to create compute culling pipeline";
    }
    return "Unknown MeshletCullerError";
}

MeshletCuller::MeshletCuller(PrivateToken) noexcept {}

MeshletCuller::MeshletCuller(MeshletCuller&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_cullPipeline(std::move(other.m_cullPipeline))
    , m_finalizePipeline(std::move(other.m_finalizePipeline))
    , m_cullingParamsBuffer(std::move(other.m_cullingParamsBuffer))
    , m_cullingOutputBuffer(std::move(other.m_cullingOutputBuffer))
    , m_cullingReadbackBuffer(std::move(other.m_cullingReadbackBuffer))
    , m_cullCountersBuffer(std::move(other.m_cullCountersBuffer))
    , m_indirectBuffer(std::move(other.m_indirectBuffer))
    , m_phase2DispatchIndirectBuffer(std::move(other.m_phase2DispatchIndirectBuffer))
    , m_visibleOpaqueIdsBuffer(std::move(other.m_visibleOpaqueIdsBuffer))
    , m_visibleMaskIdsBuffer(std::move(other.m_visibleMaskIdsBuffer))
    , m_phase2CandidateIdsBuffer(std::move(other.m_phase2CandidateIdsBuffer))
    , m_frozenCullingParams(other.m_frozenCullingParams)
    , m_lastTelemetry(other.m_lastTelemetry)
    , m_settings(other.m_settings)
    , m_meshletCapacity(std::exchange(other.m_meshletCapacity, 0u))
    , m_debugName(std::move(other.m_debugName)) {}

MeshletCuller& MeshletCuller::operator=(MeshletCuller&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_cullPipeline = std::move(other.m_cullPipeline);
        m_finalizePipeline = std::move(other.m_finalizePipeline);
        m_cullingParamsBuffer = std::move(other.m_cullingParamsBuffer);
        m_cullingOutputBuffer = std::move(other.m_cullingOutputBuffer);
        m_cullingReadbackBuffer = std::move(other.m_cullingReadbackBuffer);
        m_cullCountersBuffer = std::move(other.m_cullCountersBuffer);
        m_indirectBuffer = std::move(other.m_indirectBuffer);
        m_phase2DispatchIndirectBuffer = std::move(other.m_phase2DispatchIndirectBuffer);
        m_visibleOpaqueIdsBuffer = std::move(other.m_visibleOpaqueIdsBuffer);
        m_visibleMaskIdsBuffer = std::move(other.m_visibleMaskIdsBuffer);
        m_phase2CandidateIdsBuffer = std::move(other.m_phase2CandidateIdsBuffer);
        m_frozenCullingParams = other.m_frozenCullingParams;
        m_settings = other.m_settings;
        m_lastTelemetry = other.m_lastTelemetry;
        m_meshletCapacity = std::exchange(other.m_meshletCapacity, 0u);
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void MeshletCuller::Destroy() noexcept {
    m_phase2CandidateIdsBuffer.reset();
    m_visibleMaskIdsBuffer.reset();
    m_visibleOpaqueIdsBuffer.reset();
    m_phase2DispatchIndirectBuffer.reset();
    m_indirectBuffer.reset();
    m_cullCountersBuffer.reset();
    m_cullingReadbackBuffer.reset();
    m_cullingOutputBuffer.reset();
    m_cullingParamsBuffer.reset();
    m_finalizePipeline.reset();
    m_cullPipeline.reset();
    m_meshletCapacity = 0u;
    m_context = nullptr;
}

std::expected<std::unique_ptr<MeshletCuller>, MeshletCullerError>
MeshletCuller::Create(const rhi::Context& context, const MeshletCullerCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletCuller::Create", ::vpx::profile_color::Renderer);

    auto culler = std::make_unique<MeshletCuller>(PrivateToken{});
    auto initRes = culler->InitInternal(context, info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return culler;
}

std::expected<void, MeshletCullerError>
MeshletCuller::InitInternal(const rhi::Context& context, const MeshletCullerCreateInfo& info) noexcept {
    m_context = &context;
    m_debugName = info.debugName;

    std::vector<VkDescriptorSetLayout> externalLayouts;
    if (info.bindlessSetLayout != VK_NULL_HANDLE) {
        externalLayouts.push_back(info.bindlessSetLayout);
    }

    const std::string cullPipeName = std::format("{}_CullCompute", m_debugName);
    auto cullPipeRes = rhi::ComputePipeline::Create(context, rhi::ComputePipelineCreateInfo{
        .shaderPath = info.cullShaderPath,
        .entryPoint = "main",
        .usePushDescriptors = false,
        .externalDescriptorSetLayouts = std::move(externalLayouts),
        .pushConstantSize = sizeof(ComputeCullPushConstants),
        .debugName = cullPipeName
    });
    if (!cullPipeRes.has_value()) {
        VPX_LOG_ERROR(Render, "MeshletCuller: failed to create cull compute pipeline '{}': {}",
                      cullPipeName, rhi::ComputePipelineErrorToString(cullPipeRes.error()));
        return std::unexpected(MeshletCullerError::PipelineCreationFailed);
    }
    m_cullPipeline = std::move(cullPipeRes.value());

    const std::string finPipeName = std::format("{}_FinalizeCompute", m_debugName);
    auto finPipeRes = rhi::ComputePipeline::Create(context, rhi::ComputePipelineCreateInfo{
        .shaderPath = info.finalizeShaderPath,
        .entryPoint = "main",
        .usePushDescriptors = false,
        .pushConstantSize = sizeof(CullFinalizePushConstants),
        .debugName = finPipeName
    });
    if (!finPipeRes.has_value()) {
        VPX_LOG_ERROR(Render, "MeshletCuller: failed to create finalize compute pipeline '{}': {}",
                      finPipeName, rhi::ComputePipelineErrorToString(finPipeRes.error()));
        Destroy();
        return std::unexpected(MeshletCullerError::PipelineCreationFailed);
    }
    m_finalizePipeline = std::move(finPipeRes.value());

    if (auto staticRes = AllocateStaticBuffers(context); !staticRes.has_value()) {
        Destroy();
        return staticRes;
    }

    const uint32_t initCap = std::max(1u, info.initialCapacity);
    if (auto idRes = AllocateIdBuffers(context, initCap); !idRes.has_value()) {
        Destroy();
        return idRes;
    }

    VPX_LOG_INFO(Render, "Initialized Compute MeshletCuller '{}' (capacity: {} meshlets)",
                 m_debugName, m_meshletCapacity);
    return {};
}

std::expected<void, MeshletCullerError> MeshletCuller::AllocateStaticBuffers(const rhi::Context& context) noexcept {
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
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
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
    // Zero-initialize host readback slots so frames 0..1 never read indeterminate bytes before first DMA copy.
    if (void* mapped = m_cullingReadbackBuffer->GetMappedData()) {
        std::memset(mapped, 0, rhi::k_MaxFramesInFlight * k_SlotAlignment);
    }

    auto cntRes = rhi::Buffer::Create({
        .context = &context,
        .size = sizeof(GpuCullCounters),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_CullCountersBuffer"
    });
    if (!cntRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_cullCountersBuffer = std::move(cntRes.value());

    constexpr VkBufferUsageFlags k_IndirectUsage =
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    auto indRes = rhi::Buffer::Create({
        .context = &context,
        .size = k_IndirectSlotCount * sizeof(VkDrawMeshTasksIndirectCommandEXT),
        .usage = k_IndirectUsage,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_IndirectCmdBuffer"
    });
    if (!indRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_indirectBuffer = std::move(indRes.value());

    auto p2IndRes = rhi::Buffer::Create({
        .context = &context,
        .size = sizeof(VkDispatchIndirectCommand),
        .usage = k_IndirectUsage,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_Phase2DispatchIndirectBuffer"
    });
    if (!p2IndRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    m_phase2DispatchIndirectBuffer = std::move(p2IndRes.value());

    return {};
}

std::expected<void, MeshletCullerError>
MeshletCuller::AllocateIdBuffers(const rhi::Context& context, uint32_t capacity) noexcept {
    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(capacity) * sizeof(uint32_t);
    constexpr VkBufferUsageFlags k_IdUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    auto opaqueRes = rhi::Buffer::Create({
        .context = &context,
        .size = byteSize,
        .usage = k_IdUsage,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_VisibleOpaqueIds"
    });
    if (!opaqueRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);

    auto maskRes = rhi::Buffer::Create({
        .context = &context,
        .size = byteSize,
        .usage = k_IdUsage,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_VisibleMaskIds"
    });
    if (!maskRes.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);

    auto p2Res = rhi::Buffer::Create({
        .context = &context,
        .size = byteSize,
        .usage = k_IdUsage,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = m_debugName + "_Phase2CandidateIds"
    });
    if (!p2Res.has_value()) return std::unexpected(MeshletCullerError::BufferAllocationFailed);

    m_visibleOpaqueIdsBuffer = std::move(opaqueRes.value());
    m_visibleMaskIdsBuffer = std::move(maskRes.value());
    m_phase2CandidateIdsBuffer = std::move(p2Res.value());
    m_meshletCapacity = capacity;
    return {};
}

std::expected<void, MeshletCullerError> MeshletCuller::EnsureCapacity(uint32_t totalMeshlets) noexcept {
    // Bit 31 of visData.x encodes the Phase 2 debug tag (0xFFFFFFFF is sky sentinel).
    constexpr uint32_t k_MaxTaggedMeshlets = 0x7FFFFFFFu;
    if (totalMeshlets >= k_MaxTaggedMeshlets) {
        VPX_LOG_ERROR(Render, "MeshletCuller::EnsureCapacity: totalMeshlets {} exceeds 31-bit tagged limit", totalMeshlets);
        return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    }
    if (totalMeshlets <= m_meshletCapacity) {
        return {};
    }
    if (!m_context || m_context->GetDevice() == VK_NULL_HANDLE) {
        return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    }

    // Rare growth path (initial capacity is 65536 meshlets); wait idle so old ID buffers aren't in flight.
    const VkResult waitRes = vkDeviceWaitIdle(m_context->GetDevice());
    VPX_VK_CHECK(waitRes, "vkDeviceWaitIdle (MeshletCuller::EnsureCapacity)");
    if (waitRes != VK_SUCCESS) {
        return std::unexpected(MeshletCullerError::BufferAllocationFailed);
    }
    const uint32_t newCap = std::max(totalMeshlets, m_meshletCapacity * 2u);
    auto res = AllocateIdBuffers(*m_context, newCap);
    if (res.has_value()) {
        VPX_LOG_INFO(Render, "Expanded '{}' ID buffer capacity to {} meshlets", m_debugName, m_meshletCapacity);
    }
    return res;
}

const GpuCullingOutputs& MeshletCuller::ReadbackTelemetry(uint32_t frameIndex) noexcept {
    if (!m_cullingReadbackBuffer) {
        return m_lastTelemetry;
    }

    const size_t slotOffset = frameIndex * k_SlotAlignment;
    m_cullingReadbackBuffer->Invalidate(sizeof(GpuCullingOutputs), slotOffset);

    const auto* basePtr = static_cast<const std::byte*>(m_cullingReadbackBuffer->GetMappedData());
    if (basePtr) {
        std::memcpy(&m_lastTelemetry, basePtr + slotOffset, sizeof(GpuCullingOutputs));
        m_lastTelemetry.visibleMeshlets = m_lastTelemetry.phase1Visible + m_lastTelemetry.phase2Rescued;
    }
    return m_lastTelemetry;
}

uint32_t MeshletCuller::UpdateCullingParams(uint32_t frameIndex, const Camera& camera) noexcept {
    GpuCullingParams currentParams{ .cameraPos = glm::vec4(camera.GetPosition(), 1.0f) };
    const auto planes = camera.GetFrustumPlanes();
    std::ranges::copy(planes, currentParams.frustumPlanes);

    if (!m_settings.freezeView) {
        m_frozenCullingParams = currentParams;
    }

    m_cullingParamsBuffer->Upload(
        &m_frozenCullingParams,
        sizeof(GpuCullingParams),
        static_cast<size_t>(frameIndex) * sizeof(GpuCullingParams)
    );

    uint32_t cullingFlags = 0;
    if (m_settings.enableFrustum) cullingFlags |= (1u << 0);
    if (m_settings.enableCone)    cullingFlags |= (1u << 1);
    return cullingFlags;
}

void MeshletCuller::RecordPhase1Cull(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    VkDescriptorSet bindlessSet,
    VkDeviceAddress frameUniformsAddr,
    uint32_t totalMeshlets,
    uint32_t cullingFlags,
    TracyVkCtx gpuProfileCtx
) noexcept {
    if (!m_cullPipeline || !m_finalizePipeline || !m_cullCountersBuffer || !m_indirectBuffer) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("MeshletCuller::RecordPhase1Cull", ::vpx::profile_color::Compute);
    VPX_GPU_PROFILE_ZONE(gpuProfileCtx, cmd, "Phase 1 Compute Cull");

    // Pre-fill execution barrier (B0): wait for prior frame's mesh/compute reads of single-buffered
    // cullCounters before vkCmdFillBuffer zeroes it in TRANSFER_BIT.
    const VkBufferMemoryBarrier2 preFillBarrier = MakeBufferBarrier(
        m_cullCountersBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_CLEAR_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT
    );
    const VkDependencyInfo preFillDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = 1u,
        .pBufferMemoryBarriers = &preFillBarrier
    };
    vkCmdPipelineBarrier2(cmd, &preFillDep);

    vkCmdFillBuffer(cmd, m_cullCountersBuffer->GetHandle(), 0u, sizeof(GpuCullCounters), 0u);
    vkCmdFillBuffer(
        cmd,
        m_cullingOutputBuffer->GetHandle(),
        static_cast<VkDeviceSize>(frameIndex) * k_SlotAlignment,
        sizeof(GpuCullingOutputs),
        0u
    );

    // Barrier B1:
    // - Clear writes (cullCounters, cullingOutput) & host upload (cullingParams) -> Compute read/write
    // - Prior frame's mesh/indirect/compute reads of single-buffered ID & indirect buffers -> Compute write
    const std::array<VkBufferMemoryBarrier2, 8> b1Barriers = {{
        MakeBufferBarrier(
            m_cullCountersBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_cullingOutputBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            static_cast<VkDeviceSize>(frameIndex) * k_SlotAlignment,
            sizeof(GpuCullingOutputs)
        ),
        MakeBufferBarrier(
            m_cullingParamsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            static_cast<VkDeviceSize>(frameIndex) * sizeof(GpuCullingParams),
            sizeof(GpuCullingParams)
        ),
        MakeBufferBarrier(
            m_visibleOpaqueIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_visibleMaskIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_phase2CandidateIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_indirectBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_phase2DispatchIndirectBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        )
    }};
    const VkDependencyInfo b1Dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = static_cast<uint32_t>(b1Barriers.size()),
        .pBufferMemoryBarriers = b1Barriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &b1Dep);

    // 1. Phase 1 Compute Cull Dispatch
    if (totalMeshlets > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cullPipeline->GetHandle());
        if (bindlessSet != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(
                cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cullPipeline->GetLayout(), 0u, 1u, &bindlessSet, 0u, nullptr
            );
        }

        const ComputeCullPushConstants cullPC{
            .frameUniformsAddr = frameUniformsAddr,
            .cullCountersAddr = m_cullCountersBuffer->GetDeviceAddress(),
            .cullingFlags = cullingFlags,
            .isPhase2 = 0u
        };
        vkCmdPushConstants(
            cmd, m_cullPipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(cullPC), &cullPC
        );
        vkCmdDispatch(cmd, (totalMeshlets + 63u) / 64u, 1u, 1u);

        // Barrier B1f: Phase 1 atomic counter writes -> Finalize 1 read
        const VkBufferMemoryBarrier2 b1fBarrier = MakeBufferBarrier(
            m_cullCountersBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        const VkDependencyInfo b1fDep{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1u,
            .pBufferMemoryBarriers = &b1fBarrier
        };
        vkCmdPipelineBarrier2(cmd, &b1fDep);
    }

    // 2. Finalize 1 (1-thread): builds 2D indirect draw commands (Slots 0/1) & Phase 2 dispatch cmd
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_finalizePipeline->GetHandle());
    const CullFinalizePushConstants finPC{
        .cullCountersAddr = m_cullCountersBuffer->GetDeviceAddress(),
        .indirectCmdAddr = m_indirectBuffer->GetDeviceAddress(),
        .phase2DispatchIndirectAddr = m_phase2DispatchIndirectBuffer->GetDeviceAddress(),
        .isPhase2 = 0u
    };
    vkCmdPushConstants(
        cmd, m_finalizePipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(finPC), &finPC
    );
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    // Barrier B2: Compute writes -> DrawIndirect (indirectBuffer) & Direct Mesh Shaders (visibleIds, cullCounters)
    const std::array<VkBufferMemoryBarrier2, 4> b2Barriers = {{
        MakeBufferBarrier(
            m_indirectBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
        ),
        MakeBufferBarrier(
            m_visibleOpaqueIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        ),
        MakeBufferBarrier(
            m_visibleMaskIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        ),
        MakeBufferBarrier(
            m_cullCountersBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        )
    }};
    const VkDependencyInfo b2Dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = static_cast<uint32_t>(b2Barriers.size()),
        .pBufferMemoryBarriers = b2Barriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &b2Dep);
}

void MeshletCuller::RecordPhase2Cull(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    VkDescriptorSet bindlessSet,
    VkDeviceAddress frameUniformsAddr,
    uint32_t cullingFlags,
    TracyVkCtx gpuProfileCtx
) noexcept {
    if (!m_cullPipeline || !m_finalizePipeline || !m_cullCountersBuffer || !m_indirectBuffer) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("MeshletCuller::RecordPhase2Cull", ::vpx::profile_color::Compute);
    VPX_GPU_PROFILE_ZONE(gpuProfileCtx, cmd, "Phase 2 Compute Cull");

    // Barrier B4b:
    // - Phase 1 Finalize write -> DrawIndirect read (phase2DispatchIndirect)
    // - Phase 1 Cull writes -> Phase 2 Cull reads/atomics (phase2Candidates, cullCounters, cullingOutput)
    // - Phase 1 Direct Mesh Shader reads -> Phase 2 Compute writes (cullCounters, visibleOpaqueIds, visibleMaskIds)
    const std::array<VkBufferMemoryBarrier2, 6> b4bBarriers = {{
        MakeBufferBarrier(
            m_phase2DispatchIndirectBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
        ),
        MakeBufferBarrier(
            m_phase2CandidateIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        ),
        MakeBufferBarrier(
            m_cullCountersBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_cullingOutputBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            static_cast<VkDeviceSize>(frameIndex) * k_SlotAlignment,
            sizeof(GpuCullingOutputs)
        ),
        MakeBufferBarrier(
            m_visibleOpaqueIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        MakeBufferBarrier(
            m_visibleMaskIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        )
    }};
    const VkDependencyInfo b4bDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = static_cast<uint32_t>(b4bBarriers.size()),
        .pBufferMemoryBarriers = b4bBarriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &b4bDep);

    // 1. Phase 2 Compute Cull (GPU-driven indirect dispatch over phase2CandidateCount)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cullPipeline->GetHandle());
    if (bindlessSet != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cullPipeline->GetLayout(), 0u, 1u, &bindlessSet, 0u, nullptr
        );
    }
    const ComputeCullPushConstants cullPC{
        .frameUniformsAddr = frameUniformsAddr,
        .cullCountersAddr = m_cullCountersBuffer->GetDeviceAddress(),
        .cullingFlags = cullingFlags,
        .isPhase2 = 1u
    };
    vkCmdPushConstants(
        cmd, m_cullPipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(cullPC), &cullPC
    );
    vkCmdDispatchIndirect(cmd, m_phase2DispatchIndirectBuffer->GetHandle(), 0u);

    // Barrier B4f: Phase 2 counter writes -> Finalize 2 read; Phase 1 DrawIndirect read -> Finalize 2 write
    const std::array<VkBufferMemoryBarrier2, 2> b4fBarriers = {{
        MakeBufferBarrier(
            m_cullCountersBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        ),
        MakeBufferBarrier(
            m_indirectBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        )
    }};
    const VkDependencyInfo b4fDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = static_cast<uint32_t>(b4fBarriers.size()),
        .pBufferMemoryBarriers = b4fBarriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &b4fDep);

    // 2. Finalize 2 (1-thread): builds 2D indirect draw commands (Slots 2/3)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_finalizePipeline->GetHandle());
    const CullFinalizePushConstants finPC{
        .cullCountersAddr = m_cullCountersBuffer->GetDeviceAddress(),
        .indirectCmdAddr = m_indirectBuffer->GetDeviceAddress(),
        .phase2DispatchIndirectAddr = m_phase2DispatchIndirectBuffer->GetDeviceAddress(),
        .isPhase2 = 1u
    };
    vkCmdPushConstants(
        cmd, m_finalizePipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(finPC), &finPC
    );
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    // Barrier B5c: Phase 2 Compute writes -> DrawIndirect & Direct Mesh Shaders
    const std::array<VkBufferMemoryBarrier2, 4> b5cBarriers = {{
        MakeBufferBarrier(
            m_indirectBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
        ),
        MakeBufferBarrier(
            m_visibleOpaqueIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        ),
        MakeBufferBarrier(
            m_visibleMaskIdsBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        ),
        MakeBufferBarrier(
            m_cullCountersBuffer->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        )
    }};
    const VkDependencyInfo b5cDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = static_cast<uint32_t>(b5cBarriers.size()),
        .pBufferMemoryBarriers = b5cBarriers.data()
    };
    vkCmdPipelineBarrier2(cmd, &b5cDep);
}

void MeshletCuller::RecordTelemetryCopy(VkCommandBuffer cmd, uint32_t frameIndex) const noexcept {
    if (!m_cullingOutputBuffer || !m_cullingReadbackBuffer) {
        return;
    }

    const VkDeviceSize slotOffset = static_cast<VkDeviceSize>(frameIndex) * k_SlotAlignment;

    // 1. Wait for Compute Culler InterlockedAdd to finish before DMA copy
    const VkBufferMemoryBarrier2 preCopyBarrier = MakeBufferBarrier(
        m_cullingOutputBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT,
        slotOffset,
        sizeof(GpuCullingOutputs)
    );
    const VkDependencyInfo preCopyDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = 1u,
        .pBufferMemoryBarriers = &preCopyBarrier
    };
    vkCmdPipelineBarrier2(cmd, &preCopyDep);

    // 2. Copy GpuCullingOutputs from DeviceLocal VRAM to Host-Cached Readback RAM
    const VkBufferCopy2 copyRegion{
        .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
        .pNext = nullptr,
        .srcOffset = slotOffset,
        .dstOffset = slotOffset,
        .size = sizeof(GpuCullingOutputs)
    };
    const VkCopyBufferInfo2 copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
        .pNext = nullptr,
        .srcBuffer = m_cullingOutputBuffer->GetHandle(),
        .dstBuffer = m_cullingReadbackBuffer->GetHandle(),
        .regionCount = 1u,
        .pRegions = &copyRegion
    };
    vkCmdCopyBuffer2(cmd, &copyInfo);

    // 3. Make DMA copy visible to Host CPU readback once frame timeline semaphore signals
    const VkBufferMemoryBarrier2 postCopyBarrier = MakeBufferBarrier(
        m_cullingReadbackBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT,
        slotOffset,
        sizeof(GpuCullingOutputs)
    );
    const VkDependencyInfo postCopyDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = 1u,
        .pBufferMemoryBarriers = &postCopyBarrier
    };
    vkCmdPipelineBarrier2(cmd, &postCopyDep);
}

} // End of namespace vpx::renderer
