#include "renderer/scene/acceleration_structure_manager.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "renderer/scene/meshlet.h"
#include "renderer/scene/meshlet_model.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <array>
#include <utility>

namespace vpx::renderer {

std::string_view AsManagerErrorToString(AsManagerError error) noexcept {
    switch (error) {
        case AsManagerError::InvalidContext:          return "Invalid Context provided to AccelerationStructureManager";
        case AsManagerError::UnsupportedHardware:     return "Hardware does not support ray query / AS";
        case AsManagerError::QueryPoolCreationFailed: return "Failed to create AS compaction VkQueryPool";
        case AsManagerError::BufferAllocationFailed:  return "Failed to allocate AS scratch or instance buffer";
        case AsManagerError::AsCreationFailed:        return "Failed to create BLAS/TLAS";
    }
    return "Unknown AccelerationStructureManager Error";
}

AccelerationStructureManager::AccelerationStructureManager(PrivateToken) noexcept {}

AccelerationStructureManager::AccelerationStructureManager(AccelerationStructureManager&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_blas(std::move(other.m_blas))
    , m_tlas(std::move(other.m_tlas))
    , m_scratchBuffer(std::move(other.m_scratchBuffer))
    , m_instanceBuffer(std::move(other.m_instanceBuffer))
    , m_retiredAs(std::move(other.m_retiredAs))
    , m_retiredBuffers(std::move(other.m_retiredBuffers))
    , m_compactionQueryPool(std::exchange(other.m_compactionQueryPool, VK_NULL_HANDLE))
    , m_uncompactedBlasBytes(std::exchange(other.m_uncompactedBlasBytes, 0))
    , m_compactedBlasBytes(std::exchange(other.m_compactedBlasBytes, 0))
    , m_compactionBuildTimeline(std::exchange(other.m_compactionBuildTimeline, 0))
    , m_compactionQuerySlot(std::exchange(other.m_compactionQuerySlot, 0u))
    , m_blasCompacted(std::exchange(other.m_blasCompacted, false))
    , m_blasDirty(std::exchange(other.m_blasDirty, false))
    , m_tlasDirty(std::exchange(other.m_tlasDirty, false))
    , m_compactionPending(std::exchange(other.m_compactionPending, false)) {}

AccelerationStructureManager& AccelerationStructureManager::operator=(AccelerationStructureManager&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_blas = std::move(other.m_blas);
        m_tlas = std::move(other.m_tlas);
        m_scratchBuffer = std::move(other.m_scratchBuffer);
        m_instanceBuffer = std::move(other.m_instanceBuffer);
        m_retiredAs = std::move(other.m_retiredAs);
        m_retiredBuffers = std::move(other.m_retiredBuffers);
        m_compactionQueryPool = std::exchange(other.m_compactionQueryPool, VK_NULL_HANDLE);
        m_uncompactedBlasBytes = std::exchange(other.m_uncompactedBlasBytes, 0);
        m_compactedBlasBytes = std::exchange(other.m_compactedBlasBytes, 0);
        m_compactionBuildTimeline = std::exchange(other.m_compactionBuildTimeline, 0);
        m_compactionQuerySlot = std::exchange(other.m_compactionQuerySlot, 0u);
        m_blasCompacted = std::exchange(other.m_blasCompacted, false);
        m_blasDirty = std::exchange(other.m_blasDirty, false);
        m_tlasDirty = std::exchange(other.m_tlasDirty, false);
        m_compactionPending = std::exchange(other.m_compactionPending, false);
    }
    return *this;
}

std::expected<std::unique_ptr<AccelerationStructureManager>, AsManagerError>
AccelerationStructureManager::Create(const rhi::Context& context) noexcept {
    VPX_PROFILE_ZONE_COLOR("AccelerationStructureManager::Create", ::vpx::profile_color::k_Pipeline);

    if (context.GetDevice() == VK_NULL_HANDLE) {
        return std::unexpected(AsManagerError::InvalidContext);
    }
    if (!context.GetGpuInfo().rayTracing.rayQuerySupported) {
        return std::unexpected(AsManagerError::UnsupportedHardware);
    }

    auto mgr = std::make_unique<AccelerationStructureManager>(PrivateToken{});
    auto res = mgr->InitInternal(context);
    if (!res.has_value()) {
        return std::unexpected(res.error());
    }
    return mgr;
}

std::expected<void, AsManagerError>
AccelerationStructureManager::InitInternal(const rhi::Context& context) noexcept {
    m_context = &context;

    // One query slot per frame in flight so a rapid model swap never resets an in-flight query.
    const VkQueryPoolCreateInfo queryPoolInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        .queryCount = rhi::k_MaxFramesInFlight,
        .pipelineStatistics = 0
    };
    VkResult res = vkCreateQueryPool(m_context->GetDevice(), &queryPoolInfo, nullptr, &m_compactionQueryPool);
    VPX_VK_CHECK(res, "vkCreateQueryPool (AS Compaction)");
    if (res != VK_SUCCESS) {
        m_context = nullptr;
        return std::unexpected(AsManagerError::QueryPoolCreationFailed);
    }
#ifndef NDEBUG
    rhi::SetDebugObjectName(
        m_context->GetDevice(), VK_OBJECT_TYPE_QUERY_POOL, m_compactionQueryPool, "ASManager_CompactionQueryPool"
    );
#endif

    auto instRes = rhi::Buffer::Create(rhi::BufferCreateInfo{
        .context = m_context,
        .size = rhi::k_MaxFramesInFlight * sizeof(VkAccelerationStructureInstanceKHR),
        .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "ASManager_InstanceBuffer",
        .minAlignment = 16u
    });
    if (!instRes.has_value()) {
        Destroy();
        return std::unexpected(AsManagerError::BufferAllocationFailed);
    }
    m_instanceBuffer = std::move(instRes.value());

    VPX_LOG_INFO(Render, "Initialized AccelerationStructureManager (querySlots={}, scratchAlign={}B)",
                 rhi::k_MaxFramesInFlight, m_context->GetGpuInfo().rayTracing.minScratchOffsetAlignment);
    return {};
}

void AccelerationStructureManager::Destroy() noexcept {
    m_retiredAs.clear();
    m_retiredBuffers.clear();
    m_tlas.reset();
    m_blas.reset();
    m_scratchBuffer.reset();
    m_instanceBuffer.reset();

    if (m_compactionQueryPool != VK_NULL_HANDLE && m_context != nullptr && m_context->GetDevice() != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_context->GetDevice(), m_compactionQueryPool, nullptr);
        m_compactionQueryPool = VK_NULL_HANDLE;
    }

    m_uncompactedBlasBytes = 0;
    m_compactedBlasBytes = 0;
    m_compactionBuildTimeline = 0;
    m_compactionQuerySlot = 0;
    m_blasCompacted = false;
    m_blasDirty = false;
    m_tlasDirty = false;
    m_compactionPending = false;
    m_context = nullptr;
}

void AccelerationStructureManager::CollectGarbage(uint64_t completedTimeline) noexcept {
    while (!m_retiredAs.empty() && m_retiredAs.front().retirementTimeline <= completedTimeline) {
        m_retiredAs.pop_front();
    }
    while (!m_retiredBuffers.empty() && m_retiredBuffers.front().retirementTimeline <= completedTimeline) {
        m_retiredBuffers.pop_front();
    }
}

bool AccelerationStructureManager::EnsureScratchBuffer(VkDeviceSize requiredBytes, uint64_t currentTimeline) noexcept {
    if (requiredBytes == 0) {
        return true;
    }
    if (m_scratchBuffer && m_scratchBuffer->GetSize() >= requiredBytes) {
        return true;
    }

    const VkDeviceSize align = m_context->GetGpuInfo().rayTracing.minScratchOffsetAlignment;
    const VkDeviceSize allocBytes = std::max<VkDeviceSize>(requiredBytes, 1024u * 1024u);
    auto scratchRes = rhi::Buffer::Create(rhi::BufferCreateInfo{
        .context = m_context,
        .size = static_cast<size_t>(allocBytes),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "ASManager_ScratchBuffer",
        .minAlignment = align
    });
    if (!scratchRes.has_value()) {
        VPX_LOG_ERROR(Render, "ASManager failed to grow scratch buffer to {} bytes ({})",
                      allocBytes, rhi::BufferErrorToString(scratchRes.error()));
        return false;
    }
    // WHY: Defer destruction of the old scratch buffer until in-flight GPU builds referencing it complete.
    if (m_scratchBuffer) {
        m_retiredBuffers.push_back(RetiredBuffer{
            .buffer = std::move(m_scratchBuffer),
            .retirementTimeline = currentTimeline
        });
    }
    m_scratchBuffer = std::move(scratchRes.value());
    return true;
}

bool AccelerationStructureManager::RecordBlasBuild(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    uint64_t currentTimeline,
    const MeshletModel& model,
    [[maybe_unused]] TracyVkCtx gpuProfileCtx
) noexcept {
    const VkDeviceAddress vertexAddr = model.GetVertexPositionBufferAddress();
    const VkDeviceAddress indexAddr = model.GetRtIndexBufferAddress();
    const uint32_t opaqueTris = model.GetOpaqueTriangleCount();
    const uint32_t maskTris = model.GetMaskTriangleCount();
    const uint32_t totalVertices = model.GetTotalVertices();

    if (vertexAddr == 0 || indexAddr == 0 || totalVertices == 0 || (opaqueTris + maskTris) == 0) {
        m_blasDirty = false;
        return false;
    }

    std::array<VkAccelerationStructureGeometryKHR, 2> geometries{};
    std::array<VkAccelerationStructureBuildRangeInfoKHR, 2> ranges{};
    std::array<uint32_t, 2> maxPrimitiveCounts{};
    uint32_t geoCount = 0;

    auto pushGeometry = [&](uint32_t primCount, VkDeviceAddress idxAddr, VkGeometryFlagsKHR flags) noexcept {
        geometries[geoCount] = VkAccelerationStructureGeometryKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .pNext = nullptr,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .geometry = {
                .triangles = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                    .pNext = nullptr,
                    .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                    .vertexData = { .deviceAddress = vertexAddr },
                    .vertexStride = sizeof(VertexPosition),
                    .maxVertex = totalVertices - 1u,
                    .indexType = VK_INDEX_TYPE_UINT32,
                    .indexData = { .deviceAddress = idxAddr },
                    .transformData = { .deviceAddress = 0 }
                }
            },
            .flags = flags
        };
        ranges[geoCount] = VkAccelerationStructureBuildRangeInfoKHR{
            .primitiveCount = primCount,
            .primitiveOffset = 0u,
            .firstVertex = 0u,
            .transformOffset = 0u
        };
        maxPrimitiveCounts[geoCount] = primCount;
        ++geoCount;
    };

    if (opaqueTris > 0) {
        pushGeometry(opaqueTris, indexAddr, VK_GEOMETRY_OPAQUE_BIT_KHR);
    }
    if (maskTris > 0) {
        pushGeometry(maskTris, indexAddr + static_cast<VkDeviceSize>(opaqueTris) * 12u, 0u);
    }

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .pNext = nullptr,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                 VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .srcAccelerationStructure = VK_NULL_HANDLE,
        .dstAccelerationStructure = VK_NULL_HANDLE,
        .geometryCount = geoCount,
        .pGeometries = geometries.data(),
        .ppGeometries = nullptr,
        .scratchData = { .deviceAddress = 0 }
    };

    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
        .pNext = nullptr
    };
    vkGetAccelerationStructureBuildSizesKHR(
        m_context->GetDevice(),
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo,
        maxPrimitiveCounts.data(),
        &sizes
    );

    if (!EnsureScratchBuffer(sizes.buildScratchSize, currentTimeline)) {
        return false;
    }

    auto blasRes = rhi::AccelerationStructure::Create(rhi::AccelerationStructureCreateInfo{
        .context = m_context,
        .size = sizes.accelerationStructureSize,
        .debugName = "ASManager_BLAS",
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
    });
    if (!blasRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to create BLAS: {}", rhi::AccelerationStructureErrorToString(blasRes.error()));
        return false;
    }

    if (m_blas) {
        m_retiredAs.push_back(RetiredAs{ .as = std::move(m_blas), .retirementTimeline = currentTimeline });
    }
    m_blas = std::move(blasRes.value());
    m_uncompactedBlasBytes = m_blas->GetSize();
    m_compactedBlasBytes = 0;
    m_blasCompacted = false;

    buildInfo.dstAccelerationStructure = m_blas->GetHandle();
    buildInfo.scratchData.deviceAddress = m_scratchBuffer->GetDeviceAddress();

    const VkAccelerationStructureBuildRangeInfoKHR* pRange = ranges.data();
    {
        VPX_GPU_PROFILE_ZONE(gpuProfileCtx, cmd, "RT: BLAS Build");
        vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &buildInfo, &pRange);
    }

    // Barrier RT-2: BLAS build write -> compaction property query read.
    rhi::CmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
    );

    const uint32_t querySlot = frameIndex % rhi::k_MaxFramesInFlight;
    const VkAccelerationStructureKHR blasHandle = m_blas->GetHandle();
    vkCmdResetQueryPool(cmd, m_compactionQueryPool, querySlot, 1u);
    vkCmdWriteAccelerationStructuresPropertiesKHR(
        cmd,
        1u,
        &blasHandle,
        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        m_compactionQueryPool,
        querySlot
    );

    m_compactionPending = true;
    m_compactionQuerySlot = querySlot;
    m_compactionBuildTimeline = currentTimeline;
    m_blasDirty = false;
    m_tlasDirty = true;
    return true;
}

void AccelerationStructureManager::RecordCompactionIfReady(
    VkCommandBuffer cmd,
    uint64_t currentTimeline,
    uint64_t completedTimeline,
    [[maybe_unused]] TracyVkCtx gpuProfileCtx
) noexcept {
    if (!m_compactionPending || !m_blas || completedTimeline < m_compactionBuildTimeline) {
        return;
    }

    VkDeviceSize compactedSize = 0;
    const VkResult qRes = vkGetQueryPoolResults(
        m_context->GetDevice(),
        m_compactionQueryPool,
        m_compactionQuerySlot,
        1u,
        sizeof(VkDeviceSize),
        &compactedSize,
        sizeof(VkDeviceSize),
        VK_QUERY_RESULT_64_BIT
    );

    if (qRes == VK_NOT_READY) {
        return;
    }
    m_compactionPending = false;
    if (qRes != VK_SUCCESS || compactedSize == 0 || compactedSize >= m_blas->GetSize()) {
        return;
    }

    auto compactedRes = rhi::AccelerationStructure::Create(rhi::AccelerationStructureCreateInfo{
        .context = m_context,
        .size = compactedSize,
        .debugName = "ASManager_BLAS_Compacted",
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
    });
    if (!compactedRes.has_value()) {
        return;
    }

    const VkCopyAccelerationStructureInfoKHR copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .pNext = nullptr,
        .src = m_blas->GetHandle(),
        .dst = compactedRes.value()->GetHandle(),
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
    };
    {
        VPX_GPU_PROFILE_ZONE(gpuProfileCtx, cmd, "RT: BLAS Compact Copy");
        vkCmdCopyAccelerationStructureKHR(cmd, &copyInfo);
    }

    // Barrier RT-3: Compacted BLAS copy write -> TLAS build read.
    const VkPipelineStageFlags2 copyStage = m_context->GetGpuInfo().rayTracing.maintenance1Supported
        ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR
        : VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    rhi::CmdMemoryBarrier(
        cmd,
        copyStage,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
    );

    const VkDeviceSize oldSize = m_blas->GetSize();
    m_retiredAs.push_back(RetiredAs{ .as = std::move(m_blas), .retirementTimeline = currentTimeline });
    m_blas = std::move(compactedRes.value());
    m_compactedBlasBytes = m_blas->GetSize();
    m_blasCompacted = true;
    m_tlasDirty = true;

    const double savedPct = (oldSize > 0)
        ? (100.0 * static_cast<double>(oldSize - m_compactedBlasBytes) / static_cast<double>(oldSize))
        : 0.0;
    VPX_LOG_INFO(Render, "Compacted BLAS: {} KiB -> {} KiB ({:.1f}% saved)",
                 oldSize / 1024u, m_compactedBlasBytes / 1024u, savedPct);
}

void AccelerationStructureManager::RecordTlasBuild(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    uint64_t currentTimeline,
    bool blasBuiltThisCmd,
    const glm::mat4& modelMatrix,
    [[maybe_unused]] TracyVkCtx gpuProfileCtx
) noexcept {
    if (!m_tlasDirty || !m_blas) {
        return;
    }

    const uint32_t slot = frameIndex % rhi::k_MaxFramesInFlight;
    const size_t slotOffset = static_cast<size_t>(slot) * sizeof(VkAccelerationStructureInstanceKHR);
    const VkAccelerationStructureInstanceKHR instance{
        .transform = rhi::ToVkTransformMatrix(modelMatrix),
        .instanceCustomIndex = 0u,
        .mask = 0xFFu,
        .instanceShaderBindingTableRecordOffset = 0u,
        .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
        .accelerationStructureReference = m_blas->GetDeviceAddress()
    };
    m_instanceBuffer->UploadValue(instance, slotOffset);

    const VkAccelerationStructureGeometryKHR tlasGeo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .pNext = nullptr,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry = {
            .instances = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                .pNext = nullptr,
                .arrayOfPointers = VK_FALSE,
                .data = { .deviceAddress = m_instanceBuffer->GetDeviceAddress() + slotOffset }
            }
        },
        .flags = 0u
    };

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .pNext = nullptr,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .srcAccelerationStructure = VK_NULL_HANDLE,
        .dstAccelerationStructure = VK_NULL_HANDLE,
        .geometryCount = 1u,
        .pGeometries = &tlasGeo,
        .ppGeometries = nullptr,
        .scratchData = { .deviceAddress = 0 }
    };

    const uint32_t instanceCount = 1u;
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
        .pNext = nullptr
    };
    vkGetAccelerationStructureBuildSizesKHR(
        m_context->GetDevice(),
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo,
        &instanceCount,
        &sizes
    );

    // Ensure scratch buffer BEFORE emitting RT-4/RT-5 barriers.
    if (!EnsureScratchBuffer(sizes.buildScratchSize, currentTimeline)) {
        return;
    }

    // Barrier RT-4: Instance upload buffer HOST_WRITE -> AS_BUILD SHADER_READ.
    rhi::CmdBufferBarrier(
        cmd,
        m_instanceBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_SHADER_READ_BIT,
        slotOffset,
        sizeof(VkAccelerationStructureInstanceKHR)
    );

    // Barrier RT-5: Synchronize shared scratch buffer between BLAS build and TLAS build in the same command buffer.
    if (blasBuiltThisCmd) {
        rhi::CmdMemoryBarrier(
            cmd,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
        );
    }

    if (!m_tlas || m_tlas->GetSize() < sizes.accelerationStructureSize) {
        auto tlasRes = rhi::AccelerationStructure::Create(rhi::AccelerationStructureCreateInfo{
            .context = m_context,
            .size = sizes.accelerationStructureSize,
            .debugName = "ASManager_TLAS",
            .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
        });
        if (!tlasRes.has_value()) {
            VPX_LOG_ERROR(Render, "Failed to create TLAS: {}", rhi::AccelerationStructureErrorToString(tlasRes.error()));
            return;
        }
        if (m_tlas) {
            m_retiredAs.push_back(RetiredAs{ .as = std::move(m_tlas), .retirementTimeline = currentTimeline });
        }
        m_tlas = std::move(tlasRes.value());
    } else {
        // Barrier RT-7: Prior compute shader reads of existing TLAS -> TLAS overwrite.
        rhi::CmdMemoryBarrier(
            cmd,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
        );
    }

    buildInfo.dstAccelerationStructure = m_tlas->GetHandle();
    buildInfo.scratchData.deviceAddress = m_scratchBuffer->GetDeviceAddress();

    const VkAccelerationStructureBuildRangeInfoKHR range{
        .primitiveCount = 1u,
        .primitiveOffset = 0u,
        .firstVertex = 0u,
        .transformOffset = 0u
    };
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    {
        VPX_GPU_PROFILE_ZONE(gpuProfileCtx, cmd, "RT: TLAS Build");
        vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &buildInfo, &pRange);
    }

    // Barrier RT-6: TLAS build write -> compute shader ray query read.
    rhi::CmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
    );

    m_tlasDirty = false;
}

void AccelerationStructureManager::RecordBuildsAndCompaction(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    uint64_t currentTimeline,
    uint64_t completedTimeline,
    const MeshletModel& model,
    const glm::mat4& modelMatrix,
    TracyVkCtx gpuProfileCtx
) noexcept {
    if (!m_context || cmd == VK_NULL_HANDLE) {
        return;
    }

    bool blasBuiltThisCmd = false;
    if (m_blasDirty && model.GetRtIndexBufferAddress() != 0) {
        blasBuiltThisCmd = RecordBlasBuild(cmd, frameIndex, currentTimeline, model, gpuProfileCtx);
    }

    RecordCompactionIfReady(cmd, currentTimeline, completedTimeline, gpuProfileCtx);
    RecordTlasBuild(cmd, frameIndex, currentTimeline, blasBuiltThisCmd, modelMatrix, gpuProfileCtx);
}

} // namespace vpx::renderer
