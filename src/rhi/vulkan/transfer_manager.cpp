#include "rhi/vulkan/transfer_manager.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <utility>

namespace vpx::rhi {

std::string_view TransferErrorToString(TransferError error) noexcept {
    switch (error) {
        case TransferError::InvalidContext:                  return "Invalid Context provided to TransferManager";
        case TransferError::StagingAllocationFailed:         return "Failed to allocate staging ring buffer";
        case TransferError::CommandPoolCreationFailed:       return "Failed to create transfer VkCommandPool";
        case TransferError::CommandBufferAllocationFailed:   return "Failed to allocate transfer VkCommandBuffer";
        case TransferError::TimelineSemaphoreCreationFailed: return "Failed to create transfer timeline semaphore";
        case TransferError::SubmitFailed:                    return "Failed to submit transfer batch";
        case TransferError::WaitFailed:                      return "Failed waiting on transfer timeline semaphore";
    }
    return "Unknown TransferManager Error";
}

TransferManager::TransferManager(PrivateToken) noexcept {}

TransferManager::TransferManager(TransferManager&& other) noexcept
    : m_context(other.m_context)
    , m_transferQueue(other.m_transferQueue)
    , m_transferFamily(other.m_transferFamily)
    , m_graphicsFamily(other.m_graphicsFamily)
    , m_sharedGraphicsQueue(other.m_sharedGraphicsQueue)
    , m_stagingBuffer(std::move(other.m_stagingBuffer))
    , m_ring(std::move(other.m_ring))
    , m_transferTimeline(other.m_transferTimeline)
    , m_timelineCounter(other.m_timelineCounter)
    , m_batches(other.m_batches)
    , m_nextBatchIndex(other.m_nextBatchIndex) {
    other.m_context = nullptr;
    other.m_transferQueue = VK_NULL_HANDLE;
    other.m_transferFamily = 0;
    other.m_graphicsFamily = 0;
    other.m_sharedGraphicsQueue = false;
    other.m_transferTimeline = VK_NULL_HANDLE;
    other.m_timelineCounter = 0;
    other.m_batches = {};
    other.m_nextBatchIndex = 0;
}

TransferManager& TransferManager::operator=(TransferManager&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_transferQueue = other.m_transferQueue;
        m_transferFamily = other.m_transferFamily;
        m_graphicsFamily = other.m_graphicsFamily;
        m_sharedGraphicsQueue = other.m_sharedGraphicsQueue;
        m_stagingBuffer = std::move(other.m_stagingBuffer);
        m_ring = std::move(other.m_ring);
        m_transferTimeline = other.m_transferTimeline;
        m_timelineCounter = other.m_timelineCounter;
        m_batches = other.m_batches;
        m_nextBatchIndex = other.m_nextBatchIndex;

        other.m_context = nullptr;
        other.m_transferQueue = VK_NULL_HANDLE;
        other.m_transferFamily = 0;
        other.m_graphicsFamily = 0;
        other.m_sharedGraphicsQueue = false;
        other.m_transferTimeline = VK_NULL_HANDLE;
        other.m_timelineCounter = 0;
        other.m_batches = {};
        other.m_nextBatchIndex = 0;
    }
    return *this;
}

std::expected<std::unique_ptr<TransferManager>, TransferError>
TransferManager::Create(const TransferManagerCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("TransferManager::Create", ::vpx::profile_color::k_Pipeline);

    if (!info.context || info.context->GetDevice() == VK_NULL_HANDLE || info.stagingRingBytes < 2u) {
        return std::unexpected(TransferError::InvalidContext);
    }

    auto manager = std::make_unique<TransferManager>(PrivateToken{});
    auto initRes = manager->InitInternal(info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return manager;
}

std::expected<void, TransferError> TransferManager::InitInternal(const TransferManagerCreateInfo& info) noexcept {
    m_context = info.context;
    const auto& families = m_context->GetQueueFamilies();
    if (!families.transfer.has_value() || !families.graphics.has_value()) {
        return std::unexpected(TransferError::InvalidContext);
    }

    m_transferFamily = families.transfer.value();
    m_graphicsFamily = families.graphics.value();
    m_transferQueue = m_context->GetTransferQueue();
    m_sharedGraphicsQueue = (m_transferFamily == m_graphicsFamily) ||
                            (m_transferQueue == m_context->GetGraphicsQueue());

    auto stagingRes = Buffer::Create({
        .context = m_context,
        .size = info.stagingRingBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = BufferMemoryType::Upload,
        .debugName = "TransferManager_StagingRing"
    });
    if (!stagingRes.has_value()) {
        return std::unexpected(TransferError::StagingAllocationFailed);
    }
    m_stagingBuffer = std::move(stagingRes.value());
    // Software CPU Vulkan drivers (e.g. Lavapipe) execute vkCmdCopy* via CPU memcpy on worker threads,
    // so defer ASan re-poisoning until Reclaim() after the transfer timeline completes.
    const bool poisonOnRetire = (m_context->GetGpuInfo().deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU);
    m_ring = core::RingAllocator(info.stagingRingBytes, m_stagingBuffer->GetMappedData(), poisonOnRetire);

    VkDevice device = m_context->GetDevice();

    VkSemaphoreTypeCreateInfo timelineTypeInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0
    };
    VkSemaphoreCreateInfo semaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timelineTypeInfo
    };
    VkResult semRes = vkCreateSemaphore(device, &semaphoreInfo, nullptr, &m_transferTimeline);
    VPX_VK_CHECK(semRes, "vkCreateSemaphore (TransferTimeline)");
    if (semRes != VK_SUCCESS) {
        return std::unexpected(TransferError::TimelineSemaphoreCreationFailed);
    }
    SetDebugObjectName(device, VK_OBJECT_TYPE_SEMAPHORE, m_transferTimeline, "TransferManager_TimelineSemaphore");

    for (uint32_t i = 0; i < k_MaxInFlightBatches; ++i) {
        VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = m_transferFamily
        };
        VkResult poolRes = vkCreateCommandPool(device, &poolInfo, nullptr, &m_batches[i].pool);
        VPX_VK_CHECK(poolRes, "vkCreateCommandPool (Transfer)");
        if (poolRes != VK_SUCCESS) {
            return std::unexpected(TransferError::CommandPoolCreationFailed);
        }

#ifndef NDEBUG
        char poolName[48];
        auto poolNameRes = std::format_to_n(poolName, sizeof(poolName) - 1, "TransferManager_Pool_{}", i);
        *poolNameRes.out = '\0';
        SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_POOL, m_batches[i].pool, poolName);
#endif

        VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = m_batches[i].pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1
        };
        VkResult cmdRes = vkAllocateCommandBuffers(device, &allocInfo, &m_batches[i].cmd);
        VPX_VK_CHECK(cmdRes, "vkAllocateCommandBuffers (Transfer)");
        if (cmdRes != VK_SUCCESS) {
            return std::unexpected(TransferError::CommandBufferAllocationFailed);
        }

#ifndef NDEBUG
        char cmdName[48];
        auto cmdNameRes = std::format_to_n(cmdName, sizeof(cmdName) - 1, "TransferManager_Cmd_{}", i);
        *cmdNameRes.out = '\0';
        SetDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_BUFFER, m_batches[i].cmd, cmdName);
#endif
    }

    VPX_LOG_INFO(RHI, "TransferManager initialized: {} MiB staging ring, transferFamily={}, graphicsFamily={}, QFOT={}",
                 info.stagingRingBytes / (1024u * 1024u),
                 m_transferFamily,
                 m_graphicsFamily,
                 RequiresQueueOwnershipTransfer() ? "enabled" : "shared-queue");

    return {};
}

void TransferManager::Destroy() noexcept {
    if (!m_context || m_context->GetDevice() == VK_NULL_HANDLE) {
        return;
    }

    VkDevice device = m_context->GetDevice();
    if (m_timelineCounter > 0 && m_transferTimeline != VK_NULL_HANDLE) {
        WaitUntilComplete(m_timelineCounter);
    }

    for (auto& batch : m_batches) {
        if (batch.pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, batch.pool, nullptr);
            batch.pool = VK_NULL_HANDLE;
            batch.cmd = VK_NULL_HANDLE;
            batch.timelineValue = 0;
        }
    }

    if (m_transferTimeline != VK_NULL_HANDLE) {
        vkDestroySemaphore(device, m_transferTimeline, nullptr);
        m_transferTimeline = VK_NULL_HANDLE;
    }

    // Unpoison and detach staging ring before VMA destroys/unmaps the host-visible buffer
    m_ring = core::RingAllocator(0);
    m_stagingBuffer.reset();
    m_timelineCounter = 0;
    m_nextBatchIndex = 0;
    m_transferQueue = VK_NULL_HANDLE;
    m_context = nullptr;
}

uint64_t TransferManager::QueryCompletedTimeline() const noexcept {
    if (!m_context || m_transferTimeline == VK_NULL_HANDLE) {
        return 0;
    }
    uint64_t value = 0;
    VkResult res = vkGetSemaphoreCounterValue(m_context->GetDevice(), m_transferTimeline, &value);
    VPX_VK_CHECK(res, "vkGetSemaphoreCounterValue (Transfer)");
    return (res == VK_SUCCESS) ? value : 0u;
}

bool TransferManager::IsComplete(uint64_t timelineValue) const noexcept {
    if (timelineValue == 0) {
        return true;
    }
    return QueryCompletedTimeline() >= timelineValue;
}

void TransferManager::WaitUntilComplete(uint64_t timelineValue) const noexcept {
    if (timelineValue == 0 || !m_context || m_transferTimeline == VK_NULL_HANDLE) {
        return;
    }
    if (QueryCompletedTimeline() >= timelineValue) {
        return;
    }

    VPX_PROFILE_ZONE_COLOR("TransferManager::WaitUntilComplete", ::vpx::profile_color::k_Sync);
    VkSemaphoreWaitInfo waitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &m_transferTimeline,
        .pValues = &timelineValue
    };
    VkResult res = vkWaitSemaphores(m_context->GetDevice(), &waitInfo, UINT64_MAX);
    VPX_VK_CHECK(res, "vkWaitSemaphores (Transfer)");
}

std::expected<TransferManager::CommandBatch*, TransferError> TransferManager::BeginBatch() noexcept {
    CommandBatch& batch = m_batches[m_nextBatchIndex];
    m_nextBatchIndex = (m_nextBatchIndex + 1u) % k_MaxInFlightBatches;

    if (batch.timelineValue > 0 && QueryCompletedTimeline() < batch.timelineValue) {
        WaitUntilComplete(batch.timelineValue);
    }

    m_ring.Reclaim(QueryCompletedTimeline());

    VkDevice device = m_context->GetDevice();
    VkResult resetRes = vkResetCommandPool(device, batch.pool, 0);
    VPX_VK_CHECK(resetRes, "vkResetCommandPool (Transfer)");
    if (resetRes != VK_SUCCESS) {
        return std::unexpected(TransferError::SubmitFailed);
    }

    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    VkResult beginRes = vkBeginCommandBuffer(batch.cmd, &beginInfo);
    VPX_VK_CHECK(beginRes, "vkBeginCommandBuffer (Transfer)");
    if (beginRes != VK_SUCCESS) {
        return std::unexpected(TransferError::SubmitFailed);
    }

    return &batch;
}

std::expected<uint64_t, TransferError> TransferManager::SubmitBatch(
    CommandBatch& batch,
    std::span<const VkBuffer> releaseBuffers
) noexcept {
    if (!releaseBuffers.empty()) {
        constexpr size_t k_StackBarrierCap = 8;
        std::array<VkBufferMemoryBarrier2, k_StackBarrierCap> stackBarriers{};
        std::vector<VkBufferMemoryBarrier2> heapBarriers;
        VkBufferMemoryBarrier2* dstBarriers = stackBarriers.data();
        if (releaseBuffers.size() > k_StackBarrierCap) {
            heapBarriers.resize(releaseBuffers.size());
            dstBarriers = heapBarriers.data();
        }

        // Barrier: Uploaded device-local buffers, COPY_WRITE -> QFOT release (dedicated transfer)
        // or SHADER_STORAGE_READ (shared queue), making DMA writes visible to graphics/compute shaders.
        uint32_t barrierCount = 0;
        for (VkBuffer buf : releaseBuffers) {
            if (!m_sharedGraphicsQueue) {
                dstBarriers[barrierCount++] = VkBufferMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
                    .dstAccessMask = VK_ACCESS_2_NONE,
                    .srcQueueFamilyIndex = m_transferFamily,
                    .dstQueueFamilyIndex = m_graphicsFamily,
                    .buffer = buf,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE
                };
            } else {
                VkPipelineStageFlags2 dstStage =
                    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
                    VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                if (m_context && m_context->GetGpuInfo().rayTracing.rayQuerySupported) {
                    // VUID: AS builds read vertex/index inputs via SHADER_READ_BIT.
                    dstStage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                    dstAccess |= VK_ACCESS_2_SHADER_READ_BIT;
                }
                dstBarriers[barrierCount++] = VkBufferMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = dstStage,
                    .dstAccessMask = dstAccess,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = buf,
                    .offset = 0,
                    .size = VK_WHOLE_SIZE
                };
            }
        }

        VkDependencyInfo depInfo{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = barrierCount,
            .pBufferMemoryBarriers = dstBarriers
        };
        vkCmdPipelineBarrier2(batch.cmd, &depInfo);
    }

    return SubmitAndRetireBatch(batch);
}

std::expected<uint64_t, TransferError> TransferManager::SubmitAndRetireBatch(CommandBatch& batch) noexcept {
    VkResult endRes = vkEndCommandBuffer(batch.cmd);
    VPX_VK_CHECK(endRes, "vkEndCommandBuffer (Transfer)");
    if (endRes != VK_SUCCESS) {
        return std::unexpected(TransferError::SubmitFailed);
    }

    const uint64_t signalValue = m_timelineCounter + 1u;

    VkSemaphoreSubmitInfo signalInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = m_transferTimeline,
        .value = signalValue,
        .stageMask = m_sharedGraphicsQueue ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_COPY_BIT
    };
    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = batch.cmd
    };
    VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdInfo,
        .signalSemaphoreInfoCount = 1,
        .pSignalSemaphoreInfos = &signalInfo
    };

    VkResult submitRes = VK_SUCCESS;
    if (std::mutex* sharedMutex = m_context->GetSharedQueueSubmitMutex()) {
        std::lock_guard<std::mutex> lock(*sharedMutex);
        submitRes = vkQueueSubmit2(m_transferQueue, 1, &submitInfo, VK_NULL_HANDLE);
    } else {
        submitRes = vkQueueSubmit2(m_transferQueue, 1, &submitInfo, VK_NULL_HANDLE);
    }
    VPX_VK_CHECK(submitRes, "vkQueueSubmit2 (Transfer)");
    if (submitRes != VK_SUCCESS) {
        return std::unexpected(TransferError::SubmitFailed);
    }

    m_timelineCounter = signalValue;
    batch.timelineValue = signalValue;
    m_ring.Retire(signalValue);
    return signalValue;
}

std::expected<core::RingAllocation, TransferError> TransferManager::AllocateStagingOrFlush(
    size_t bytes,
    size_t alignment,
    CommandBatch*& activeBatch
) noexcept {
    m_ring.Reclaim(QueryCompletedTimeline());
    for (;;) {
        auto allocRes = m_ring.Allocate(bytes, alignment);
        if (allocRes.has_value()) {
            return allocRes.value();
        }
        if (allocRes.error() != core::RingAllocatorError::RingFull) {
            return std::unexpected(TransferError::SubmitFailed);
        }
        if (activeBatch != nullptr) {
            auto midSubmitRes = SubmitAndRetireBatch(*activeBatch);
            if (!midSubmitRes.has_value()) {
                return std::unexpected(midSubmitRes.error());
            }
            activeBatch = nullptr;
        }
        const uint64_t waitVal = m_ring.GetOldestPendingTimelineValue();
        if (waitVal == 0) {
            return std::unexpected(TransferError::SubmitFailed);
        }
        WaitUntilComplete(waitVal);
        m_ring.Reclaim(QueryCompletedTimeline());
    }
}

std::expected<TransferReceipt, TransferError>
TransferManager::UploadBuffers(std::span<const BufferUploadDesc> uploads) noexcept {
    VPX_PROFILE_ZONE_COLOR("TransferManager::UploadBuffers", ::vpx::profile_color::k_Compute);

    if (!m_context || !m_stagingBuffer) {
        return std::unexpected(TransferError::InvalidContext);
    }

    std::vector<VkBuffer> uniqueDstBuffers;
    uniqueDstBuffers.reserve(uploads.size());

    const size_t maxChunk = m_ring.GetMaxChunkSize();
    if (maxChunk == 0) {
        return std::unexpected(TransferError::StagingAllocationFailed);
    }

    CommandBatch* activeBatch = nullptr;

    for (const auto& upload : uploads) {
        if (upload.dstBuffer == VK_NULL_HANDLE || upload.data.empty()) {
            continue;
        }
        if (std::ranges::find(uniqueDstBuffers, upload.dstBuffer) == uniqueDstBuffers.end()) {
            uniqueDstBuffers.push_back(upload.dstBuffer);
        }

        size_t uploaded = 0;
        while (uploaded < upload.data.size()) {
            const size_t chunkBytes = std::min(maxChunk, upload.data.size() - uploaded);

            auto allocRes = AllocateStagingOrFlush(chunkBytes, 16u, activeBatch);
            if (!allocRes.has_value()) {
                return std::unexpected(allocRes.error());
            }
            const core::RingAllocation alloc = allocRes.value();

            if (activeBatch == nullptr) {
                auto batchRes = BeginBatch();
                if (!batchRes.has_value()) {
                    return std::unexpected(batchRes.error());
                }
                activeBatch = batchRes.value();
            }

            m_stagingBuffer->Upload(upload.data.subspan(uploaded, chunkBytes), alloc.offset);

            VkBufferCopy2 region{
                .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                .srcOffset = alloc.offset,
                .dstOffset = upload.dstOffset + uploaded,
                .size = chunkBytes
            };
            VkCopyBufferInfo2 copyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                .srcBuffer = m_stagingBuffer->GetHandle(),
                .dstBuffer = upload.dstBuffer,
                .regionCount = 1,
                .pRegions = &region
            };
            vkCmdCopyBuffer2(activeBatch->cmd, &copyInfo);

            uploaded += chunkBytes;
        }
    }

    uint64_t finalTimeline = 0;
    if (activeBatch != nullptr) {
        auto submitRes = SubmitBatch(*activeBatch, uniqueDstBuffers);
        if (!submitRes.has_value()) {
            return std::unexpected(submitRes.error());
        }
        finalTimeline = submitRes.value();
    }

    return TransferReceipt{
        .timelineValue = finalTimeline,
        .buffersNeedingAcquire = m_sharedGraphicsQueue ? std::vector<VkBuffer>{} : std::move(uniqueDstBuffers)
    };
}

void TransferManager::RecordAcquireBarriers(
    VkCommandBuffer graphicsCmd,
    std::span<const VkBuffer> buffers
) const noexcept {
    if (m_sharedGraphicsQueue || buffers.empty() || graphicsCmd == VK_NULL_HANDLE) {
        return;
    }

    constexpr size_t k_StackBarrierCap = 8;
    std::array<VkBufferMemoryBarrier2, k_StackBarrierCap> stackBarriers{};
    std::vector<VkBufferMemoryBarrier2> heapBarriers;
    VkBufferMemoryBarrier2* dstBarriers = stackBarriers.data();
    if (buffers.size() > k_StackBarrierCap) {
        heapBarriers.resize(buffers.size());
        dstBarriers = heapBarriers.data();
    }

    // Barrier: Uploaded device-local buffers, QFOT acquire (transfer -> graphics family),
    // making released DMA writes visible to task/mesh/compute shader storage (and AS build) reads.
    VkPipelineStageFlags2 dstStage =
        VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
        VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    if (m_context && m_context->GetGpuInfo().rayTracing.rayQuerySupported) {
        dstStage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        dstAccess |= VK_ACCESS_2_SHADER_READ_BIT;
    }

    uint32_t barrierCount = 0;
    for (VkBuffer buf : buffers) {
        if (buf == VK_NULL_HANDLE) {
            continue;
        }
        dstBarriers[barrierCount++] = VkBufferMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
            .srcAccessMask = VK_ACCESS_2_NONE,
            .dstStageMask = dstStage,
            .dstAccessMask = dstAccess,
            .srcQueueFamilyIndex = m_transferFamily,
            .dstQueueFamilyIndex = m_graphicsFamily,
            .buffer = buf,
            .offset = 0,
            .size = VK_WHOLE_SIZE
        };
    }

    if (barrierCount == 0) {
        return;
    }

    VkDependencyInfo depInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = barrierCount,
        .pBufferMemoryBarriers = dstBarriers
    };
    vkCmdPipelineBarrier2(graphicsCmd, &depInfo);
}

} // namespace vpx::rhi
