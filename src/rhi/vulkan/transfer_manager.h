#pragma once

#include "core/memory/ring_allocator.h"
#include "rhi/resources/buffer.h"
#include "rhi/vulkan/context.h"

#include <volk.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace vpx::rhi {

enum class TransferError : uint8_t {
    InvalidContext,
    StagingAllocationFailed,
    CommandPoolCreationFailed,
    CommandBufferAllocationFailed,
    TimelineSemaphoreCreationFailed,
    SubmitFailed,
    WaitFailed
};

[[nodiscard]] std::string_view TransferErrorToString(TransferError error) noexcept;

struct TransferManagerCreateInfo {
    const Context* context = nullptr;
    size_t stagingRingBytes = 64u * 1024u * 1024u; // 64 MiB persistent ring staging buffer
};

struct BufferUploadDesc {
    VkBuffer dstBuffer = VK_NULL_HANDLE;
    const void* srcData = nullptr;
    size_t size = 0;
    size_t dstOffset = 0;
};

struct TransferReceipt {
    uint64_t timelineValue = 0;
    std::vector<VkBuffer> buffersNeedingAcquire; // Empty when transferFamily == graphicsFamily
};

class TransferManager final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit TransferManager(PrivateToken) noexcept;
    ~TransferManager() { Destroy(); }

    TransferManager(const TransferManager&) = delete;
    TransferManager& operator=(const TransferManager&) = delete;
    TransferManager(TransferManager&& other) noexcept;
    TransferManager& operator=(TransferManager&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<TransferManager>, TransferError>
    Create(const TransferManagerCreateInfo& info) noexcept;

    void Destroy() noexcept;

    // Sole-owner submission API (call from Pinned I/O Thread or single-threaded startup).
    // Automatically chunks uploads larger than stagingRingBytes / 2 (32 MiB) into sequential DMA submits.
    [[nodiscard]] std::expected<TransferReceipt, TransferError>
    UploadBuffers(std::span<const BufferUploadDesc> uploads) noexcept;

    // Main-thread non-blocking completion poll (vkGetSemaphoreCounterValue >= timelineValue).
    [[nodiscard]] bool IsComplete(uint64_t timelineValue) const noexcept;

    // Blocking timeline wait (for synchronous startup or teardown).
    void WaitUntilComplete(uint64_t timelineValue) const noexcept;

    // Records one-time QFOT Acquire barriers on the Graphics Queue command buffer.
    // No-op if transferFamily == graphicsFamily or buffers is empty.
    void RecordAcquireBarriers(VkCommandBuffer graphicsCmd, std::span<const VkBuffer> buffers) const noexcept;

    [[nodiscard]] bool RequiresQueueOwnershipTransfer() const noexcept { return !m_sharedGraphicsQueue; }

private:
    static constexpr uint32_t k_MaxInFlightBatches = 4;

    struct CommandBatch {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t timelineValue = 0;
    };

    [[nodiscard]] std::expected<void, TransferError> InitInternal(const TransferManagerCreateInfo& info) noexcept;
    [[nodiscard]] std::expected<CommandBatch*, TransferError> BeginBatch() noexcept;
    [[nodiscard]] std::expected<uint64_t, TransferError> SubmitBatch(
        CommandBatch& batch,
        std::span<const VkBuffer> releaseBuffers
    ) noexcept;
    [[nodiscard]] uint64_t QueryCompletedTimeline() const noexcept;

    const Context* m_context = nullptr;
    VkQueue m_transferQueue = VK_NULL_HANDLE;
    uint32_t m_transferFamily = 0;
    uint32_t m_graphicsFamily = 0;
    bool m_sharedGraphicsQueue = false;

    std::unique_ptr<Buffer> m_stagingBuffer;
    core::RingAllocator m_ring{ 0 };

    VkSemaphore m_transferTimeline = VK_NULL_HANDLE;
    uint64_t m_timelineCounter = 0;

    std::array<CommandBatch, k_MaxInFlightBatches> m_batches{};
    uint32_t m_nextBatchIndex = 0;
};

} // namespace vpx::rhi
