#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>

namespace vpx::core {

enum class RingAllocatorError : uint8_t {
    InvalidSize,
    ExceedsCapacity,
    RingFull
};

struct RingAllocation {
    size_t offset = 0;
    size_t size = 0;
};

class RingAllocator final {
public:
    explicit RingAllocator(size_t capacity) noexcept
        : m_capacity(capacity) {}

    [[nodiscard]] std::expected<RingAllocation, RingAllocatorError>
    Allocate(size_t size, size_t alignment = 16) noexcept {
        if (size == 0) {
            return std::unexpected(RingAllocatorError::InvalidSize);
        }
        if (size > m_capacity) {
            return std::unexpected(RingAllocatorError::ExceedsCapacity);
        }
        const size_t align = (alignment == 0) ? 1u : alignment;
        const size_t freeBytes = m_capacity - m_used;
        if (size > freeBytes) {
            return std::unexpected(RingAllocatorError::RingFull);
        }

        const auto alignUp = [align](size_t value) noexcept -> size_t {
            return ((value + align - 1u) / align) * align;
        };

        if (m_head >= m_tail) {
            const size_t alignedHead = alignUp(m_head);
            if (alignedHead + size <= m_capacity) {
                const size_t consumed = (alignedHead - m_head) + size;
                m_head = alignedHead + size;
                if (m_head == m_capacity) {
                    m_head = 0;
                }
                m_used += consumed;
                m_pendingBytes += consumed;
                return RingAllocation{ .offset = alignedHead, .size = size };
            }
            // Wrap around to offset 0; account for tail waste [m_head, m_capacity)
            const size_t wrapWaste = m_capacity - m_head;
            if (wrapWaste + size > freeBytes || size > m_tail) {
                return std::unexpected(RingAllocatorError::RingFull);
            }
            const size_t consumed = wrapWaste + size;
            m_head = size;
            m_used += consumed;
            m_pendingBytes += consumed;
            return RingAllocation{ .offset = 0, .size = size };
        }

        // m_head < m_tail: contiguous free region is [m_head, m_tail)
        const size_t alignedHead = alignUp(m_head);
        if (alignedHead + size > m_tail) {
            return std::unexpected(RingAllocatorError::RingFull);
        }
        const size_t consumed = (alignedHead - m_head) + size;
        m_head = alignedHead + size;
        m_used += consumed;
        m_pendingBytes += consumed;
        return RingAllocation{ .offset = alignedHead, .size = size };
    }

    // Associates all allocations since the previous Retire() with a GPU timeline value.
    void Retire(uint64_t timelineValue) noexcept {
        if (m_pendingBytes == 0) {
            return;
        }
        m_retired.push_back(RetiredBatch{
            .endOffset = m_head,
            .bytes = m_pendingBytes,
            .timelineValue = timelineValue
        });
        m_pendingBytes = 0;
    }

    // Reclaims all retired batches with timelineValue <= completedTimelineValue.
    void Reclaim(uint64_t completedTimelineValue) noexcept {
        while (!m_retired.empty() && m_retired.front().timelineValue <= completedTimelineValue) {
            const RetiredBatch batch = m_retired.front();
            m_retired.pop_front();
            m_tail = batch.endOffset;
            m_used = (m_used >= batch.bytes) ? (m_used - batch.bytes) : 0;
        }
        if (m_used == 0) {
            m_head = 0;
            m_tail = 0;
        }
    }

    [[nodiscard]] uint64_t GetOldestPendingTimelineValue() const noexcept {
        return m_retired.empty() ? 0u : m_retired.front().timelineValue;
    }

    [[nodiscard]] size_t GetCapacity() const noexcept { return m_capacity; }
    [[nodiscard]] size_t GetUsedBytes() const noexcept { return m_used; }
    [[nodiscard]] size_t GetMaxChunkSize() const noexcept { return m_capacity / 2; }

private:
    struct RetiredBatch {
        size_t endOffset = 0;
        size_t bytes = 0;
        uint64_t timelineValue = 0;
    };

    size_t m_capacity = 0;
    size_t m_head = 0;
    size_t m_tail = 0;
    size_t m_used = 0;
    size_t m_pendingBytes = 0;
    std::deque<RetiredBatch> m_retired;
};

} // namespace vpx::core
