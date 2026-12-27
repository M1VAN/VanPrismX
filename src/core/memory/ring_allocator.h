#pragma once

#include "core/memory/sanitizer_annotations.h"

#include <algorithm>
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
    // poisonOnRetire=true poisons slices immediately upon GPU submit (hardware DMA).
    // Pass false for CPU software Vulkan drivers (e.g. Lavapipe) whose worker threads
    // execute vkCmdCopy* via CPU memcpy, deferring poisoning until Reclaim().
    explicit RingAllocator(size_t capacity, void* backingMemory = nullptr, bool poisonOnRetire = true) noexcept
        : m_capacity(capacity)
        , m_backingPtr(static_cast<uint8_t*>(backingMemory))
        , m_poisonOnRetire(poisonOnRetire) {
        if (m_backingPtr != nullptr && m_capacity > 0) {
            VPX_ASAN_POISON(m_backingPtr, m_capacity);
        }
    }

    ~RingAllocator() noexcept { UnpoisonAll(); }

    RingAllocator(const RingAllocator&) = delete;
    RingAllocator& operator=(const RingAllocator&) = delete;

    RingAllocator(RingAllocator&& other) noexcept
        : m_capacity(other.m_capacity)
        , m_head(other.m_head)
        , m_tail(other.m_tail)
        , m_used(other.m_used)
        , m_pendingBytes(other.m_pendingBytes)
        , m_batchStartOffset(other.m_batchStartOffset)
        , m_backingPtr(other.m_backingPtr)
        , m_poisonOnRetire(other.m_poisonOnRetire)
        , m_retired(std::move(other.m_retired)) {
        other.m_capacity = 0;
        other.m_head = 0;
        other.m_tail = 0;
        other.m_used = 0;
        other.m_pendingBytes = 0;
        other.m_batchStartOffset = 0;
        other.m_backingPtr = nullptr;
    }

    RingAllocator& operator=(RingAllocator&& other) noexcept {
        if (this != &other) {
            UnpoisonAll();
            m_capacity = other.m_capacity;
            m_head = other.m_head;
            m_tail = other.m_tail;
            m_used = other.m_used;
            m_pendingBytes = other.m_pendingBytes;
            m_batchStartOffset = other.m_batchStartOffset;
            m_backingPtr = other.m_backingPtr;
            m_poisonOnRetire = other.m_poisonOnRetire;
            m_retired = std::move(other.m_retired);

            other.m_capacity = 0;
            other.m_head = 0;
            other.m_tail = 0;
            other.m_used = 0;
            other.m_pendingBytes = 0;
            other.m_batchStartOffset = 0;
            other.m_backingPtr = nullptr;
        }
        return *this;
    }

    void UnpoisonAll() noexcept {
        if (m_backingPtr != nullptr && m_capacity > 0) {
            VPX_ASAN_UNPOISON(m_backingPtr, m_capacity);
        }
    }

    [[nodiscard]] std::expected<RingAllocation, RingAllocatorError>
    Allocate(size_t size, size_t alignment = 16) noexcept {
        if (size == 0) {
            return std::unexpected(RingAllocatorError::InvalidSize);
        }
        if (size > m_capacity) {
            return std::unexpected(RingAllocatorError::ExceedsCapacity);
        }

#ifdef VPX_ASAN_ACTIVE
        // Align to 8-byte ASan shadow granule and append an 8-byte poisoned redzone
        const size_t align = std::max<size_t>(alignment, 8u);
        const size_t paddedSize = ((size + 7u) & ~size_t{7u}) + 8u;
#else
        const size_t align = (alignment == 0) ? 1u : alignment;
        const size_t paddedSize = size;
#endif

        if (paddedSize > m_capacity) {
            return std::unexpected(RingAllocatorError::ExceedsCapacity);
        }
        const size_t freeBytes = m_capacity - m_used;
        if (paddedSize > freeBytes) {
            return std::unexpected(RingAllocatorError::RingFull);
        }

        const auto alignUp = [align](size_t value) noexcept -> size_t {
            return ((value + align - 1u) / align) * align;
        };

        if (m_head >= m_tail) {
            const size_t alignedHead = alignUp(m_head);
            if (alignedHead + paddedSize <= m_capacity) {
                const size_t consumed = (alignedHead - m_head) + paddedSize;
                m_head = alignedHead + paddedSize;
                if (m_head == m_capacity) {
                    m_head = 0;
                }
                m_used += consumed;
                m_pendingBytes += consumed;
                if (m_backingPtr != nullptr) {
                    VPX_ASAN_UNPOISON(m_backingPtr + alignedHead, size);
                }
                return RingAllocation{ .offset = alignedHead, .size = size };
            }
            // Wrap around to offset 0; account for tail waste [m_head, m_capacity)
            const size_t wrapWaste = m_capacity - m_head;
            if (wrapWaste + paddedSize > freeBytes || paddedSize > m_tail) {
                return std::unexpected(RingAllocatorError::RingFull);
            }
            const size_t consumed = wrapWaste + paddedSize;
            m_head = paddedSize;
            m_used += consumed;
            m_pendingBytes += consumed;
            if (m_backingPtr != nullptr) {
                VPX_ASAN_UNPOISON(m_backingPtr, size);
            }
            return RingAllocation{ .offset = 0, .size = size };
        }

        // m_head < m_tail: contiguous free region is [m_head, m_tail)
        const size_t alignedHead = alignUp(m_head);
        if (alignedHead + paddedSize > m_tail) {
            return std::unexpected(RingAllocatorError::RingFull);
        }
        const size_t consumed = (alignedHead - m_head) + paddedSize;
        m_head = alignedHead + paddedSize;
        m_used += consumed;
        m_pendingBytes += consumed;
        if (m_backingPtr != nullptr) {
            VPX_ASAN_UNPOISON(m_backingPtr + alignedHead, size);
        }
        return RingAllocation{ .offset = alignedHead, .size = size };
    }

    // Associates all allocations since the previous Retire() with a GPU timeline value.
    void Retire(uint64_t timelineValue) noexcept {
        // Early-return before checking m_head > m_batchStartOffset to avoid false wrap-around poison
        if (m_pendingBytes == 0) {
            return;
        }
        const size_t batchStart = m_batchStartOffset;
        if (m_poisonOnRetire) {
            PoisonRange(batchStart, m_head);
        }
        m_batchStartOffset = m_head;
        m_retired.push_back(RetiredBatch{
            .startOffset = batchStart,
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
            if (!m_poisonOnRetire) {
                PoisonRange(batch.startOffset, batch.endOffset);
            }
            m_tail = batch.endOffset;
            m_used = (m_used >= batch.bytes) ? (m_used - batch.bytes) : 0;
        }
        if (m_used == 0) {
            m_head = 0;
            m_tail = 0;
            m_batchStartOffset = 0;
        }
    }

    [[nodiscard]] uint64_t GetOldestPendingTimelineValue() const noexcept {
        return m_retired.empty() ? 0u : m_retired.front().timelineValue;
    }

    [[nodiscard]] size_t GetCapacity() const noexcept { return m_capacity; }
    [[nodiscard]] size_t GetUsedBytes() const noexcept { return m_used; }
    [[nodiscard]] size_t GetMaxChunkSize() const noexcept {
#ifdef VPX_ASAN_ACTIVE
        return (m_capacity / 2u > 16u) ? ((m_capacity / 2u) - 16u) : 0u;
#else
        return m_capacity / 2u;
#endif
    }

private:
    void PoisonRange(size_t startOffset, size_t endOffset) noexcept {
        if (m_backingPtr == nullptr || m_capacity == 0) {
            return;
        }
        if (endOffset > startOffset) {
            VPX_ASAN_POISON(m_backingPtr + startOffset, endOffset - startOffset);
        } else {
            VPX_ASAN_POISON(m_backingPtr + startOffset, m_capacity - startOffset);
            if (endOffset > 0) {
                VPX_ASAN_POISON(m_backingPtr, endOffset);
            }
        }
    }

    struct RetiredBatch {
        size_t startOffset = 0;
        size_t endOffset = 0;
        size_t bytes = 0;
        uint64_t timelineValue = 0;
    };

    size_t m_capacity = 0;
    size_t m_head = 0;
    size_t m_tail = 0;
    size_t m_used = 0;
    size_t m_pendingBytes = 0;
    size_t m_batchStartOffset = 0;
    uint8_t* m_backingPtr = nullptr;
    bool m_poisonOnRetire = true;
    std::deque<RetiredBatch> m_retired;
};

} // namespace vpx::core
