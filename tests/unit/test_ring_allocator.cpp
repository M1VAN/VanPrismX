#include "core/memory/ring_allocator.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#ifdef VPX_ASAN_ACTIVE
#include <sanitizer/asan_interface.h>
#endif

namespace {

TEST(RingAllocatorTest, RejectsInvalidAndOversizedAllocations) {
    vpx::core::RingAllocator ring(256);

    const auto zeroRes = ring.Allocate(0);
    ASSERT_FALSE(zeroRes.has_value());
    EXPECT_EQ(zeroRes.error(), vpx::core::RingAllocatorError::InvalidSize);

    const auto overRes = ring.Allocate(257);
    ASSERT_FALSE(overRes.has_value());
    EXPECT_EQ(overRes.error(), vpx::core::RingAllocatorError::ExceedsCapacity);

    // Explicitly exercise pre-addition size > m_capacity guard against size_t wrap-around under ASan
    const auto maxRes = ring.Allocate(std::numeric_limits<size_t>::max());
    ASSERT_FALSE(maxRes.has_value());
    EXPECT_EQ(maxRes.error(), vpx::core::RingAllocatorError::ExceedsCapacity);
}

TEST(RingAllocatorTest, RespectsAlignmentAndFifoReclaim) {
    std::vector<uint8_t> backing(1024, 0u);
    vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/true);

    const auto a = ring.Allocate(100, /*alignment=*/64);
    ASSERT_TRUE(a.has_value());
    EXPECT_EQ(a->offset % 64u, 0u);
    EXPECT_EQ(a->size, 100u);
    std::memset(backing.data() + a->offset, 0xAA, a->size);
#ifdef VPX_ASAN_ACTIVE
    const size_t redzoneOffset = a->offset + ((a->size + 7u) & ~size_t{7u});
    EXPECT_EQ(__asan_address_is_poisoned(backing.data() + a->offset), 0);
    EXPECT_NE(__asan_address_is_poisoned(backing.data() + redzoneOffset), 0);
#endif
    ring.Retire(1);

    const auto b = ring.Allocate(120, /*alignment=*/256);
    ASSERT_TRUE(b.has_value());
    EXPECT_EQ(b->offset % 256u, 0u);
    EXPECT_EQ(b->size, 120u);
    std::memset(backing.data() + b->offset, 0xBB, b->size);
    ring.Retire(2);

    // Reclaiming timeline 1 must NOT reclaim timeline 2
    ring.Reclaim(1);
    EXPECT_GT(ring.GetUsedBytes(), 0u);
    EXPECT_EQ(ring.GetOldestPendingTimelineValue(), 2u);

    // Reclaiming timeline 2 resets ring cleanly to offset 0
    ring.Reclaim(2);
    EXPECT_EQ(ring.GetUsedBytes(), 0u);
    EXPECT_EQ(ring.GetOldestPendingTimelineValue(), 0u);

    const auto c = ring.Allocate(64, /*alignment=*/256);
    ASSERT_TRUE(c.has_value());
    EXPECT_EQ(c->offset, 0u);
    std::memset(backing.data() + c->offset, 0xCC, c->size);

    ring.UnpoisonAll();
}

TEST(RingAllocatorTest, WrapAroundTailWasteAndRingFull) {
    std::vector<uint8_t> backing(512, 0u);
    vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/true);

    const auto fullA = ring.Allocate(300, 16);
    ASSERT_TRUE(fullA.has_value());
    ring.Retire(1);

    const auto fullB = ring.Allocate(300, 16);
    ASSERT_FALSE(fullB.has_value());
    EXPECT_EQ(fullB.error(), vpx::core::RingAllocatorError::RingFull);

    ring.Reclaim(1);
    EXPECT_EQ(ring.GetUsedBytes(), 0u);

    // Force wrap-around with a live tail batch separating m_head and m_tail
    const auto a = ring.Allocate(200, 16);
    ASSERT_TRUE(a.has_value());
    EXPECT_EQ(a->offset, 0u);
    ring.Retire(2);

    const auto b = ring.Allocate(200, 16);
    ASSERT_TRUE(b.has_value());
    ring.Retire(3);

    ring.Reclaim(2);
    const auto c = ring.Allocate(150, 16);
    ASSERT_TRUE(c.has_value());
    EXPECT_EQ(c->offset, 0u);
    std::memset(backing.data() + c->offset, 0x33, c->size);
    ring.Retire(4);

    // m_head < m_tail: contiguous free gap is smaller than 100 bytes
    const auto d = ring.Allocate(100, 16);
    ASSERT_FALSE(d.has_value());
    EXPECT_EQ(d.error(), vpx::core::RingAllocatorError::RingFull);

    ring.Reclaim(4);
    EXPECT_EQ(ring.GetUsedBytes(), 0u);
    ring.UnpoisonAll();
}

TEST(RingAllocatorTest, DeferredPoisonOnReclaimForCpuDrivers) {
    std::vector<uint8_t> backing(512, 0u);
    vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/false);

    const auto alloc = ring.Allocate(64, 16);
    ASSERT_TRUE(alloc.has_value());
    std::memset(backing.data() + alloc->offset, 0x5A, alloc->size);
    ring.Retire(1);

    // Simulates Mesa Lavapipe reading the retired staging slice via CPU memcpy before Reclaim()
#ifdef VPX_ASAN_ACTIVE
    EXPECT_EQ(__asan_address_is_poisoned(backing.data() + alloc->offset), 0);
#endif
    for (size_t i = 0; i < alloc->size; ++i) {
        EXPECT_EQ(backing[alloc->offset + i], 0x5Au);
    }

    ring.Reclaim(1);
#ifdef VPX_ASAN_ACTIVE
    EXPECT_NE(__asan_address_is_poisoned(backing.data() + alloc->offset), 0);
#endif
    ring.UnpoisonAll();
}

TEST(RingAllocatorTest, RetireWithZeroPendingIsNoOpAndMovePreservesPoisoning) {
    std::vector<uint8_t> backing(512, 0u);
    std::vector<uint8_t> oldBacking(128, 0u);
    vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/true);

    // Early-return must not poison the entire ring when m_pendingBytes == 0
    ring.Retire(1);
    EXPECT_EQ(ring.GetOldestPendingTimelineValue(), 0u);

    vpx::core::RingAllocator ring2(std::move(ring));
    EXPECT_EQ(ring.GetCapacity(), 0u);

    vpx::core::RingAllocator ring3(oldBacking.size(), oldBacking.data(), /*poisonOnRetire=*/true);
    ring3 = std::move(ring2);
    EXPECT_EQ(ring2.GetCapacity(), 0u);
#ifdef VPX_ASAN_ACTIVE
    // Move-assignment must unpoison previously owned backing memory before overwriting pointer
    EXPECT_EQ(__asan_address_is_poisoned(oldBacking.data()), 0);
#endif

    EXPECT_EQ(ring3.GetCapacity(), backing.size());
    const auto alloc = ring3.Allocate(64, 16);
    ASSERT_TRUE(alloc.has_value());
    std::memset(backing.data() + alloc->offset, 0x7E, alloc->size);

    ring3.Retire(2);
#ifdef VPX_ASAN_ACTIVE
    EXPECT_NE(__asan_address_is_poisoned(backing.data() + alloc->offset), 0);
#endif
    ring3.Reclaim(2);
    ring3.UnpoisonAll();
}

TEST(RingAllocatorTest, SplitRangeRetirePoisonsBothHalves) {
    std::vector<uint8_t> backing(512, 0u);
    vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/true);

    // Reserve and retire a front slice, then reclaim it so offset 0 is free for wrap-around
    const auto front = ring.Allocate(200, 16);
    ASSERT_TRUE(front.has_value());
    EXPECT_EQ(front->offset, 0u);
    ring.Retire(1);

    const auto mid = ring.Allocate(128, 16);
    ASSERT_TRUE(mid.has_value());
    ring.Retire(2);
    ring.Reclaim(1);

    // Single unretired batch spanning [tail.offset, capacity) and wrapping to [0, wrapped end)
    const auto tail = ring.Allocate(128, 16);
    ASSERT_TRUE(tail.has_value());
    EXPECT_GT(tail->offset, 0u);
    std::memset(backing.data() + tail->offset, 0x11, tail->size);

    const auto wrapped = ring.Allocate(128, 16);
    ASSERT_TRUE(wrapped.has_value());
    EXPECT_EQ(wrapped->offset, 0u);
    std::memset(backing.data() + wrapped->offset, 0x22, wrapped->size);

#ifdef VPX_ASAN_ACTIVE
    EXPECT_EQ(__asan_address_is_poisoned(backing.data() + tail->offset), 0);
    EXPECT_EQ(__asan_address_is_poisoned(backing.data() + wrapped->offset), 0);
#endif

    // Single Retire() hits PoisonRange's split-range else branch (endOffset <= startOffset)
    ring.Retire(3);
#ifdef VPX_ASAN_ACTIVE
    EXPECT_NE(__asan_address_is_poisoned(backing.data() + tail->offset), 0);
    EXPECT_NE(__asan_address_is_poisoned(backing.data() + wrapped->offset), 0);
#endif

    ring.Reclaim(3);
    EXPECT_EQ(ring.GetUsedBytes(), 0u);
    ring.UnpoisonAll();
}

TEST(RingAllocatorTest, ExactFitHeadWrapsToZero) {
    constexpr size_t k_Capacity = 256u;
    std::vector<uint8_t> backing(k_Capacity, 0u);
    vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/true);

    const auto first = ring.Allocate(128, 16);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->offset, 0u);
    ring.Retire(1);

    // Fill remaining space with 8-byte alignment (no alignment gap after 8B ASan redzone)
    // so m_head hits m_capacity exactly and wraps to 0.
    const size_t remaining = k_Capacity - ring.GetUsedBytes();
#ifdef VPX_ASAN_ACTIVE
    const size_t exactSize = remaining - 8u;
#else
    const size_t exactSize = remaining;
#endif
    const auto exact = ring.Allocate(exactSize, 8);
    ASSERT_TRUE(exact.has_value());
    EXPECT_EQ(exact->offset + remaining, k_Capacity);
    std::memset(backing.data() + exact->offset, 0x44, exact->size);

    // Exercises PoisonRange with startOffset > 0 and endOffset == 0
    ring.Retire(2);
#ifdef VPX_ASAN_ACTIVE
    EXPECT_NE(__asan_address_is_poisoned(backing.data() + exact->offset), 0);
#endif

    ring.Reclaim(1);
    const auto next = ring.Allocate(64, 16);
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(next->offset, 0u);

    ring.Retire(3);
    ring.Reclaim(3);
    EXPECT_EQ(ring.GetUsedBytes(), 0u);
    ring.UnpoisonAll();
}

TEST(RingAllocatorTest, GetMaxChunkSizeAccountsForAsanRedzone) {
    vpx::core::RingAllocator ring(1024);
#ifdef VPX_ASAN_ACTIVE
    EXPECT_EQ(ring.GetMaxChunkSize(), 512u - 16u);
#else
    EXPECT_EQ(ring.GetMaxChunkSize(), 512u);
#endif
}

TEST(RingAllocatorTest, DestructorUnpoisonsBackingMemoryWithActiveAllocations) {
    constexpr size_t k_Capacity = 256;
    std::vector<uint8_t> backing(k_Capacity, 0x11u);
    {
        vpx::core::RingAllocator ring(backing.size(), backing.data(), /*poisonOnRetire=*/true);
        const auto a = ring.Allocate(64, 16);
        ASSERT_TRUE(a.has_value());
        ring.Retire(1);
        const auto b = ring.Allocate(48, 16);
        ASSERT_TRUE(b.has_value());
        // Intentionally drop ring while 'a' is poisoned-retired, 'b' is live (with 8B redzone),
        // and tail bytes are poisoned-free. ~RingAllocator() must unpoison the entire buffer.
    }

#ifdef VPX_ASAN_ACTIVE
    for (size_t i = 0; i < k_Capacity; ++i) {
        ASSERT_EQ(__asan_address_is_poisoned(backing.data() + i), 0)
            << "Backing byte " << i << " remained ASan-poisoned after ~RingAllocator()";
    }
#endif
    std::memset(backing.data(), 0x22, backing.size());
    EXPECT_EQ(backing.back(), 0x22u);
}

} // namespace
