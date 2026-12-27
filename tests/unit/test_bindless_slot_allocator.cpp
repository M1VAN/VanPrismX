#include "rhi/pipeline/bindless_slot_allocator.h"

#include "rhi/resources/image.h"

#include <gtest/gtest.h>

#include <cstdint>

namespace {

using vpx::rhi::BindlessSlotAllocator;
using vpx::rhi::SlotAllocatorError;
using vpx::rhi::TextureHandle;

TEST(BindlessSlotAllocatorTest, AllocatesPastReservedSlotsAndRespectsCapacity) {
    BindlessSlotAllocator alloc;
    alloc.Reset(/*maxTextures=*/6u, /*reservedTextureSlots=*/4u, /*maxCubemaps=*/2u);

    // 2D textures start at reservedTextureSlots (4) and cap at maxTextures (6)
    auto h0 = alloc.Allocate(false);
    auto h1 = alloc.Allocate(false);
    auto hOverflow = alloc.Allocate(false);

    ASSERT_TRUE(h0.has_value());
    ASSERT_TRUE(h1.has_value());
    EXPECT_EQ(h0->GetIndex(), 4u);
    EXPECT_EQ(h0->GetGeneration(), 1u);
    EXPECT_FALSE(h0->IsCubemap());
    EXPECT_EQ(h1->GetIndex(), 5u);
    EXPECT_EQ(h1->GetGeneration(), 1u);
    ASSERT_FALSE(hOverflow.has_value());
    EXPECT_EQ(hOverflow.error(), SlotAllocatorError::CapacityExceeded);

    // Reserved fallback slots [0, 4) must never be freed or invalidated
    for (uint32_t i = 0; i < 4u; ++i) {
        const TextureHandle reserved = TextureHandle::Pack(i, 1u, false);
        EXPECT_FALSE(alloc.UnregisterImmediate(reserved));
        EXPECT_FALSE(alloc.ScheduleDestroy(reserved, nullptr, 1u));
    }

    // Cubemaps start at 0 and cap at maxCubemaps (2)
    auto c0 = alloc.Allocate(true);
    auto c1 = alloc.Allocate(true);
    auto cOverflow = alloc.Allocate(true);

    ASSERT_TRUE(c0.has_value());
    ASSERT_TRUE(c1.has_value());
    EXPECT_EQ(c0->GetIndex(), 0u);
    EXPECT_TRUE(c0->IsCubemap());
    EXPECT_EQ(c1->GetIndex(), 1u);
    EXPECT_TRUE(c1->IsCubemap());
    ASSERT_FALSE(cOverflow.has_value());
    EXPECT_EQ(cOverflow.error(), SlotAllocatorError::CapacityExceeded);
}

TEST(BindlessSlotAllocatorTest, UnregisterImmediateReusesSlotAndIncrementsGeneration) {
    BindlessSlotAllocator alloc;
    alloc.Reset(/*maxTextures=*/5u, /*reservedTextureSlots=*/4u, /*maxCubemaps=*/1u);

    auto h1 = alloc.Allocate(false);
    ASSERT_TRUE(h1.has_value());
    EXPECT_EQ(h1->GetIndex(), 4u);
    EXPECT_EQ(h1->GetGeneration(), 1u);

    EXPECT_TRUE(alloc.UnregisterImmediate(*h1));
    // Stale handle / double-free must be rejected
    EXPECT_FALSE(alloc.UnregisterImmediate(*h1));
    EXPECT_FALSE(alloc.ScheduleDestroy(*h1, nullptr, 1u));

    auto h2 = alloc.Allocate(false);
    ASSERT_TRUE(h2.has_value());
    EXPECT_EQ(h2->GetIndex(), 4u);
    EXPECT_EQ(h2->GetGeneration(), 2u);
    EXPECT_NE(h2->value, h1->value);
}

TEST(BindlessSlotAllocatorTest, ScheduleDestroyDefersReuseUntilTimelineCompletes) {
    BindlessSlotAllocator alloc;
    alloc.Reset(/*maxTextures=*/5u, /*reservedTextureSlots=*/4u, /*maxCubemaps=*/1u);

    auto h1 = alloc.Allocate(false);
    ASSERT_TRUE(h1.has_value());

    EXPECT_TRUE(alloc.ScheduleDestroy(*h1, nullptr, /*retirementTimeline=*/10u));
    EXPECT_EQ(alloc.GetPendingDeleteCount(), 1u);

    // Handle is immediately invalidated even before GPU timeline completes
    EXPECT_FALSE(alloc.ScheduleDestroy(*h1, nullptr, 11u));
    EXPECT_FALSE(alloc.UnregisterImmediate(*h1));

    // Slot is still occupied until timeline reaches 10
    alloc.CollectGarbage(9u);
    EXPECT_EQ(alloc.GetPendingDeleteCount(), 1u);
    EXPECT_FALSE(alloc.Allocate(false).has_value());

    // Once timeline reaches 10, slot returns to free list with bumped generation
    alloc.CollectGarbage(10u);
    EXPECT_EQ(alloc.GetPendingDeleteCount(), 0u);

    auto h2 = alloc.Allocate(false);
    ASSERT_TRUE(h2.has_value());
    EXPECT_EQ(h2->GetIndex(), h1->GetIndex());
    EXPECT_EQ(h2->GetGeneration(), h1->GetGeneration() + 1u);
}

TEST(BindlessSlotAllocatorTest, CubemapAndTexturePoolsAreIndependent) {
    BindlessSlotAllocator alloc;
    alloc.Reset(/*maxTextures=*/6u, /*reservedTextureSlots=*/4u, /*maxCubemaps=*/2u);

    auto tex = alloc.Allocate(false);
    auto cube = alloc.Allocate(true);
    ASSERT_TRUE(tex.has_value());
    ASSERT_TRUE(cube.has_value());

    EXPECT_TRUE(alloc.ScheduleDestroy(*cube, nullptr, 5u));
    EXPECT_EQ(alloc.GetPendingDeleteCount(), 1u);
    alloc.CollectGarbage(5u);

    auto cube2 = alloc.Allocate(true);
    ASSERT_TRUE(cube2.has_value());
    EXPECT_EQ(cube2->GetIndex(), cube->GetIndex());
    EXPECT_EQ(cube2->GetGeneration(), cube->GetGeneration() + 1u);
    EXPECT_TRUE(cube2->IsCubemap());

    // Original 2D texture handle is still valid
    EXPECT_TRUE(alloc.UnregisterImmediate(*tex));
}

TEST(BindlessSlotAllocatorTest, InvalidAndOutOfBoundsHandlesAreRejected) {
    BindlessSlotAllocator alloc;
    alloc.Reset(/*maxTextures=*/6u, /*reservedTextureSlots=*/4u, /*maxCubemaps=*/2u);

    EXPECT_FALSE(alloc.UnregisterImmediate(TextureHandle{}));
    EXPECT_FALSE(alloc.ScheduleDestroy(TextureHandle{}, nullptr, 1u));
    EXPECT_FALSE(alloc.UnregisterImmediate(TextureHandle::Pack(99u, 1u, false)));
    EXPECT_FALSE(alloc.ScheduleDestroy(TextureHandle::Pack(99u, 1u, true), nullptr, 1u));
}

} // namespace
