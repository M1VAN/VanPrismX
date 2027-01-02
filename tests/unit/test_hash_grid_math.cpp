#include "renderer/scene/gpu_hash_grid.h"

#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <cstdint>
#include <unordered_set>

namespace {

TEST(HashGridMathTest, DistanceAdaptiveCascadeIsMonotonic) {
    constexpr float k_MinCell = 0.05f;
    uint32_t prevLevel = 0u;
    float prevSize = 0.0f;
    for (float dist : { 0.0f, 0.5f, 2.0f, 5.0f, 15.0f, 50.0f, 200.0f, 1000.0f }) {
        const uint32_t level = vpx::renderer::ComputeHashGridLevel(dist, k_MinCell);
        const float cellSize = vpx::renderer::ComputeHashGridCellSize(level, k_MinCell);
        EXPECT_GE(level, prevLevel);
        EXPECT_LE(level, 15u);
        EXPECT_GE(cellSize, prevSize);
        prevLevel = level;
        prevSize = cellSize;
    }
    EXPECT_GT(prevLevel, 0u);
}

TEST(HashGridMathTest, AdjacentCellsAndOppositeNormalsHaveDistinctNonZeroKeys) {
    constexpr float k_MinCell = 0.05f;
    constexpr uint32_t k_Level = 1u;
    const float cellSize = vpx::renderer::ComputeHashGridCellSize(k_Level, k_MinCell);

    const glm::vec3 nUp(0.0f, 1.0f, 0.0f);
    const glm::vec3 nDown(0.0f, -1.0f, 0.0f);
    const glm::vec3 pBase(1.02f, 2.02f, -3.02f);

    // Opposite normals at the exact same world position must never collide (prevents thin-wall light leaking).
    const uint64_t keyUp = vpx::renderer::ComputeHashGridKey(pBase, nUp, k_Level, k_MinCell);
    const uint64_t keyDown = vpx::renderer::ComputeHashGridKey(pBase, nDown, k_Level, k_MinCell);
    EXPECT_NE(keyUp, 0ULL);
    EXPECT_NE(keyDown, 0ULL);
    EXPECT_EQ(keyUp & 1ULL, 1ULL);
    EXPECT_EQ(keyDown & 1ULL, 1ULL);
    EXPECT_NE(keyUp, keyDown);

    // All 27 cells in a 3x3x3 neighborhood must produce 27 distinct 64-bit verification keys.
    std::unordered_set<uint64_t> keys;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const glm::vec3 p = pBase + glm::vec3(dx, dy, dz) * cellSize;
                const uint64_t k = vpx::renderer::ComputeHashGridKey(p, nUp, k_Level, k_MinCell);
                EXPECT_EQ(k & 1ULL, 1ULL);
                keys.insert(k);
            }
        }
    }
    EXPECT_EQ(keys.size(), 27u);
}

TEST(HashGridMathTest, OctNormalBin4x4CoversSixCardinalDirectionsDistinctly) {
    const glm::vec3 dirs[6] = {
        {  1.0f,  0.0f,  0.0f },
        { -1.0f,  0.0f,  0.0f },
        {  0.0f,  1.0f,  0.0f },
        {  0.0f, -1.0f,  0.0f },
        {  0.0f,  0.0f,  1.0f },
        {  0.0f,  0.0f, -1.0f }
    };
    std::unordered_set<uint32_t> bins;
    for (const glm::vec3& d : dirs) {
        const uint32_t bin = vpx::renderer::EncodeOctNormalBin4x4(d);
        EXPECT_LT(bin, 16u);
        bins.insert(bin);
    }
    EXPECT_EQ(bins.size(), 6u);
}

} // namespace
