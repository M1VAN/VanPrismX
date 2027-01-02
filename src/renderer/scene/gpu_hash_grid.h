#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vpx::renderer {

inline constexpr uint32_t k_HashGridCapacityLog2 = 20u;
inline constexpr uint32_t k_HashGridCapacity     = 1u << k_HashGridCapacityLog2; // 1,048,576 cells = 32 MiB
inline constexpr uint32_t k_HashGridProbeCount   = 8u;
inline constexpr float    k_HashGridFixedScale   = 256.0f;

// 32-byte world-space Spatial Hash Grid cell (matches src/shaders/common/gpu_types.slang).
// Used for both lock-free atomic accumulation (accumRGB in fixed-point * 1024) and resolved EMA radiance (fp32 RGB).
// Ref: NVIDIA RTXGI / SHaRC (Spatial Hash Radiance Cache, 2023-2026).
struct alignas(16) GpuHashGridAccumCell {
    uint32_t keyLo = 0;         // Offset 0  (low 32 bits of 64-bit verification key, bit 0 forced to 1 when occupied)
    uint32_t keyHi = 0;         // Offset 4  (high 32 bits of 64-bit verification key)
    uint32_t accumR = 0;        // Offset 8  (fixed-point radiance R * 1024)
    uint32_t accumG = 0;        // Offset 12 (fixed-point radiance G * 1024)
    uint32_t accumB = 0;        // Offset 16 (fixed-point radiance B * 1024)
    uint32_t sampleCount = 0;   // Offset 20
    uint32_t lastUsedFrame = 0; // Offset 24
    uint32_t _pad = 0;          // Offset 28 -> 32 bytes
};
static_assert(sizeof(GpuHashGridAccumCell) == 32u, "GpuHashGridAccumCell must be 32 bytes");
static_assert(offsetof(GpuHashGridAccumCell, keyHi) == 4u);
static_assert(offsetof(GpuHashGridAccumCell, accumR) == 8u);
static_assert(offsetof(GpuHashGridAccumCell, sampleCount) == 20u);
static_assert(offsetof(GpuHashGridAccumCell, lastUsedFrame) == 24u);

struct alignas(16) GpuHashGridResolvedCell {
    uint32_t keyLo = 0;         // Offset 0
    uint32_t keyHi = 0;         // Offset 4
    glm::vec3 radiance{ 0.0f }; // Offset 8 (EMA-smoothed outgoing radiance L_o)
    uint32_t sampleCount = 0;   // Offset 20 (accumulated temporal sample count)
    uint32_t lastUsedFrame = 0; // Offset 24
    uint32_t _pad = 0;          // Offset 28 -> 32 bytes
};
static_assert(sizeof(GpuHashGridResolvedCell) == 32u, "GpuHashGridResolvedCell must be 32 bytes");
static_assert(offsetof(GpuHashGridResolvedCell, keyHi) == 4u);
static_assert(offsetof(GpuHashGridResolvedCell, radiance) == 8u);
static_assert(offsetof(GpuHashGridResolvedCell, sampleCount) == 20u);
static_assert(offsetof(GpuHashGridResolvedCell, lastUsedFrame) == 24u);

// Pure CPU mirror of ComputeHashGridLevel / ComputeHashGridKey in src/shaders/common/spatial_hash_grid.slang.
[[nodiscard]] inline uint32_t ComputeHashGridLevel(float camDist, float minCellSize) noexcept {
    const float safeMin = std::max(minCellSize, 1e-4f);
    // Distance-adaptive cascade: cell size grows proportionally to ~3% of camera distance.
    const float targetSize = std::max(camDist * 0.03f, safeMin);
    const float levelF = std::floor(std::log2(targetSize / safeMin));
    return static_cast<uint32_t>(std::clamp(levelF, 0.0f, 15.0f));
}

[[nodiscard]] inline float ComputeHashGridCellSize(uint32_t level, float minCellSize) noexcept {
    return std::max(minCellSize, 1e-4f) * static_cast<float>(1u << std::min(level, 15u));
}

[[nodiscard]] inline uint32_t EncodeOctNormalBin4x4(const glm::vec3& n) noexcept {
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    glm::vec2 p(n.x / std::max(l1, 1e-7f), n.y / std::max(l1, 1e-7f));
    if (n.z < 0.0f) {
        const glm::vec2 s(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = glm::vec2((1.0f - std::abs(p.y)) * s.x, (1.0f - std::abs(p.x)) * s.y);
    }
    const glm::vec2 uv = glm::clamp(p * 0.5f + 0.5f, glm::vec2(0.0f), glm::vec2(0.9999f));
    const uint32_t bx = static_cast<uint32_t>(uv.x * 4.0f) & 3u;
    const uint32_t by = static_cast<uint32_t>(uv.y * 4.0f) & 3u;
    return bx | (by << 2u);
}

[[nodiscard]] inline uint64_t MixHash64(uint64_t x) noexcept {
    x ^= x >> 30u;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27u;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31u;
    return x;
}

[[nodiscard]] inline uint64_t ComputeHashGridKey(
    const glm::vec3& worldPos,
    const glm::vec3& normal,
    uint32_t level,
    float minCellSize
) noexcept {
    const float cellSize = ComputeHashGridCellSize(level, minCellSize);
    const int32_t gx = static_cast<int32_t>(std::floor(worldPos.x / cellSize));
    const int32_t gy = static_cast<int32_t>(std::floor(worldPos.y / cellSize));
    const int32_t gz = static_cast<int32_t>(std::floor(worldPos.z / cellSize));
    const uint32_t normalBin = EncodeOctNormalBin4x4(normal);

    uint64_t h = MixHash64(static_cast<uint64_t>(static_cast<uint32_t>(gx)));
    h = MixHash64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(gy)) * 0x9e3779b97f4a7c15ULL));
    h = MixHash64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(gz)) * 0x517cc1b727220a95ULL));
    h = MixHash64(h ^ ((static_cast<uint64_t>(level) << 4u) | static_cast<uint64_t>(normalBin)));
    return h | 1ULL; // Bit 0 forced to 1 so key 0 unambiguously denotes an empty slot
}

} // namespace vpx::renderer
