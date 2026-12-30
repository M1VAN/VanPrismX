#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>

namespace vpx::renderer {

inline constexpr uint32_t k_RestirLightNone = 0xFFFFFFFEu;
inline constexpr uint32_t k_RestirLightHdri = 0xFFFFFFFFu;

inline constexpr uint32_t k_RestirTileCount        = 128u;
inline constexpr uint32_t k_RestirTileSize         = 1024u;
inline constexpr uint32_t k_RestirPresampledCount  = k_RestirTileCount * k_RestirTileSize; // 131,072 candidates

// 64-byte emissive triangle descriptor for flux-weighted light presampling (matches common/gpu_types.slang).
struct alignas(16) GpuEmissiveTriangle {
    glm::vec3 p0{ 0.0f };        // Offset 0
    float area = 0.0f;           // Offset 12
    glm::vec3 p1{ 0.0f };        // Offset 16
    uint32_t materialIdx = 0u;   // Offset 28
    glm::vec3 p2{ 0.0f };        // Offset 32
    float flux = 0.0f;           // Offset 44 (area * pi * Rec.709 luminance)
    glm::vec3 radiance{ 0.0f };  // Offset 48 (linear RGB emissive radiance)
    uint32_t _pad = 0u;          // Offset 60 -> 64 bytes
};
static_assert(sizeof(GpuEmissiveTriangle) == 64u, "GpuEmissiveTriangle must be 64 bytes");
static_assert(offsetof(GpuEmissiveTriangle, area) == 12u);
static_assert(offsetof(GpuEmissiveTriangle, materialIdx) == 28u);
static_assert(offsetof(GpuEmissiveTriangle, flux) == 44u);
static_assert(offsetof(GpuEmissiveTriangle, radiance) == 48u);

// 32-byte presampled light tile entry (matches common/gpu_types.slang).
struct alignas(16) GpuPresampledLight {
    glm::vec3 positionOrDir{ 0.0f }; // Offset 0  (world pos for emissive tri, unit world dir for HDRI)
    float invPdf = 0.0f;             // Offset 12 (1 / p_src: area/p_tri for emissive, 1/pdfOmega for HDRI)
    glm::vec3 radiance{ 0.0f };      // Offset 16 (linear RGB radiance)
    uint32_t lightIndex = k_RestirLightNone; // Offset 28 (triIdx, k_RestirLightHdri, or k_RestirLightNone)
};
static_assert(sizeof(GpuPresampledLight) == 32u, "GpuPresampledLight must be 32 bytes");
static_assert(offsetof(GpuPresampledLight, invPdf) == 12u);
static_assert(offsetof(GpuPresampledLight, radiance) == 16u);
static_assert(offsetof(GpuPresampledLight, lightIndex) == 28u);

// 64-byte cache-line-aligned ReSTIR DI reservoir (matches common/gpu_types.slang).
// Stores light geometry/radiance inline so spatial reuse requires zero extra BDA/cubemap lookups.
struct alignas(16) GpuDiReservoir {
    glm::vec3 targetPosOrDir{ 0.0f };  // Offset 0  (world pos for emissive tri, unit dir for HDRI)
    uint32_t lightIndex = k_RestirLightNone; // Offset 12
    glm::vec3 radiance{ 0.0f };        // Offset 16 (cached linear RGB radiance)
    float weightSum = 0.0f;            // Offset 28 (scalar WRS weight sum)
    glm::vec3 rgbVectorWeight{ 0.0f }; // Offset 32 (Zero-Cost Vector Color Weight, Kettunen et al. 2026)
    float W = 0.0f;                    // Offset 44 (GRIS unbiased contribution weight)
    uint32_t M = 0u;                   // Offset 48 (confidence weight)
    uint32_t randomSeed = 0u;          // Offset 52 (canonical seed for 17x17 duplication density)
    uint32_t octLightNormal = 0u;      // Offset 56 (octahedral light normal for emissive tris; 0 for HDRI)
    float targetPdf = 0.0f;            // Offset 60 (cached target pHat at this pixel) -> 64 bytes
};
static_assert(sizeof(GpuDiReservoir) == 64u, "GpuDiReservoir must be 64 bytes");
static_assert(offsetof(GpuDiReservoir, lightIndex) == 12u);
static_assert(offsetof(GpuDiReservoir, weightSum) == 28u);
static_assert(offsetof(GpuDiReservoir, rgbVectorWeight) == 32u);
static_assert(offsetof(GpuDiReservoir, W) == 44u);
static_assert(offsetof(GpuDiReservoir, M) == 48u);
static_assert(offsetof(GpuDiReservoir, randomSeed) == 52u);
static_assert(offsetof(GpuDiReservoir, octLightNormal) == 56u);
static_assert(offsetof(GpuDiReservoir, targetPdf) == 60u);

} // namespace vpx::renderer
