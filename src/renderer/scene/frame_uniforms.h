#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>

namespace vpx::renderer {

// Ring-buffered per-frame uniform block (256-byte aligned slots in Upload BDA buffer)
struct alignas(16) GpuFrameUniforms {
    glm::mat4 viewProj{ 1.0f };                                // Offset 0
    glm::mat4 invViewProj{ 1.0f };                             // Offset 64
    glm::mat4 modelMatrix{ 1.0f };                             // Offset 128

    glm::vec4 cameraPosAndExposure{ 0.0f, 0.0f, 0.0f, 0.0f };  // Offset 192 (xyz = worldPos, w = exposureEV)
    glm::vec4 sunDirAndIntensity{ 0.577f, 0.707f, 0.408f, 3.0f }; // Offset 208 (xyz = unit dir to sun, w = illuminance)
    glm::vec4 sunColorAndSkyFallback{ 1.0f, 0.96f, 0.90f, 1.0f }; // Offset 224 (rgb = sun linear color, w = sky intensity)
    glm::vec4 shIrradiance[7]{};                               // Offset 240..351 (L2 SH coefficients packed in 7 vec4s)

    // 64-bit BDA pointers (Offset 352..423)
    uint64_t vertexPositionsAddr = 0;
    uint64_t vertexAttributesAddr = 0;
    uint64_t meshletsAddr = 0;
    uint64_t meshletVerticesAddr = 0;
    uint64_t meshletTrianglesAddr = 0;
    uint64_t meshletBoundsAddr = 0;
    uint64_t materialsAddr = 0;
    uint64_t cullingParamsAddr = 0;
    uint64_t cullingOutputAddr = 0;

    // Bindless IBL / LUT handles & frame controls (Offset 424..455)
    uint32_t dfgLutTexIdx = 0;
    uint32_t prefilteredEnvCubemapIdx = 0;
    uint32_t debugMode = 0;
    uint32_t toneMapMode = 0;
    uint32_t totalMeshlets = 0;
    uint32_t opaqueMeshletCount = 0;
    uint32_t maskMeshletCount = 0;
    float time = 0.0f;

    uint32_t _pad[2]{ 0, 0 };                                  // Offset 456..463 -> 464 bytes (16-byte aligned)
};

static_assert(sizeof(GpuFrameUniforms) == 464, "GpuFrameUniforms must be 464 bytes");
static_assert(offsetof(GpuFrameUniforms, vertexPositionsAddr) == 352, "GpuFrameUniforms BDA offset mismatch");
static_assert(offsetof(GpuFrameUniforms, dfgLutTexIdx) == 424, "GpuFrameUniforms metadata offset mismatch");

constexpr size_t k_FrameUniformsSlotStride = 512; // >= 256 B alignment for ring-buffered slots
static_assert(k_FrameUniformsSlotStride >= sizeof(GpuFrameUniforms), "Slot stride must fit GpuFrameUniforms");

} // namespace vpx::renderer
