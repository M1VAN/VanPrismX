#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>

namespace vpx::renderer {

// Bit flags for GpuFrameUniforms::hizFlags
inline constexpr uint32_t k_HiZFlagEnableHiZ      = 1u << 0;
inline constexpr uint32_t k_HiZFlagEnableTwoPhase = 1u << 1;
inline constexpr uint32_t k_HiZFlagHistoryValid   = 1u << 2;
inline constexpr uint32_t k_HiZFlagIsPhase2       = 1u << 3;

// Bit flags for GpuFrameUniforms::rtFlags
inline constexpr uint32_t k_RtFlagEnableShadows       = 1u << 0;
inline constexpr uint32_t k_RtFlagEnableSoftSun       = 1u << 1;
inline constexpr uint32_t k_RtFlagEnableTerminatorFix = 1u << 2;
inline constexpr uint32_t k_RtFlagDebugMaskHeatmap    = 1u << 3;
inline constexpr uint32_t k_RtFlagEnableRestirDi      = 1u << 4;
inline constexpr uint32_t k_RtFlagEnableHdriLights    = 1u << 5;
inline constexpr uint32_t k_RtFlagEnableRtgi          = 1u << 6;
inline constexpr uint32_t k_RtFlagEnableHashGrid      = 1u << 7;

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

    uint32_t _pad0 = 0;                                        // Offset 456
    uint32_t _pad1 = 0;                                        // Offset 460

    // Hi-Z & Compute Culling state (Offset 464..735)
    glm::mat4 view{ 1.0f };                                    // Offset 464
    glm::mat4 prevView{ 1.0f };                                // Offset 528
    glm::mat4 prevViewProj{ 1.0f };                            // Offset 592
    glm::vec4 projParams{ 0.0f };                              // Offset 656 (P00, P11, zNear, zFar)
    glm::vec4 prevProjParams{ 0.0f };                          // Offset 672 (prevP00, prevP11, prevZNear, prevZFar)
    glm::uvec4 hizParams{ 0u };                                // Offset 688 (hizWidth, hizHeight, mipCount, hizTexIdx)
    uint64_t visibleOpaqueIdsAddr = 0;                         // Offset 704
    uint64_t visibleMaskIdsAddr = 0;                           // Offset 712
    uint64_t phase2CandidatesAddr = 0;                         // Offset 720
    uint32_t hizFlags = 0;                                     // Offset 728
    uint32_t _pad2 = 0;                                        // Offset 732

    // Ray Tracing state (Offset 736..831 -> 832 bytes)
    uint64_t rtIndicesAddr = 0;                                // Offset 736
    uint64_t rtTriMaterialAddr = 0;                            // Offset 744
    uint32_t opaqueTriangleCount = 0;                          // Offset 752
    uint32_t rtFlags = 0;                                      // Offset 756
    float sunAngularRadiusRad = 0.0f;                          // Offset 760
    uint32_t frameIndex = 0;                                   // Offset 764

    // ReSTIR DI & HDRI Importance Sampling state (Offset 768..831 -> 832 bytes)
    uint64_t emissiveTrianglesAddr = 0;                        // Offset 768
    uint64_t emissiveCdfAddr = 0;                              // Offset 776
    uint64_t hdriSatRectsAddr = 0;                             // Offset 784
    uint64_t hdriSplitTreeAddr = 0;                            // Offset 792
    uint32_t emissiveTriangleCount = 0;                        // Offset 800
    uint32_t restirReuseTexIdx[3]{ 0u, 0u, 0u };               // Offset 804..815
    float totalEmissiveFlux = 0.0f;                            // Offset 816
    float hashGridMinCellSize = 0.05f;                         // Offset 820
    uint64_t hashGridAccumAddr = 0;                            // Offset 824
    uint64_t hashGridResolvedAddr = 0;                         // Offset 832
    uint32_t _pad3[2]{ 0u, 0u };                               // Offset 840..847 -> 848 bytes
};

static_assert(sizeof(GpuFrameUniforms) == 848, "GpuFrameUniforms must be 848 bytes");
static_assert(offsetof(GpuFrameUniforms, vertexPositionsAddr) == 352, "GpuFrameUniforms BDA offset mismatch");
static_assert(offsetof(GpuFrameUniforms, dfgLutTexIdx) == 424, "GpuFrameUniforms metadata offset mismatch");
static_assert(offsetof(GpuFrameUniforms, view) == 464, "GpuFrameUniforms view offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hizParams) == 688, "GpuFrameUniforms hizParams offset mismatch");
static_assert(offsetof(GpuFrameUniforms, visibleOpaqueIdsAddr) == 704, "GpuFrameUniforms visibleOpaqueIdsAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hizFlags) == 728, "GpuFrameUniforms hizFlags offset mismatch");
static_assert(offsetof(GpuFrameUniforms, rtIndicesAddr) == 736, "GpuFrameUniforms rtIndicesAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, rtTriMaterialAddr) == 744, "GpuFrameUniforms rtTriMaterialAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, opaqueTriangleCount) == 752, "GpuFrameUniforms opaqueTriangleCount offset mismatch");
static_assert(offsetof(GpuFrameUniforms, rtFlags) == 756, "GpuFrameUniforms rtFlags offset mismatch");
static_assert(offsetof(GpuFrameUniforms, sunAngularRadiusRad) == 760, "GpuFrameUniforms sunAngularRadiusRad offset mismatch");
static_assert(offsetof(GpuFrameUniforms, frameIndex) == 764, "GpuFrameUniforms frameIndex offset mismatch");
static_assert(offsetof(GpuFrameUniforms, emissiveTrianglesAddr) == 768, "GpuFrameUniforms emissiveTrianglesAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, emissiveCdfAddr) == 776, "GpuFrameUniforms emissiveCdfAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hdriSatRectsAddr) == 784, "GpuFrameUniforms hdriSatRectsAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hdriSplitTreeAddr) == 792, "GpuFrameUniforms hdriSplitTreeAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, emissiveTriangleCount) == 800, "GpuFrameUniforms emissiveTriangleCount offset mismatch");
static_assert(offsetof(GpuFrameUniforms, restirReuseTexIdx) == 804, "GpuFrameUniforms restirReuseTexIdx offset mismatch");
static_assert(offsetof(GpuFrameUniforms, totalEmissiveFlux) == 816, "GpuFrameUniforms totalEmissiveFlux offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hashGridMinCellSize) == 820, "GpuFrameUniforms hashGridMinCellSize offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hashGridAccumAddr) == 824, "GpuFrameUniforms hashGridAccumAddr offset mismatch");
static_assert(offsetof(GpuFrameUniforms, hashGridResolvedAddr) == 832, "GpuFrameUniforms hashGridResolvedAddr offset mismatch");

constexpr size_t k_FrameUniformsSlotStride = 1024; // 4 * 256 B alignment for ring-buffered slots
static_assert(k_FrameUniformsSlotStride >= sizeof(GpuFrameUniforms), "Slot stride must fit GpuFrameUniforms");

} // namespace vpx::renderer
