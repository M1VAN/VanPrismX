#pragma once

#include "rhi/pipeline/bindless_heap.h"

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>

namespace vpx::renderer {

namespace material_flags {
    constexpr uint32_t k_AlphaMask      = 1u << 0;
    constexpr uint32_t k_DoubleSided    = 1u << 1;
    constexpr uint32_t k_Unlit          = 1u << 2;
    constexpr uint32_t k_NormalMapIsBC5 = 1u << 3;
} // namespace material_flags

// 96-byte GPU PBR Material (matches src/shaders/common/gpu_types.slang under -fvk-use-scalar-layout)
struct alignas(16) GpuMaterial {
    glm::vec4 baseColorFactor{ 1.0f, 1.0f, 1.0f, 1.0f }; // Offset 0
    glm::vec3 emissiveFactor{ 0.0f, 0.0f, 0.0f };        // Offset 16 (pre-multiplied by emissiveStrength)
    float metallicFactor = 0.0f;                         // Offset 28
    float roughnessFactor = 1.0f;                        // Offset 32
    float normalScale = 1.0f;                            // Offset 36
    float occlusionStrength = 1.0f;                      // Offset 40
    float alphaCutoff = 0.5f;                            // Offset 44
    uint32_t baseColorTexIdx = static_cast<uint32_t>(rhi::FallbackTextureSlot::DefaultWhiteSrgb);   // Offset 48
    uint32_t normalTexIdx    = static_cast<uint32_t>(rhi::FallbackTextureSlot::DefaultNormalUnorm); // Offset 52
    uint32_t ormTexIdx       = static_cast<uint32_t>(rhi::FallbackTextureSlot::DefaultOrmUnorm);    // Offset 56
    uint32_t emissiveTexIdx  = static_cast<uint32_t>(rhi::FallbackTextureSlot::DefaultWhiteSrgb);   // Offset 60
    glm::vec2 uvOffset{ 0.0f, 0.0f };                    // Offset 64
    glm::vec2 uvScale{ 1.0f, 1.0f };                     // Offset 72
    float uvRotation = 0.0f;                             // Offset 80
    uint32_t samplerIdx = static_cast<uint32_t>(rhi::SamplerPreset::LinearRepeatAniso16); // Offset 84
    float ior = 1.5f;                                    // Offset 88
    uint32_t flags = 0;                                  // Offset 92
};

static_assert(sizeof(GpuMaterial) == 96, "GpuMaterial must be exactly 96 bytes");
static_assert(offsetof(GpuMaterial, baseColorTexIdx) == 48, "GpuMaterial::baseColorTexIdx offset mismatch");
static_assert(offsetof(GpuMaterial, uvOffset) == 64, "GpuMaterial::uvOffset offset mismatch");
static_assert(offsetof(GpuMaterial, uvRotation) == 80, "GpuMaterial::uvRotation offset mismatch");
static_assert(offsetof(GpuMaterial, flags) == 92, "GpuMaterial::flags offset mismatch");

} // namespace vpx::renderer
