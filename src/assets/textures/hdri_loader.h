#pragma once

#include <glm/vec4.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace vpx::assets {

inline constexpr uint32_t k_HdriSatDepth       = 12u;
inline constexpr uint32_t k_HdriSatLeafCount   = 1u << k_HdriSatDepth; // 4096 equal-mass rects = 64 KiB
inline constexpr float k_MaxHdriFp16Radiance   = 65000.0f;             // Finite FP16 ceiling (< 65504 max)

enum class HdriLoadError : uint8_t {
    FileNotFound,
    DecodeFailed,
    InvalidDimensions
};

[[nodiscard]] std::string_view HdriLoadErrorToString(HdriLoadError error) noexcept;

// Internal binary-split node for O(D) MIS PDF lookup (8 bytes, matches common/hdri_sampling.slang).
struct alignas(8) HdriSplitNode {
    float splitCoord = 0.5f;
    uint32_t axis = 0u; // 0 = X (u), 1 = Y (v)
};
static_assert(sizeof(HdriSplitNode) == 8u, "HdriSplitNode must be 8 bytes");

struct HdriSatTables {
    std::vector<glm::vec4> satRects;      // k_HdriSatLeafCount leaves: (x0, y0, x1, y1) in [0, 1]^2
    std::vector<HdriSplitNode> splitTree; // 1-indexed [1 .. k_HdriSatLeafCount - 1]
};

struct HdriData {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint16_t> rgba16fPixels;  // width * height * 4 FP16 values (VK_FORMAT_R16G16B16A16_SFLOAT)
    HdriSatTables sat;
};

// Pure CPU builder for Non-Uniform Z++ equal-mass SAT rectangles and internal split tree.
// Ref: Abdalla G. M. Ahmed, Matt Pharr, and Hui Huang,
// "Z++: Temporal, Non-Uniform, and 3D Z Sampling",
// ACM Trans. Graph. (SIGGRAPH Asia 2026), Vol. 45, No. 6, Article 210, Section 4.2, Algorithm 1.
[[nodiscard]] std::expected<HdriSatTables, HdriLoadError>
BuildNonUniformZppSat(std::span<const float> rgba32f, uint32_t width, uint32_t height) noexcept;

// Loads a Radiance .hdr or OpenEXR .exr equirectangular environment map, sanitizes/clamps to finite FP16 range,
// packs RGBA16F pixels, and builds matching Non-Uniform Z++ SAT tables.
[[nodiscard]] std::expected<HdriData, HdriLoadError>
LoadHdriFromFile(const std::filesystem::path& hdrPath) noexcept;

} // namespace vpx::assets
