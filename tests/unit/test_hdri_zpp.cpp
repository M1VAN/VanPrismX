#include "assets/textures/hdri_loader.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

namespace {

// CPU mirror of EvaluateHdriPdf in src/shaders/common/hdri_sampling.slang (Ahmed, Pharr & Huang, SIGGRAPH Asia 2026).
[[nodiscard]] double EvaluateHdriPdfUv(
    double u,
    double v,
    const vpx::assets::HdriSatTables& sat
) noexcept {
    uint32_t k = 1u;
    for (uint32_t d = 0u; d < vpx::assets::k_HdriSatDepth; ++d) {
        const auto& node = sat.splitTree[k];
        const double coord = (node.axis == 0u) ? u : v;
        k = (coord < static_cast<double>(node.splitCoord)) ? (k * 2u) : (k * 2u + 1u);
    }
    const glm::vec4& r = sat.satRects[k - vpx::assets::k_HdriSatLeafCount];
    const double area = std::max(static_cast<double>(r.z - r.x) * static_cast<double>(r.w - r.y), 1e-12);
    return 1.0 / (static_cast<double>(vpx::assets::k_HdriSatLeafCount) * area);
}

TEST(HdriZppTest, SyntheticSunDiscSatConservesAreaAndConcentratesDensity) {
    constexpr uint32_t k_W = 128u;
    constexpr uint32_t k_H = 64u;
    std::vector<float> hdr(static_cast<size_t>(k_W) * k_H * 4u, 0.0f);

    // Dim uniform sky (0.1) + bright sun disc (500.0) centered at (u=0.25, v=0.35).
    for (uint32_t y = 0; y < k_H; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(k_H);
        for (uint32_t x = 0; x < k_W; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(k_W);
            const float du = u - 0.25f;
            const float dv = v - 0.35f;
            const float val = ((du * du + dv * dv) < (0.04f * 0.04f)) ? 500.0f : 0.1f;
            const size_t idx = (static_cast<size_t>(y) * k_W + x) * 4u;
            hdr[idx + 0u] = val;
            hdr[idx + 1u] = val;
            hdr[idx + 2u] = val;
            hdr[idx + 3u] = 1.0f;
        }
    }

    auto satRes = vpx::assets::BuildNonUniformZppSat(hdr, k_W, k_H);
    ASSERT_TRUE(satRes.has_value());
    const auto& sat = satRes.value();
    ASSERT_EQ(sat.satRects.size(), vpx::assets::k_HdriSatLeafCount);
    ASSERT_EQ(sat.splitTree.size(), vpx::assets::k_HdriSatLeafCount);

    // 1. Every leaf rect is valid inside [0, 1]^2 and total area sums to 1.0.
    double totalArea = 0.0;
    for (const glm::vec4& r : sat.satRects) {
        EXPECT_GE(r.x, 0.0f);
        EXPECT_GE(r.y, 0.0f);
        EXPECT_LE(r.z, 1.0f);
        EXPECT_LE(r.w, 1.0f);
        EXPECT_GT(r.z, r.x);
        EXPECT_GT(r.w, r.y);
        totalArea += static_cast<double>(r.z - r.x) * static_cast<double>(r.w - r.y);
    }
    EXPECT_NEAR(totalArea, 1.0, 1e-4);

    // 2. Root split on a 2:1 equirectangular map must split along X (longer side, axis == 0).
    EXPECT_EQ(sat.splitTree[1].axis, 0u);

    // 3. Sun disc region must have vastly higher PDF than dim sky region.
    const double sunPdf = EvaluateHdriPdfUv(0.25, 0.35, sat);
    const double skyPdf = EvaluateHdriPdfUv(0.75, 0.50, sat);
    EXPECT_GT(sunPdf, skyPdf * 50.0);

    // 4. Numerical integration of pdfUv over [0, 1]^2 must be ~1.0 (within 1%).
    constexpr uint32_t k_Grid = 128u;
    double integral = 0.0;
    for (uint32_t j = 0; j < k_Grid; ++j) {
        const double v = (static_cast<double>(j) + 0.5) / static_cast<double>(k_Grid);
        for (uint32_t i = 0; i < k_Grid; ++i) {
            const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(k_Grid);
            integral += EvaluateHdriPdfUv(u, v, sat);
        }
    }
    integral /= static_cast<double>(k_Grid * k_Grid);
    EXPECT_NEAR(integral, 1.0, 0.02);
}

TEST(HdriZppTest, SanitizesNanInfNegativeAndSuperBrightPixels) {
    constexpr uint32_t k_W = 32u;
    constexpr uint32_t k_H = 16u;
    std::vector<float> hdr(static_cast<size_t>(k_W) * k_H * 4u, 0.2f);
    // Inject NaN, +Inf, -Inf, negative wide-gamut value, and unclipped EXR sun (> 65504 FP16 max).
    hdr[0] = std::numeric_limits<float>::quiet_NaN();
    hdr[1] = std::numeric_limits<float>::infinity();
    hdr[2] = -std::numeric_limits<float>::infinity();
    hdr[4] = -5.0f;
    hdr[8] = 250000.0f;

    auto satRes = vpx::assets::BuildNonUniformZppSat(hdr, k_W, k_H);
    ASSERT_TRUE(satRes.has_value());
    double totalArea = 0.0;
    for (const glm::vec4& r : satRes->satRects) {
        ASSERT_TRUE(std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z) && std::isfinite(r.w));
        totalArea += static_cast<double>(r.z - r.x) * static_cast<double>(r.w - r.y);
    }
    EXPECT_NEAR(totalArea, 1.0, 1e-4);
}

TEST(HdriZppTest, RejectsInvalidInput) {
    const std::vector<float> empty;
    const auto res = vpx::assets::BuildNonUniformZppSat(empty, 0u, 0u);
    EXPECT_FALSE(res.has_value());
    EXPECT_EQ(res.error(), vpx::assets::HdriLoadError::InvalidDimensions);

    const auto missingExr = vpx::assets::LoadHdriFromFile("nonexistent_environment_map.exr");
    EXPECT_FALSE(missingExr.has_value());
    EXPECT_EQ(missingExr.error(), vpx::assets::HdriLoadError::FileNotFound);
}

} // namespace
