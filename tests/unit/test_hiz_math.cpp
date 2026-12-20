#include "renderer/scene/camera.h"

#include <gtest/gtest.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

// Math specification test for upcoming Hi-Z mip0 coverage and analytical sphere projection.
// NOTE: ProjectSphereReverseZ assumes d > radius (disjoint from camera plane); production
// shaders must guard d <= radius (treating the sphere as visible) before dividing by d2 - r2.
struct Extent2D {
    uint32_t w = 0;
    uint32_t h = 0;
};

class HiZMip0CoverageTest : public ::testing::TestWithParam<Extent2D> {};

TEST_P(HiZMip0CoverageTest, FloorPotBoxCoversEverySourcePixelWithZeroGaps) {
    const Extent2D src = GetParam();
    const uint32_t dstW = std::max(1u, std::bit_floor(src.w));
    const uint32_t dstH = std::max(1u, std::bit_floor(src.h));

    std::vector<uint8_t> covered(static_cast<size_t>(src.w) * src.h, 0u);

    for (uint32_t y = 0; y < dstH; ++y) {
        const uint32_t y0 = (y * src.h) / dstH;
        const uint32_t y1 = std::min(
            src.h - 1u,
            ((y + 1u) * src.h + dstH - 1u) / dstH - 1u
        );
        ASSERT_LE(y1 - y0 + 1u, 3u);

        for (uint32_t x = 0; x < dstW; ++x) {
            const uint32_t x0 = (x * src.w) / dstW;
            const uint32_t x1 = std::min(
                src.w - 1u,
                ((x + 1u) * src.w + dstW - 1u) / dstW - 1u
            );
            ASSERT_LE(x1 - x0 + 1u, 3u);

            for (uint32_t sy = y0; sy <= y1; ++sy) {
                for (uint32_t sx = x0; sx <= x1; ++sx) {
                    covered[static_cast<size_t>(sy) * src.w + sx] = 1u;
                }
            }
        }
    }

    for (size_t i = 0; i < covered.size(); ++i) {
        ASSERT_EQ(covered[i], 1u) << "Uncovered source pixel index " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Viewports,
    HiZMip0CoverageTest,
    ::testing::Values(
        Extent2D{ 1u, 1u },
        Extent2D{ 2u, 2u },
        Extent2D{ 3u, 5u },
        Extent2D{ 127u, 73u },
        Extent2D{ 1279u, 721u },
        Extent2D{ 1280u, 720u },
        Extent2D{ 1920u, 1080u },
        Extent2D{ 2560u, 1440u }
    )
);

struct SphereBoundsUV {
    glm::vec2 uvMin{};
    glm::vec2 uvMax{};
    float nearestReverseZ = 0.0f;
};

// Closed-form view-space sphere-to-UV projection (Mara & McGuire 2013) adapted for
// right-handed -Z view space, Reverse-Z [1 near .. 0 far], and Vulkan Y-flip (proj[1][1] < 0).
[[nodiscard]] SphereBoundsUV ProjectSphereReverseZ(
    const glm::vec3& viewCenter,
    float radius,
    const glm::mat4& proj
) noexcept {
    const float d = -viewCenter.z;
    const float d2 = d * d;
    const float r2 = radius * radius;
    const float invDenom = 1.0f / (d2 - r2);

    const float tx = radius * std::sqrt(std::max(0.0f, viewCenter.x * viewCenter.x + d2 - r2));
    const float ty = radius * std::sqrt(std::max(0.0f, viewCenter.y * viewCenter.y + d2 - r2));

    const float slopeMinX = (viewCenter.x * d - tx) * invDenom;
    const float slopeMaxX = (viewCenter.x * d + tx) * invDenom;
    const float slopeMinY = (viewCenter.y * d - ty) * invDenom;
    const float slopeMaxY = (viewCenter.y * d + ty) * invDenom;

    const float p00 = std::abs(proj[0][0]);
    const float p11 = std::abs(proj[1][1]);

    // proj[1][1] < 0 flips NDC Y relative to view-space +Y
    const float ndcMinX = slopeMinX * p00;
    const float ndcMaxX = slopeMaxX * p00;
    const float ndcMinY = -slopeMaxY * p11;
    const float ndcMaxY = -slopeMinY * p11;

    const float zNearView = -(d - radius);
    const glm::vec4 clipNear = proj * glm::vec4(0.0f, 0.0f, zNearView, 1.0f);

    return SphereBoundsUV{
        .uvMin = { ndcMinX * 0.5f + 0.5f, ndcMinY * 0.5f + 0.5f },
        .uvMax = { ndcMaxX * 0.5f + 0.5f, ndcMaxY * 0.5f + 0.5f },
        .nearestReverseZ = clipNear.z / clipNear.w
    };
}

TEST(HiZSphereProjectionTest, AnalyticalBoundsConservativelyContainSphereSurface) {
    const vpx::renderer::Camera cam(vpx::renderer::CameraCreateInfo{
        .mode = vpx::renderer::CameraMode::Fly,
        .position = { 0.0f, 0.0f, 0.0f },
        .target = { 0.0f, 0.0f, -1.0f },
        .fovDegrees = 60.0f,
        .nearPlane = 0.1f,
        .farPlane = 1000.0f,
        .aspect = 16.0f / 9.0f
    });
    const glm::mat4& proj = cam.GetProjectionMatrix();

    struct SphereCase {
        glm::vec3 center;
        float radius;
    };
    const SphereCase cases[] = {
        { { 0.0f, 0.0f, -5.0f }, 0.75f },
        { { 2.5f, -1.2f, -8.0f }, 1.0f },
        { { -4.0f, 3.0f, -15.0f }, 2.25f },
        { { 0.3f, 0.4f, -1.5f }, 0.5f }
    };

    for (const auto& s : cases) {
        const SphereBoundsUV bounds = ProjectSphereReverseZ(s.center, s.radius, proj);

        // Verify analytical bounds strictly enclose all 26 axis/diagonal points on the sphere surface
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0) {
                        continue;
                    }
                    const glm::vec3 dir = glm::normalize(glm::vec3(
                        static_cast<float>(dx),
                        static_cast<float>(dy),
                        static_cast<float>(dz)
                    ));
                    const glm::vec3 pt = s.center + dir * s.radius;
                    const glm::vec4 clip = proj * glm::vec4(pt, 1.0f);
                    const glm::vec3 ndc = glm::vec3(clip) / clip.w;
                    const glm::vec2 uv(ndc.x * 0.5f + 0.5f, ndc.y * 0.5f + 0.5f);

                    constexpr float k_Eps = 1e-4f;
                    EXPECT_LE(bounds.uvMin.x, uv.x + k_Eps);
                    EXPECT_GE(bounds.uvMax.x, uv.x - k_Eps);
                    EXPECT_LE(bounds.uvMin.y, uv.y + k_Eps);
                    EXPECT_GE(bounds.uvMax.y, uv.y - k_Eps);
                    EXPECT_GE(bounds.nearestReverseZ, ndc.z - k_Eps);
                }
            }
        }
    }
}

} // namespace
