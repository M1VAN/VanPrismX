#include "rhi/resources/acceleration_structure.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <unordered_set>

namespace {

// CPU port of Carsten Wachter and Nikolaus Binder,
// "A Fast and Robust Method for Avoiding Self-Intersection",
// in Ray Tracing Gems (Apress, 2019), Chapter 6, Listing 6-1 (using std::bit_cast).
glm::vec3 OffsetRayOrigin(const glm::vec3& p, const glm::vec3& n) noexcept {
    constexpr float k_Origin     = 1.0f / 32.0f;
    constexpr float k_FloatScale = 1.0f / 65536.0f;
    constexpr float k_IntScale   = 256.0f;

    auto offsetComp = [](float c, float nc) noexcept -> float {
        if (std::fabs(c) < k_Origin) {
            return c + k_FloatScale * nc;
        }
        const int32_t of = static_cast<int32_t>(k_IntScale * nc);
        const uint32_t bits = std::bit_cast<uint32_t>(c);
        const uint32_t delta = static_cast<uint32_t>((c < 0.0f) ? -of : of);
        return std::bit_cast<float>(bits + delta);
    };

    return glm::vec3{
        offsetComp(p.x, n.x),
        offsetComp(p.y, n.y),
        offsetComp(p.z, n.z)
    };
}

// CPU port of Guy M. Morton (IBM Technical Report, 1966) 2D Z-order bit-interleaving
// and Abdalla G. M. Ahmed, Matt Pharr, and Hui Huang,
// "Z++: Temporal, Non-Uniform, and 3D Z Sampling" (ACM Trans. Graph., SIGGRAPH Asia 2026),
// Section 4.1, Eqs. (3), (5), and (6).
uint32_t Part1By1(uint32_t x) noexcept {
    x &= 0x0000FFFFu;
    x = (x | (x << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    x = (x | (x << 2u)) & 0x33333333u;
    x = (x | (x << 1u)) & 0x55555555u;
    return x;
}

uint32_t ComputeTemporalZIndex(uint32_t px, uint32_t py, uint32_t frameIndex) noexcept {
    const uint32_t morton = Part1By1(px) | (Part1By1(py) << 1u);
    const uint32_t interlacedFrame = frameIndex ^ ((frameIndex & 0xAAAAAAAAu) << 1u);
    const uint32_t stz = morton ^ (morton << 2u);
    return stz ^ interlacedFrame;
}

TEST(RtMathTest, TransformMatrixTranspose) {
    // Identity
    const glm::mat4 id(1.0f);
    const VkTransformMatrixKHR vkId = vpx::rhi::ToVkTransformMatrix(id);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            EXPECT_FLOAT_EQ(vkId.matrix[r][c], (r == c) ? 1.0f : 0.0f);
        }
    }

    // Pure translation (3, -4, 5)
    const glm::mat4 trans = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, -4.0f, 5.0f));
    const VkTransformMatrixKHR vkTrans = vpx::rhi::ToVkTransformMatrix(trans);
    EXPECT_FLOAT_EQ(vkTrans.matrix[0][3], 3.0f);
    EXPECT_FLOAT_EQ(vkTrans.matrix[1][3], -4.0f);
    EXPECT_FLOAT_EQ(vkTrans.matrix[2][3], 5.0f);

    // Combined TRS
    glm::mat4 trs = glm::translate(glm::mat4(1.0f), glm::vec3(-1.5f, 2.25f, 7.0f));
    trs = glm::rotate(trs, 0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, -0.5f)));
    trs = glm::scale(trs, glm::vec3(2.0f, 0.5f, 3.0f));
    const VkTransformMatrixKHR vkTrs = vpx::rhi::ToVkTransformMatrix(trs);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            EXPECT_FLOAT_EQ(vkTrs.matrix[r][c], trs[c][r]);
        }
    }
}

TEST(RtMathTest, OffsetRayScaleInvariance) {
    const float scales[] = { 0.0f, 1e-4f, 0.01f, 1.0f, 100.0f, 5000.0f, 10000.0f };
    const glm::vec3 normals[] = {
        glm::vec3(1.0f, 0.0f, 0.0f),
        glm::vec3(-1.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        glm::vec3(0.0f, -1.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, 1.0f),
        glm::vec3(0.0f, 0.0f, -1.0f),
        glm::normalize(glm::vec3(1.0f, 1.0f, 1.0f)),
        glm::normalize(glm::vec3(-1.0f, 0.5f, -0.75f))
    };

    for (float s : scales) {
        for (const glm::vec3& n : normals) {
            const glm::vec3 pPos = glm::vec3(s, -s, s * 0.5f);
            const glm::vec3 pNeg = -pPos;
            for (const glm::vec3& p : { pPos, pNeg }) {
                const glm::vec3 o = OffsetRayOrigin(p, n);
                EXPECT_TRUE(std::isfinite(o.x) && std::isfinite(o.y) && std::isfinite(o.z));
                EXPECT_GT(glm::dot(o - p, n), 0.0f)
                    << "scale=" << s << " p=(" << p.x << "," << p.y << "," << p.z << ")"
                    << " n=(" << n.x << "," << n.y << "," << n.z << ")";
            }
        }
    }
}

TEST(RtMathTest, TemporalZppBijection) {
    // 16 consecutive frames for the same pixel produce distinct indices.
    std::unordered_set<uint32_t> frameIndices;
    for (uint32_t f = 0; f < 16u; ++f) {
        frameIndices.insert(ComputeTemporalZIndex(5u, 9u, f));
    }
    EXPECT_EQ(frameIndices.size(), 16u);

    // 16x16 pixel tile on the same frame produces 256 distinct indices.
    std::unordered_set<uint32_t> tileIndices;
    for (uint32_t y = 0; y < 16u; ++y) {
        for (uint32_t x = 0; x < 16u; ++x) {
            tileIndices.insert(ComputeTemporalZIndex(x, y, 7u));
        }
    }
    EXPECT_EQ(tileIndices.size(), 256u);
}

} // namespace
