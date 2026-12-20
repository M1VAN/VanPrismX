#include "core/geometry.h"
#include "renderer/scene/meshlet.h"

#include <gtest/gtest.h>
#include <glm/glm.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

[[nodiscard]] glm::vec3 OctDecodeUnitVector(glm::vec2 p) noexcept {
    glm::vec3 v(p.x, p.y, 1.0f - std::abs(p.x) - std::abs(p.y));
    if (v.z < 0.0f) {
        const float oldX = v.x;
        const float oldY = v.y;
        v.x = (1.0f - std::abs(oldY)) * (oldX >= 0.0f ? 1.0f : -1.0f);
        v.y = (1.0f - std::abs(oldX)) * (oldY >= 0.0f ? 1.0f : -1.0f);
    }
    return glm::normalize(v);
}

[[nodiscard]] glm::vec3 DecodeOctNormal(uint32_t packed) noexcept {
    const auto ix = static_cast<int16_t>(packed & 0xFFFFu);
    const auto iy = static_cast<int16_t>((packed >> 16u) & 0xFFFFu);
    return OctDecodeUnitVector(glm::vec2(
        static_cast<float>(ix) / 32767.0f,
        static_cast<float>(iy) / 32767.0f
    ));
}

[[nodiscard]] std::pair<glm::vec3, float> DecodeOctTangent(uint32_t packed) noexcept {
    const auto ix = static_cast<int16_t>(packed & 0xFFFFu);
    const auto uy = static_cast<uint16_t>((packed >> 16u) & 0xFFFFu);
    const float sign = ((uy & 1u) != 0u) ? -1.0f : 1.0f;
    const auto iy = static_cast<int16_t>(uy & static_cast<uint16_t>(~1u));
    const glm::vec3 tangent = OctDecodeUnitVector(glm::vec2(
        static_cast<float>(ix) / 32767.0f,
        static_cast<float>(iy) / 32766.0f
    ));
    return { tangent, sign };
}

void VerifyMeshletInvariants(const vpx::renderer::MeshletData& data) {
    ASSERT_FALSE(data.meshlets.empty());
    ASSERT_EQ(data.meshlets.size(), data.bounds.size());
    ASSERT_EQ(data.positions.size(), data.attributes.size());
    EXPECT_EQ(data.meshletTriangles.size() % 4u, 0u);

    for (size_t i = 0; i < data.meshlets.size(); ++i) {
        const auto& m = data.meshlets[i];
        const auto& b = data.bounds[i];

        const uint32_t vtxCount = m.GetVertexCount();
        const uint32_t triCount = m.GetTriangleCount();
        EXPECT_GE(vtxCount, 1u);
        EXPECT_LE(vtxCount, vpx::renderer::k_MaxMeshletVertices);
        EXPECT_GE(triCount, 1u);
        EXPECT_LE(triCount, vpx::renderer::k_MaxMeshletTriangles);

        ASSERT_LE(static_cast<size_t>(m.vertexOffset) + vtxCount, data.meshletVertices.size());
        ASSERT_LE(static_cast<size_t>(m.triangleOffset) + triCount * 3u, data.meshletTriangles.size());

        for (uint32_t t = 0; t < triCount * 3u; ++t) {
            EXPECT_LT(data.meshletTriangles[m.triangleOffset + t], vtxCount);
        }

        EXPECT_TRUE(std::isfinite(b.center[0]));
        EXPECT_TRUE(std::isfinite(b.center[1]));
        EXPECT_TRUE(std::isfinite(b.center[2]));
        EXPECT_TRUE(std::isfinite(b.radius));
        EXPECT_GT(b.radius, 0.0f);
        EXPECT_TRUE(std::isfinite(b.coneAxis[0]));
        EXPECT_TRUE(std::isfinite(b.coneAxis[1]));
        EXPECT_TRUE(std::isfinite(b.coneAxis[2]));
        EXPECT_TRUE(std::isfinite(b.coneCutoff));
    }
}

TEST(MeshletTest, PackCountsAndMaterialRoundTripBoundaries) {
    struct Case {
        uint32_t vertices;
        uint32_t triangles;
        uint32_t material;
    };
    const std::array<Case, 4> cases = {{
        { 0u, 0u, 0u },
        { 64u, 126u, 0u },
        { 64u, 126u, 65535u },
        { 1u, 1u, 42u }
    }};

    for (const auto& c : cases) {
        vpx::renderer::Meshlet m{};
        m.packedCountsAndMaterial = vpx::renderer::Meshlet::PackCountsAndMaterial(
            c.vertices, c.triangles, c.material
        );
        EXPECT_EQ(m.GetVertexCount(), c.vertices);
        EXPECT_EQ(m.GetTriangleCount(), c.triangles);
        EXPECT_EQ(m.GetMaterialIndex(), c.material);
    }
}

TEST(MeshletTest, ProceduralCubeAndSphereRespectHardwareLimits) {
    const auto cube = vpx::renderer::MeshletBuilder::CreateCubeMesh(2.0f);
    VerifyMeshletInvariants(cube);

    const auto sphere = vpx::renderer::MeshletBuilder::CreateSphereMesh(1.5f, 32u, 16u);
    VerifyMeshletInvariants(sphere);
}

TEST(MeshletTest, OctahedralNormalAndTangentEncodeDecodeRoundTrip) {
    const std::array<glm::vec3, 8> dirs = {{
        glm::vec3(1.0f, 0.0f, 0.0f),
        glm::vec3(-1.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        glm::vec3(0.0f, -1.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, 1.0f),
        glm::vec3(0.0f, 0.0f, -1.0f),
        glm::normalize(glm::vec3(1.0f, 1.0f, 1.0f)),
        glm::normalize(glm::vec3(-0.3f, 0.7f, -0.64f))
    }};

    for (const glm::vec3& n : dirs) {
        const glm::vec3 decodedN = DecodeOctNormal(vpx::EncodeOctNormal(n));
        EXPECT_GT(glm::dot(decodedN, n), 0.9999f);

        const auto [decPos, signPos] = DecodeOctTangent(vpx::EncodeOctTangent(n, 1.0f));
        EXPECT_FLOAT_EQ(signPos, 1.0f);
        EXPECT_GT(glm::dot(decPos, n), 0.9998f);

        const auto [decNeg, signNeg] = DecodeOctTangent(vpx::EncodeOctTangent(n, -1.0f));
        EXPECT_FLOAT_EQ(signNeg, -1.0f);
        EXPECT_GT(glm::dot(decNeg, n), 0.9998f);

        const glm::vec3 tangent = vpx::BranchlessONBTangent(n);
        EXPECT_NEAR(glm::length(tangent), 1.0f, 1e-5f);
        EXPECT_NEAR(glm::dot(tangent, n), 0.0f, 1e-5f);
    }

    // Zero-length input must not produce NaN during octahedral encoding/decoding
    const glm::vec3 zeroDecoded = DecodeOctNormal(vpx::EncodeOctNormal(glm::vec3(0.0f)));
    EXPECT_TRUE(std::isfinite(zeroDecoded.x));
    EXPECT_TRUE(std::isfinite(zeroDecoded.y));
    EXPECT_TRUE(std::isfinite(zeroDecoded.z));
}

TEST(MeshletTest, DegenerateZeroAreaTriangleDoesNotProduceNaN) {
    std::vector<vpx::VertexPosition> positions = {
        { { 0.0f, 0.0f, 0.0f } },
        { { 1.0f, 0.0f, 0.0f } },
        { { 2.0f, 0.0f, 0.0f } }
    };
    std::vector<vpx::VertexAttribute> attributes(3);
    for (auto& attr : attributes) {
        attr.octNormal = vpx::EncodeOctNormal({ 0.0f, 1.0f, 0.0f });
        attr.octTangentAndSign = vpx::EncodeOctTangent({ 1.0f, 0.0f, 0.0f }, 1.0f);
    }
    const std::array<uint32_t, 3> indices = { 0u, 1u, 2u };

    const auto data = vpx::renderer::MeshletBuilder::BuildMeshlets(
        std::move(positions),
        std::move(attributes),
        indices,
        0u,
        0u,
        vpx::renderer::k_MaxMeshletVertices,
        vpx::renderer::k_MaxMeshletTriangles,
        0.5f,
        nullptr,
        /*logSummary=*/false
    );

    // meshopt_buildMeshlets may legally emit 0 meshlets for fully degenerate triangles;
    // any emitted bounds must still contain strictly finite values.
    ASSERT_EQ(data.meshlets.size(), data.bounds.size());
    for (const auto& b : data.bounds) {
        EXPECT_TRUE(std::isfinite(b.center[0]));
        EXPECT_TRUE(std::isfinite(b.center[1]));
        EXPECT_TRUE(std::isfinite(b.center[2]));
        EXPECT_TRUE(std::isfinite(b.radius));
        EXPECT_TRUE(std::isfinite(b.coneAxis[0]));
        EXPECT_TRUE(std::isfinite(b.coneAxis[1]));
        EXPECT_TRUE(std::isfinite(b.coneAxis[2]));
        EXPECT_TRUE(std::isfinite(b.coneCutoff));
    }
}

} // namespace
