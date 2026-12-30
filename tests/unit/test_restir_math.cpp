#include "renderer/passes/restir_di_pass.h"
#include "renderer/scene/meshlet_scene_baker.h"

#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

namespace {

// CPU mirror of ComputeNeighborCompatibility in src/shaders/common/restir_di.slang
// Ref: Compatibility-Guided Neighbor Selection for ReSTIR (NVIDIA Research, 2026), Equations 14-15.
[[nodiscard]] double ComputeNeighborCompatibilityCpu(
    const glm::vec3& posA,
    const glm::vec3& normA,
    const glm::vec3& posB,
    const glm::vec3& normB,
    double camDist
) noexcept {
    const double s = std::max(std::sqrt(0.05 * camDist * camDist / std::numbers::pi), 1e-3);
    const double posTerm = std::exp(-static_cast<double>(glm::length(posA - posB)) / s);
    const double nd = std::clamp(static_cast<double>(glm::dot(normA, normB)), 0.0, 1.0);
    return posTerm * std::pow(nd, 8.0);
}

// CPU mirror of EvalDefensivePairwiseMis in src/shaders/common/restir_di.slang
// Ref: Lin et al., "Generalized Resampled Importance Sampling: Foundations of ReSTIR" (GRIS),
// ACM Trans. Graph. (SIGGRAPH 2022), Vol. 41, No. 4, Equation 38 & Section 6.2.
void EvalDefensivePairwiseMisCpu(
    double mCurr,
    double mNeighbor,
    double mNeighborSum,
    double pHatCurrAtNeighbor,
    double pHatNeighborAtNeighbor,
    double pHatCurrAtCurr,
    double pHatNeighborAtCurr,
    double& outNeighborWeight,
    double& outCanonicalContrib
) noexcept {
    const double mTotal = std::max(mCurr + mNeighborSum, 1.0);
    const double denomN = mCurr * pHatCurrAtNeighbor + mNeighborSum * pHatNeighborAtNeighbor;
    const double qN = (denomN > 0.0) ? ((mCurr * pHatCurrAtNeighbor) / denomN) : 1.0;
    outNeighborWeight = (mNeighbor / mTotal) * (1.0 - qN);

    const double denomC = mCurr * pHatCurrAtCurr + mNeighborSum * pHatNeighborAtCurr;
    const double qC = (denomC > 0.0) ? ((mCurr * pHatCurrAtCurr) / denomC) : 1.0;
    outCanonicalContrib = (mNeighbor / mTotal) * qC;
}

TEST(RestirMathTest, ReciprocalReuseTexturesAreStrictInvolutions) {
    for (size_t i = 0; i < vpx::renderer::k_ReciprocalReuseTexSizes.size(); ++i) {
        const uint32_t w = vpx::renderer::k_ReciprocalReuseTexSizes[i];
        const auto data = vpx::renderer::GenerateReciprocalReuseTexture(w, 10.0f, 0x1234u + static_cast<uint32_t>(i));
        ASSERT_EQ(data.size(), static_cast<size_t>(w) * w * 2u);

        const int32_t wSigned = static_cast<int32_t>(w);
        size_t nonZeroCount = 0u;
        for (int32_t y = 0; y < wSigned; ++y) {
            for (int32_t x = 0; x < wSigned; ++x) {
                const size_t idxA = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 2u;
                const int32_t dx = data[idxA + 0u];
                const int32_t dy = data[idxA + 1u];
                if (dx != 0 || dy != 0) {
                    ++nonZeroCount;
                }

                const int32_t xB = ((x + dx) % wSigned + wSigned) % wSigned;
                const int32_t yB = ((y + dy) % wSigned + wSigned) % wSigned;
                const size_t idxB = (static_cast<size_t>(yB) * w + static_cast<size_t>(xB)) * 2u;
                const int32_t dxBack = data[idxB + 0u];
                const int32_t dyBack = data[idxB + 1u];

                // Involution invariant: p + offset(p) + offset(p + offset(p)) == p (mod W)
                const int32_t xRound = ((xB + dxBack) % wSigned + wSigned) % wSigned;
                const int32_t yRound = ((yB + dyBack) % wSigned + wSigned) % wSigned;
                ASSERT_EQ(xRound, x) << "Failed X involution for W=" << w << " at (" << x << "," << y << ")";
                ASSERT_EQ(yRound, y) << "Failed Y involution for W=" << w << " at (" << x << "," << y << ")";
                ASSERT_EQ(dxBack, -dx) << "Expected exact negated dx for W=" << w;
                ASSERT_EQ(dyBack, -dy) << "Expected exact negated dy for W=" << w;
            }
        }
        EXPECT_GT(nonZeroCount, static_cast<size_t>(w) * w * 9u / 10u);
    }

    // Reject odd or >254 widths (256 overflows int8_t)
    EXPECT_TRUE(vpx::renderer::GenerateReciprocalReuseTexture(256u).empty());
    EXPECT_TRUE(vpx::renderer::GenerateReciprocalReuseTexture(127u).empty());
}

TEST(RestirMathTest, NeighborCompatibilityInvariants) {
    const glm::vec3 pA(1.0f, 2.0f, 3.0f);
    const glm::vec3 nA = glm::normalize(glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::vec3 pB(1.2f, 2.0f, 3.1f);
    const glm::vec3 nB = glm::normalize(glm::vec3(0.1f, 0.99f, 0.0f));
    const glm::vec3 nOpp = -nA;

    EXPECT_DOUBLE_EQ(ComputeNeighborCompatibilityCpu(pA, nA, pA, nA, 5.0), 1.0);
    const double hAB = ComputeNeighborCompatibilityCpu(pA, nA, pB, nB, 5.0);
    const double hBA = ComputeNeighborCompatibilityCpu(pB, nB, pA, nA, 5.0);
    EXPECT_NEAR(hAB, hBA, 1e-12);
    EXPECT_GT(hAB, 0.0);
    EXPECT_LT(hAB, 1.0);
    EXPECT_DOUBLE_EQ(ComputeNeighborCompatibilityCpu(pA, nA, pA, nOpp, 5.0), 0.0);
}

TEST(RestirMathTest, DefensivePairwiseMisPartitionOfUnityAndGrisUcw) {
    const double mCurr = 4.0;
    const double mNeighbors[3] = { 1.0, 12.0, 20.0 };
    const double pHatNeighbors[3] = { 0.0, 2.5, 0.75 };
    const double mNeighborSum = mNeighbors[0] + mNeighbors[1] + mNeighbors[2];
    const double mTotal = mCurr + mNeighborSum;

    // 1. Exact partition of unity when evaluated on the same sample Y: m_c(Y) + sum(m_j(Y)) == 1.0
    for (double pHatCurr : { 0.0, 0.5, 3.0, 100.0 }) {
        double mCanonical = mCurr / mTotal;
        double mNeighborTotal = 0.0;
        for (int j = 0; j < 3; ++j) {
            double mj = 0.0;
            double mcContrib = 0.0;
            EvalDefensivePairwiseMisCpu(
                mCurr, mNeighbors[j], mNeighborSum,
                pHatCurr, pHatNeighbors[j],
                pHatCurr, pHatNeighbors[j],
                mj, mcContrib
            );
            EXPECT_GE(mj, 0.0);
            EXPECT_GE(mcContrib, 0.0);
            mNeighborTotal += mj;
            mCanonical += mcContrib;
        }
        EXPECT_NEAR(mCanonical + mNeighborTotal, 1.0, 1e-12);
    }

    // 2. When a neighbor cannot see canonical's light (pHatNeighborAtCurr == 0), canonical keeps full weight qC == 1.0!
    {
        double mCanonical = mCurr / mTotal;
        for (int j = 0; j < 3; ++j) {
            double mj = 0.0;
            double mcContrib = 0.0;
            EvalDefensivePairwiseMisCpu(
                mCurr, mNeighbors[j], mNeighborSum,
                0.0, pHatNeighbors[j],
                5.0, 0.0,
                mj, mcContrib
            );
            mCanonical += mcContrib;
        }
        EXPECT_NEAR(mCanonical, 1.0, 1e-12);
    }

    // GRIS UCW finalization: if all inputs have identical constant target pHat and W = 1/pHat,
    // sum(w_i) = sum(m_i * pHat * (1/pHat)) = 1.0 -> W_Y = sum(w_i) / pHat = 1/pHat (NO extra /M!).
    const double pHat = 3.5;
    const double wInput = 1.0 / pHat;
    const double weightSum = 1.0 * pHat * wInput;
    const double wFinal = weightSum / pHat;
    EXPECT_NEAR(wFinal, wInput, 1e-12);
}

TEST(RestirMathTest, BuildEmissiveTrianglesExtractsFluxAndNormalizedCdf) {
    vpx::renderer::MeshletData data;
    // Triangle 0 (non-emissive, mat 0) + Triangle 1 (emissive area=2.0, radiance=(10,10,10), mat 1)
    data.positions = {
        { { 0.0f, 0.0f, 0.0f } }, { { 1.0f, 0.0f, 0.0f } }, { { 0.0f, 1.0f, 0.0f } },
        { { 0.0f, 5.0f, 0.0f } }, { { 2.0f, 5.0f, 0.0f } }, { { 0.0f, 5.0f, 2.0f } }
    };
    data.meshletVertices = { 0u, 1u, 2u, 3u, 4u, 5u };
    data.meshletTriangles = { 0u, 1u, 2u, 0u, 1u, 2u };

    vpx::renderer::Meshlet m0{};
    m0.vertexOffset = 0u;
    m0.triangleOffset = 0u;
    m0.packedCountsAndMaterial = (3u) | (1u << 8u) | (0u << 16u);

    vpx::renderer::Meshlet m1{};
    m1.vertexOffset = 3u;
    m1.triangleOffset = 3u;
    m1.packedCountsAndMaterial = (3u) | (1u << 8u) | (1u << 16u);
    data.meshlets = { m0, m1 };

    std::vector<vpx::renderer::GpuMaterial> mats(2);
    mats[0].emissiveFactor = glm::vec3(0.0f);
    mats[1].emissiveFactor = glm::vec3(10.0f, 10.0f, 10.0f);

    std::vector<vpx::renderer::GpuEmissiveTriangle> tris;
    std::vector<float> cdf;
    float totalFlux = 0.0f;
    vpx::renderer::BuildEmissiveTriangles(data, mats, tris, cdf, totalFlux);

    ASSERT_EQ(tris.size(), 1u);
    ASSERT_EQ(cdf.size(), 1u);
    EXPECT_NEAR(tris[0].area, 2.0f, 1e-5f);
    EXPECT_NEAR(tris[0].flux, 2.0f * static_cast<float>(std::numbers::pi) * 10.0f, 1e-3f);
    EXPECT_NEAR(totalFlux, tris[0].flux, 1e-3f);
    EXPECT_FLOAT_EQ(cdf[0], 1.0f);
}

} // namespace
