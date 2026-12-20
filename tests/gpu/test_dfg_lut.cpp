#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "renderer/passes/dfg_lut_generator.h"
#include "rhi/pipeline/bindless_heap.h"

#include <gtest/gtest.h>
#include <glm/packing.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

TEST_F(GpuTest, DfgLutTexelsAreFiniteAndEnergyBounded) {
    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    constexpr uint32_t k_Res = 128u;
    const std::filesystem::path shaderPath = std::filesystem::path(VPX_SHADER_DIR) / "dfg_lut.comp.spv";
    auto lutRes = vpx::renderer::GenerateDfgLut(*m_ctx, heap, shaderPath, k_Res);
    ASSERT_TRUE(lutRes.has_value())
        << "GenerateDfgLut failed: " << vpx::renderer::DfgLutErrorToString(lutRes.error());
    auto& lut = lutRes.value();

    const std::vector<uint8_t> bytes = GpuTestHarness::ReadbackImage(
        lut.image->GetHandle(),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VkExtent2D{ k_Res, k_Res },
        /*bytesPerTexel=*/4u
    );
    ASSERT_EQ(bytes.size(), static_cast<size_t>(k_Res) * k_Res * 4u);

    for (uint32_t y = 0; y < k_Res; ++y) {
        for (uint32_t x = 0; x < k_Res; ++x) {
            uint32_t packed = 0u;
            std::memcpy(&packed, bytes.data() + (static_cast<size_t>(y) * k_Res + x) * 4u, 4u);
            const glm::vec2 val = glm::unpackHalf2x16(packed);
            ASSERT_TRUE(std::isfinite(val.x) && std::isfinite(val.y))
                << "Non-finite DFG texel at (" << x << ", " << y << ")";
            EXPECT_GE(val.x, 0.0f) << "Negative scale at (" << x << ", " << y << ")";
            EXPECT_GE(val.y, 0.0f) << "Negative bias at (" << x << ", " << y << ")";
            EXPECT_LE(val.x + val.y, 1.005f) << "Energy bound exceeded at (" << x << ", " << y << ")";
        }
    }

    // Smooth surface at NdotV ~ 1.0 should have high scale and tiny Fresnel bias
    const uint32_t checkX = k_Res - 1u;
    const uint32_t checkY = static_cast<uint32_t>(0.05f * static_cast<float>(k_Res - 1u));
    uint32_t packed = 0u;
    std::memcpy(&packed, bytes.data() + (static_cast<size_t>(checkY) * k_Res + checkX) * 4u, 4u);
    const glm::vec2 smoothVal = glm::unpackHalf2x16(packed);
    EXPECT_GT(smoothVal.x, 0.9f);
    EXPECT_LT(smoothVal.y, 0.05f);
}

} // namespace
