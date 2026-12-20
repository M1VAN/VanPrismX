#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/resources/buffer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

constexpr uint32_t k_MaxTestFailures = 64u;

struct alignas(4) GpuTestFailure {
    uint32_t testId = 0u;
    float expected = 0.0f;
    float actual = 0.0f;
    float tolerance = 0.0f;
};
static_assert(sizeof(GpuTestFailure) == 16u);

struct alignas(4) GpuTestResult {
    uint32_t passCount = 0u;
    uint32_t failCount = 0u;
    GpuTestFailure failures[k_MaxTestFailures]{};
};
static_assert(sizeof(GpuTestResult) == 8u + k_MaxTestFailures * 16u);

struct alignas(8) TestPushConstants {
    uint64_t resultAddr = 0u;
};
static_assert(sizeof(TestPushConstants) == 8u);

void RunShaderMathTest(const vpx::rhi::Context& ctx, const char* spvName) {
    const std::filesystem::path spvPath = std::filesystem::path(VPX_TEST_SHADER_DIR) / spvName;
    auto pipeRes = vpx::rhi::ComputePipeline::Create(ctx, vpx::rhi::ComputePipelineCreateInfo{
        .shaderPath = spvPath,
        .entryPoint = "main",
        .usePushDescriptors = false,
        .pushConstantSize = sizeof(TestPushConstants),
        .debugName = spvName
    });
    ASSERT_TRUE(pipeRes.has_value())
        << "Failed to create compute pipeline for " << spvName << ": "
        << vpx::rhi::ComputePipelineErrorToString(pipeRes.error());
    auto& pipeline = *pipeRes.value();

    auto resultBufRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = &ctx,
        .size = sizeof(GpuTestResult),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::DeviceLocal,
        .debugName = "GpuTest_ShaderMathResult"
    });
    ASSERT_TRUE(resultBufRes.has_value());
    auto& resultBuf = *resultBufRes.value();

    const TestPushConstants pc{ .resultAddr = resultBuf.GetDeviceAddress() };
    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, resultBuf.GetHandle(), 0u, sizeof(GpuTestResult), 0u);

        // Ensure vkCmdFillBuffer zero-init is visible to compute shader atomics
        const VkBufferMemoryBarrier2 fillToCompute{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = resultBuf.GetHandle(),
            .offset = 0u,
            .size = sizeof(GpuTestResult)
        };
        const VkDependencyInfo dep{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1u,
            .pBufferMemoryBarriers = &fillToCompute
        };
        vkCmdPipelineBarrier2(cmd, &dep);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.GetHandle());
        vkCmdPushConstants(cmd, pipeline.GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
    }));

    const std::vector<GpuTestResult> readback = GpuTestHarness::ReadbackBuffer<GpuTestResult>(resultBuf, 1u);
    ASSERT_EQ(readback.size(), 1u);
    const GpuTestResult& r = readback[0];

    EXPECT_GT(r.passCount, 0u) << spvName << " executed zero passing assertions";
    EXPECT_EQ(r.failCount, 0u) << spvName << " reported " << r.failCount << " GPU assertion failure(s)";

    const uint32_t reported = std::min(r.failCount, k_MaxTestFailures);
    for (uint32_t i = 0u; i < reported; ++i) {
        const GpuTestFailure& f = r.failures[i];
        ADD_FAILURE() << spvName << " testId=" << f.testId
                      << " expected=" << f.expected
                      << " actual=" << f.actual
                      << " tol=" << f.tolerance;
    }
}

TEST_F(GpuTest, SlangBarycentricsMath) {
    RunShaderMathTest(*m_ctx, "test_barycentrics.comp.spv");
}

TEST_F(GpuTest, SlangPbrMath) {
    RunShaderMathTest(*m_ctx, "test_pbr.comp.spv");
}

TEST_F(GpuTest, SlangTonemapMath) {
    RunShaderMathTest(*m_ctx, "test_tonemap.comp.spv");
}

} // namespace
