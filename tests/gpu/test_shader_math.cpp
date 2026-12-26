#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "renderer/passes/hiz_pass.h"
#include "renderer/targets/hiz_pyramid.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/barriers.h"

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

TEST_F(GpuTest, SlangHiZMath) {
    // Build a real 16x16 (5-mip) HiZPyramid: left half (x < 8) = 0.75, right half (x >= 8) = 0.0 (sky)
    constexpr VkExtent2D k_Ext{ 16u, 16u };
    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    auto hizRes = vpx::renderer::HiZPyramid::Create(*m_ctx, heap, vpx::renderer::HiZPyramidCreateInfo{
        .screenWidth = k_Ext.width,
        .screenHeight = k_Ext.height,
        .debugName = "HiZMath_Pyramid"
    });
    ASSERT_TRUE(hizRes.has_value());
    auto& hiz = *hizRes.value();

    auto hizPassRes = vpx::renderer::HiZPass::Create(*m_ctx, vpx::renderer::HiZPassCreateInfo{
        .mip0ShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_mip0.comp.spv",
        .downsampleShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_downsample.comp.spv",
        .debugName = "HiZMath_HiZPass"
    });
    ASSERT_TRUE(hizPassRes.has_value());

    auto depthImgRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = m_ctx,
        .width = k_Ext.width,
        .height = k_Ext.height,
        .mipLevels = 1u,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .debugName = "HiZMath_Depth"
    });
    ASSERT_TRUE(depthImgRes.has_value());
    auto& depthImg = *depthImgRes.value();

    std::vector<float> depthPixels(static_cast<size_t>(k_Ext.width) * k_Ext.height, 0.0f);
    for (uint32_t y = 0u; y < k_Ext.height; ++y) {
        for (uint32_t x = 0u; x < 8u; ++x) {
            depthPixels[static_cast<size_t>(y) * k_Ext.width + x] = 0.75f;
        }
    }
    auto stagingRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = m_ctx,
        .size = depthPixels.size() * sizeof(float),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "HiZMath_DepthStaging"
    });
    ASSERT_TRUE(stagingRes.has_value());
    stagingRes.value()->Upload(depthPixels.data(), depthPixels.size() * sizeof(float));

    const std::filesystem::path spvPath = std::filesystem::path(VPX_TEST_SHADER_DIR) / "test_hiz.comp.spv";
    auto pipeRes = vpx::rhi::ComputePipeline::Create(*m_ctx, vpx::rhi::ComputePipelineCreateInfo{
        .shaderPath = spvPath,
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            {
                .binding = 0u,
                .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                .descriptorCount = 1u,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
            }
        },
        .pushConstantSize = sizeof(TestPushConstants),
        .debugName = "test_hiz.comp.spv"
    });
    ASSERT_TRUE(pipeRes.has_value());
    auto& pipeline = *pipeRes.value();

    auto resultBufRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = m_ctx,
        .size = sizeof(GpuTestResult),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::DeviceLocal,
        .debugName = "HiZMath_Result"
    });
    ASSERT_TRUE(resultBufRes.has_value());
    auto& resultBuf = *resultBufRes.value();

    const TestPushConstants pc{ .resultAddr = resultBuf.GetDeviceAddress() };
    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        const VkImageSubresourceRange depthRange{
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0u,
            .levelCount = 1u,
            .baseArrayLayer = 0u,
            .layerCount = 1u
        };
        vpx::rhi::CmdImageBarrier(
            cmd,
            depthImg.GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            depthRange
        );
        const VkBufferImageCopy2 copyRegion{
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .mipLevel = 0u,
                .baseArrayLayer = 0u,
                .layerCount = 1u
            },
            .imageExtent = { k_Ext.width, k_Ext.height, 1u }
        };
        const VkCopyBufferToImageInfo2 copyInfo{
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = stagingRes.value()->GetHandle(),
            .dstImage = depthImg.GetHandle(),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1u,
            .pRegions = &copyRegion
        };
        vkCmdCopyBufferToImage2(cmd, &copyInfo);

        vpx::rhi::CmdImageBarrier(
            cmd,
            depthImg.GetHandle(),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            depthRange
        );

        hizPassRes.value()->Execute(cmd, vpx::renderer::HiZPassParams{
            .depthImage = depthImg.GetHandle(),
            .depthImageView = depthImg.GetView(),
            .depthExtent = k_Ext,
            .hizPyramid = hiz,
            .transitionDepthToReadOnly = true
        });

        vkCmdFillBuffer(cmd, resultBuf.GetHandle(), 0u, sizeof(GpuTestResult), 0u);
        const VkBufferMemoryBarrier2 fillToCompute{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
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
        const VkDescriptorImageInfo hizImgInfo{
            .sampler = VK_NULL_HANDLE,
            .imageView = hiz.GetFullView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 0u,
            .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &hizImgInfo
        };
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.GetLayout(), 0u, 1u, &write);
        vkCmdPushConstants(cmd, pipeline.GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
    }));

    const std::vector<GpuTestResult> readback = GpuTestHarness::ReadbackBuffer<GpuTestResult>(resultBuf, 1u);
    ASSERT_EQ(readback.size(), 1u);
    const GpuTestResult& r = readback[0];

    EXPECT_GT(r.passCount, 0u) << "test_hiz.comp.spv executed zero passing assertions";
    EXPECT_EQ(r.failCount, 0u) << "test_hiz.comp.spv reported " << r.failCount << " GPU assertion failure(s)";
    const uint32_t reported = std::min(r.failCount, k_MaxTestFailures);
    for (uint32_t i = 0u; i < reported; ++i) {
        const GpuTestFailure& f = r.failures[i];
        ADD_FAILURE() << "test_hiz.comp.spv testId=" << f.testId
                      << " expected=" << f.expected
                      << " actual=" << f.actual
                      << " tol=" << f.tolerance;
    }
}

} // namespace
