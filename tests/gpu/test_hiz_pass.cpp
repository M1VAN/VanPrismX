#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "renderer/passes/hiz_pass.h"
#include "renderer/targets/hiz_pyramid.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/barriers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

[[nodiscard]] std::vector<float> ComputeCpuMip0(
    const std::vector<float>& srcDepth,
    VkExtent2D srcExt,
    VkExtent2D dstExt
) {
    std::vector<float> out(static_cast<size_t>(dstExt.width) * dstExt.height, 1.0f);
    for (uint32_t y = 0; y < dstExt.height; ++y) {
        const uint32_t y0 = (y * srcExt.height) / dstExt.height;
        const uint32_t y1 = std::min(
            srcExt.height - 1u,
            ((y + 1u) * srcExt.height + dstExt.height - 1u) / dstExt.height - 1u
        );
        for (uint32_t x = 0; x < dstExt.width; ++x) {
            const uint32_t x0 = (x * srcExt.width) / dstExt.width;
            const uint32_t x1 = std::min(
                srcExt.width - 1u,
                ((x + 1u) * srcExt.width + dstExt.width - 1u) / dstExt.width - 1u
            );
            float minD = 1.0f;
            for (uint32_t sy = y0; sy <= y1; ++sy) {
                for (uint32_t sx = x0; sx <= x1; ++sx) {
                    minD = std::min(minD, srcDepth[static_cast<size_t>(sy) * srcExt.width + sx]);
                }
            }
            out[static_cast<size_t>(y) * dstExt.width + x] = minD;
        }
    }
    return out;
}

[[nodiscard]] std::vector<float> ComputeCpuDownsample(
    const std::vector<float>& srcMip,
    VkExtent2D srcExt,
    VkExtent2D dstExt
) {
    std::vector<float> out(static_cast<size_t>(dstExt.width) * dstExt.height, 1.0f);
    for (uint32_t y = 0; y < dstExt.height; ++y) {
        const uint32_t y0 = std::min(y * 2u, srcExt.height - 1u);
        const uint32_t y1 = std::min(y * 2u + 1u, srcExt.height - 1u);
        for (uint32_t x = 0; x < dstExt.width; ++x) {
            const uint32_t x0 = std::min(x * 2u, srcExt.width - 1u);
            const uint32_t x1 = std::min(x * 2u + 1u, srcExt.width - 1u);
            const float d00 = srcMip[static_cast<size_t>(y0) * srcExt.width + x0];
            const float d10 = srcMip[static_cast<size_t>(y0) * srcExt.width + x1];
            const float d01 = srcMip[static_cast<size_t>(y1) * srcExt.width + x0];
            const float d11 = srcMip[static_cast<size_t>(y1) * srcExt.width + x1];
            out[static_cast<size_t>(y) * dstExt.width + x] = std::min(std::min(d00, d10), std::min(d01, d11));
        }
    }
    return out;
}

[[nodiscard]] std::vector<float> ReadbackHiZMipFloats(
    const vpx::renderer::HiZPyramid& hiz,
    uint32_t mip
) {
    const VkExtent2D ext = hiz.GetMipExtent(mip);
    const std::vector<uint8_t> bytes = GpuTestHarness::ReadbackImage(
        hiz.GetImage(),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_ASPECT_COLOR_BIT,
        ext,
        sizeof(float),
        mip
    );
    std::vector<float> floats(static_cast<size_t>(ext.width) * ext.height);
    if (bytes.size() == floats.size() * sizeof(float)) {
        std::memcpy(floats.data(), bytes.data(), bytes.size());
    } else {
        floats.clear();
    }
    return floats;
}

void RunHiZReductionTest(
    const vpx::rhi::Context& ctx,
    VkExtent2D depthExt,
    const std::vector<float>& depthPixels,
    std::vector<float>& outMip0,
    std::vector<float>& outMip2,
    std::vector<float>& outLastMip,
    VkExtent2D& outMip0Ext,
    VkExtent2D& outMip2Ext,
    uint32_t& outMipCount
) {
    auto heapRes = vpx::rhi::BindlessHeap::Create(ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    auto hizRes = vpx::renderer::HiZPyramid::Create(ctx, heap, vpx::renderer::HiZPyramidCreateInfo{
        .screenWidth = depthExt.width,
        .screenHeight = depthExt.height,
        .debugName = "HiZTest_Pyramid"
    });
    ASSERT_TRUE(hizRes.has_value());
    auto& hiz = *hizRes.value();

    auto passRes = vpx::renderer::HiZPass::Create(ctx, vpx::renderer::HiZPassCreateInfo{
        .mip0ShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_mip0.comp.spv",
        .downsampleShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_downsample.comp.spv",
        .debugName = "HiZTest_Pass"
    });
    ASSERT_TRUE(passRes.has_value());
    auto& pass = *passRes.value();

    auto depthImgRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = &ctx,
        .width = depthExt.width,
        .height = depthExt.height,
        .mipLevels = 1u,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .debugName = "HiZTest_Depth"
    });
    ASSERT_TRUE(depthImgRes.has_value());
    auto& depthImg = *depthImgRes.value();

    const size_t depthBytes = depthPixels.size() * sizeof(float);
    auto stagingRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = &ctx,
        .size = depthBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "HiZTest_DepthStaging"
    });
    ASSERT_TRUE(stagingRes.has_value());
    stagingRes.value()->Upload(depthPixels.data(), depthBytes);

    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        const VkImageSubresourceRange depthRange{
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0u,
            .levelCount = 1u,
            .baseArrayLayer = 0u,
            .layerCount = 1u
        };

        // Upload deterministic D32_SFLOAT depth values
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
            .bufferOffset = 0u,
            .bufferRowLength = 0u,
            .bufferImageHeight = 0u,
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .mipLevel = 0u,
                .baseArrayLayer = 0u,
                .layerCount = 1u
            },
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { depthExt.width, depthExt.height, 1u }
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

        // Transition depth into DEPTH_ATTACHMENT_OPTIMAL so HiZPass exercises its real pre-barrier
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

        pass.Execute(cmd, vpx::renderer::HiZPassParams{
            .depthImage = depthImg.GetHandle(),
            .depthImageView = depthImg.GetView(),
            .depthExtent = depthExt,
            .hizPyramid = hiz,
            .transitionDepthToReadOnly = true
        });
    }));

    outMipCount = hiz.GetMipCount();
    outMip0Ext = hiz.GetExtent();
    outMip2Ext = hiz.GetMipExtent(2u);
    outMip0 = ReadbackHiZMipFloats(hiz, 0u);
    outMip2 = ReadbackHiZMipFloats(hiz, 2u);
    outLastMip = ReadbackHiZMipFloats(hiz, outMipCount - 1u);
}

TEST_F(GpuTest, HiZPassNpotReverseZMinMatchesExactCpuReference) {
    // Odd/prime NPOT 127x73 -> Floor-POT 64x64 (7 mips: 64x64 .. 1x1)
    const VkExtent2D depthExt{ 127u, 73u };
    std::vector<float> depth(static_cast<size_t>(depthExt.width) * depthExt.height, 0.0f);

    // Left half [0..63] = 0.75f (solid foreground), right half [64..126] = 0.0f (sky)
    for (uint32_t y = 0; y < depthExt.height; ++y) {
        for (uint32_t x = 0; x < 64u; ++x) {
            depth[static_cast<size_t>(y) * depthExt.width + x] = 0.75f;
        }
    }
    // Single farther pixel at (12, 10) = 0.25f inside the 0.75f foreground block
    depth[static_cast<size_t>(10u) * depthExt.width + 12u] = 0.25f;

    std::vector<float> gpuMip0;
    std::vector<float> gpuMip2;
    std::vector<float> gpuLast;
    VkExtent2D mip0Ext{};
    VkExtent2D mip2Ext{};
    uint32_t mipCount = 0;

    ASSERT_NO_FATAL_FAILURE(
        RunHiZReductionTest(*m_ctx, depthExt, depth, gpuMip0, gpuMip2, gpuLast, mip0Ext, mip2Ext, mipCount)
    );

    ASSERT_EQ(mip0Ext.width, 64u);
    ASSERT_EQ(mip0Ext.height, 64u);
    ASSERT_EQ(mipCount, 7u);
    ASSERT_EQ(gpuMip0.size(), 64u * 64u);
    ASSERT_EQ(gpuMip2.size(), 16u * 16u);
    ASSERT_EQ(gpuLast.size(), 1u);

    const std::vector<float> cpuMip0 = ComputeCpuMip0(depth, depthExt, mip0Ext);
    const std::vector<float> cpuMip1 = ComputeCpuDownsample(cpuMip0, mip0Ext, { 32u, 32u });
    const std::vector<float> cpuMip2 = ComputeCpuDownsample(cpuMip1, { 32u, 32u }, mip2Ext);

    for (size_t i = 0; i < cpuMip0.size(); ++i) {
        ASSERT_FLOAT_EQ(gpuMip0[i], cpuMip0[i]) << "Mip 0 mismatch at index " << i;
    }
    for (size_t i = 0; i < cpuMip2.size(); ++i) {
        ASSERT_FLOAT_EQ(gpuMip2[i], cpuMip2[i]) << "Mip 2 mismatch at index " << i;
    }

    // Explicit sanity checks on key regions:
    // - Mip 6 (1x1) must be 0.0f (sky propagates via Reverse-Z MIN)
    EXPECT_FLOAT_EQ(gpuLast[0], 0.0f);
    // - Interior foreground texel at Mip 0 (20, 40) stays 0.75f
    EXPECT_FLOAT_EQ(gpuMip0[40u * 64u + 20u], 0.75f);
    // - Block containing (12, 10) reduces to 0.25f at Mip 0 and Mip 2 (never 0.75f)
    const uint32_t holeMip0X = (12u * 64u) / 127u;
    const uint32_t holeMip0Y = (10u * 64u) / 73u;
    EXPECT_FLOAT_EQ(gpuMip0[holeMip0Y * 64u + holeMip0X], 0.25f);
    EXPECT_FLOAT_EQ(gpuMip2[(holeMip0Y / 4u) * 16u + (holeMip0X / 4u)], 0.25f);
}

TEST_F(GpuTest, HiZPassRectangular1DTailMipPropagatesLastCornerMin) {
    // 127x33 -> Floor-POT 64x32 (7 mips: 64x32 -> ... -> 2x1 -> 1x1 1D tail mip)
    const VkExtent2D depthExt{ 127u, 33u };
    std::vector<float> depth(static_cast<size_t>(depthExt.width) * depthExt.height, 0.6f);
    // Put minimum at the very last source corner pixel (126, 32)
    depth[static_cast<size_t>(depthExt.height - 1u) * depthExt.width + (depthExt.width - 1u)] = 0.125f;

    std::vector<float> gpuMip0;
    std::vector<float> gpuMip2;
    std::vector<float> gpuLast;
    VkExtent2D mip0Ext{};
    VkExtent2D mip2Ext{};
    uint32_t mipCount = 0;

    ASSERT_NO_FATAL_FAILURE(
        RunHiZReductionTest(*m_ctx, depthExt, depth, gpuMip0, gpuMip2, gpuLast, mip0Ext, mip2Ext, mipCount)
    );

    ASSERT_EQ(mip0Ext.width, 64u);
    ASSERT_EQ(mip0Ext.height, 32u);
    ASSERT_EQ(mipCount, 7u);
    ASSERT_EQ(gpuLast.size(), 1u);

    EXPECT_FLOAT_EQ(gpuMip0[0], 0.6f);
    EXPECT_FLOAT_EQ(gpuMip0[31u * 64u + 63u], 0.125f);
    EXPECT_FLOAT_EQ(gpuLast[0], 0.125f);
}

TEST_F(GpuTest, HiZPassMultiFrameReuseTransitionsCleanlyUnderSyncVal) {
    // Exercises Frame N -> Frame N+1 UNDEFINED -> GENERAL discard reuse on the same HiZPyramid.
    const VkExtent2D depthExt{ 64u, 64u };
    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    auto hizRes = vpx::renderer::HiZPyramid::Create(*m_ctx, heap, vpx::renderer::HiZPyramidCreateInfo{
        .screenWidth = depthExt.width,
        .screenHeight = depthExt.height,
        .debugName = "HiZReuse_Pyramid"
    });
    ASSERT_TRUE(hizRes.has_value());
    auto& hiz = *hizRes.value();

    auto passRes = vpx::renderer::HiZPass::Create(*m_ctx, vpx::renderer::HiZPassCreateInfo{
        .mip0ShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_mip0.comp.spv",
        .downsampleShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_downsample.comp.spv",
        .debugName = "HiZReuse_Pass"
    });
    ASSERT_TRUE(passRes.has_value());
    auto& pass = *passRes.value();

    auto depthImgRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = m_ctx,
        .width = depthExt.width,
        .height = depthExt.height,
        .mipLevels = 1u,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .debugName = "HiZReuse_Depth"
    });
    ASSERT_TRUE(depthImgRes.has_value());
    auto& depthImg = *depthImgRes.value();

    const size_t pixelCount = static_cast<size_t>(depthExt.width) * depthExt.height;
    auto stagingRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = m_ctx,
        .size = pixelCount * sizeof(float),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "HiZReuse_Staging"
    });
    ASSERT_TRUE(stagingRes.has_value());

    const auto runFrame = [&](float fillDepth) {
        std::vector<float> pixels(pixelCount, fillDepth);
        stagingRes.value()->Upload(pixels.data(), pixels.size() * sizeof(float));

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
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                depthRange
            );
            const VkBufferImageCopy2 region{
                .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                .imageSubresource = {
                    .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                    .mipLevel = 0u,
                    .baseArrayLayer = 0u,
                    .layerCount = 1u
                },
                .imageExtent = { depthExt.width, depthExt.height, 1u }
            };
            const VkCopyBufferToImageInfo2 copyInfo{
                .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
                .srcBuffer = stagingRes.value()->GetHandle(),
                .dstImage = depthImg.GetHandle(),
                .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .regionCount = 1u,
                .pRegions = &region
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

            pass.Execute(cmd, vpx::renderer::HiZPassParams{
                .depthImage = depthImg.GetHandle(),
                .depthImageView = depthImg.GetView(),
                .depthExtent = depthExt,
                .hizPyramid = hiz,
                .transitionDepthToReadOnly = true
            });
        }));
    };

    ASSERT_NO_FATAL_FAILURE(runFrame(0.8f));
    const std::vector<float> frame0Root = ReadbackHiZMipFloats(hiz, hiz.GetMipCount() - 1u);
    ASSERT_EQ(frame0Root.size(), 1u);
    EXPECT_FLOAT_EQ(frame0Root[0], 0.8f);

    ASSERT_NO_FATAL_FAILURE(runFrame(0.25f));
    const std::vector<float> frame1Root = ReadbackHiZMipFloats(hiz, hiz.GetMipCount() - 1u);
    ASSERT_EQ(frame1Root.size(), 1u);
    EXPECT_FLOAT_EQ(frame1Root[0], 0.25f);
}

} // namespace
