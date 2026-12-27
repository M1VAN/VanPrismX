#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "renderer/targets/hiz_pyramid.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/pipeline/pipeline.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/transfer_manager.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

TEST_F(GpuTest, BufferBdaAndTransferRoundTrip) {
    auto transferRes = vpx::rhi::TransferManager::Create(vpx::rhi::TransferManagerCreateInfo{
        .context = m_ctx,
        .stagingRingBytes = 4u * 1024u * 1024u
    });
    ASSERT_TRUE(transferRes.has_value());
    auto& transfer = *transferRes.value();

    constexpr size_t k_WordCount = 16384u; // 64 KiB
    constexpr size_t k_ByteSize = k_WordCount * sizeof(uint32_t);
    std::vector<uint32_t> source(k_WordCount);
    for (size_t i = 0; i < k_WordCount; ++i) {
        source[i] = static_cast<uint32_t>(i) ^ 0xA5A55A5Au;
    }

    auto dstRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = m_ctx,
        .size = k_ByteSize,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::DeviceLocal,
        .debugName = "GpuTest_BdaRoundTrip"
    });
    ASSERT_TRUE(dstRes.has_value());
    auto& dst = *dstRes.value();
    EXPECT_NE(dst.GetDeviceAddress(), 0u);

    const vpx::rhi::BufferUploadDesc desc{
        .dstBuffer = dst.GetHandle(),
        .srcData = source.data(),
        .size = k_ByteSize,
        .dstOffset = 0u
    };
    auto receiptRes = transfer.UploadBuffers({ &desc, 1u });
    ASSERT_TRUE(receiptRes.has_value());
    transfer.WaitUntilComplete(receiptRes->timelineValue);

    if (!receiptRes->buffersNeedingAcquire.empty()) {
        ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
            transfer.RecordAcquireBarriers(cmd, receiptRes->buffersNeedingAcquire);
        }));
    }

    const std::vector<uint32_t> readback = GpuTestHarness::ReadbackBuffer<uint32_t>(dst, k_WordCount);
    ASSERT_EQ(readback.size(), k_WordCount);
    for (size_t i = 0; i < k_WordCount; ++i) {
        ASSERT_EQ(readback[i], source[i]) << "Mismatch at uint32 index " << i;
    }
}

TEST_F(GpuTest, BindlessHeapFallbacksAndSlotRecycling) {
    auto transferRes = vpx::rhi::TransferManager::Create(vpx::rhi::TransferManagerCreateInfo{
        .context = m_ctx,
        .stagingRingBytes = 4u * 1024u * 1024u
    });
    ASSERT_TRUE(transferRes.has_value());
    auto& transfer = *transferRes.value();

    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    EXPECT_NE(heap.GetLayout(), VK_NULL_HANDLE);
    EXPECT_NE(heap.GetDescriptorSet(), VK_NULL_HANDLE);
    EXPECT_GE(heap.GetMaxTextures(), static_cast<uint32_t>(vpx::rhi::FallbackTextureSlot::Count));

    auto createAndUploadTex = [&](const char* debugName, uint8_t value) -> std::unique_ptr<vpx::rhi::Image> {
        auto imgRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
            .context = m_ctx,
            .width = 64u,
            .height = 64u,
            .mipLevels = 1u,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .debugName = debugName
        });
        if (!imgRes.has_value()) {
            return nullptr;
        }
        std::vector<uint8_t> pixels(64u * 64u * 4u, value);
        const vpx::rhi::ImageUploadDesc desc{
            .dstImage = imgRes.value()->GetHandle(),
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .width = 64u,
            .height = 64u,
            .mipLevels = 1u,
            .needsGpuMipgen = false,
            .pixelBytes = pixels
        };
        auto receiptRes = transfer.UploadImages({ &desc, 1u });
        if (!receiptRes.has_value()) {
            return nullptr;
        }
        transfer.WaitUntilComplete(receiptRes->timelineValue);
        const bool ok = GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
            transfer.RecordImageAcquireAndMipgen(cmd, receiptRes->imagesNeedingCommit);
        });
        return ok ? std::move(imgRes.value()) : nullptr;
    };

    auto img1 = createAndUploadTex("GpuTest_BindlessTex1", 0x7Fu);
    ASSERT_NE(img1, nullptr);
    auto h1Res = heap.RegisterTexture(img1->GetView());
    ASSERT_TRUE(h1Res.has_value());
    const vpx::rhi::TextureHandle h1 = h1Res.value();
    ASSERT_TRUE(h1.IsValid());
    EXPECT_GE(h1.GetIndex(), static_cast<uint32_t>(vpx::rhi::FallbackTextureSlot::Count));
    EXPECT_FALSE(h1.IsCubemap());

    const uint64_t retire1 = vpx::test::GpuTestEnvironment::NextTimelineValue();
    heap.ScheduleDestroy(h1, std::move(img1), retire1);
    heap.CollectGarbage(retire1);

    auto img2 = createAndUploadTex("GpuTest_BindlessTex2", 0xCFu);
    ASSERT_NE(img2, nullptr);
    auto h2Res = heap.RegisterTexture(img2->GetView());
    ASSERT_TRUE(h2Res.has_value());
    const vpx::rhi::TextureHandle h2 = h2Res.value();
    ASSERT_TRUE(h2.IsValid());
    EXPECT_EQ(h2.GetIndex(), h1.GetIndex());
    EXPECT_GT(h2.GetGeneration(), h1.GetGeneration());

    const uint64_t retire2 = vpx::test::GpuTestEnvironment::NextTimelineValue();
    heap.ScheduleDestroy(h2, std::move(img2), retire2);
    heap.CollectGarbage(retire2);
}

TEST_F(GpuTest, HiZPyramidCreatesFloorPotMipChainAndResizes) {
    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    auto hizRes = vpx::renderer::HiZPyramid::Create(*m_ctx, heap, vpx::renderer::HiZPyramidCreateInfo{
        .screenWidth = 1280u,
        .screenHeight = 720u,
        .debugName = "GpuTest_HiZPyramid"
    });
    ASSERT_TRUE(hizRes.has_value());
    auto& hiz = *hizRes.value();

    EXPECT_EQ(hiz.GetExtent().width, 1024u);
    EXPECT_EQ(hiz.GetExtent().height, 512u);
    EXPECT_EQ(hiz.GetMipCount(), 11u);
    EXPECT_NE(hiz.GetImage(), VK_NULL_HANDLE);
    EXPECT_NE(hiz.GetFullView(), VK_NULL_HANDLE);
    EXPECT_TRUE(hiz.GetBindlessHandle().IsValid());
    for (uint32_t m = 0; m < hiz.GetMipCount(); ++m) {
        EXPECT_NE(hiz.GetMipView(m), VK_NULL_HANDLE) << "Missing mip view " << m;
    }
    EXPECT_EQ(hiz.GetMipExtent(10u).width, 1u);
    EXPECT_EQ(hiz.GetMipExtent(10u).height, 1u);

    // 1920x1080 -> Floor-POT 1024x1024 (1024 <= 1080 < 2048), 11 mips
    ASSERT_TRUE(hiz.Resize(1920u, 1080u).has_value());
    EXPECT_EQ(hiz.GetExtent().width, 1024u);
    EXPECT_EQ(hiz.GetExtent().height, 1024u);
    EXPECT_EQ(hiz.GetMipCount(), 11u);

    // Regression: resizing while another texture sits in pendingDeletes (timeline > 0)
    // must immediately recycle HiZPyramid's slot without breaking FIFO order.
    auto dummyImgRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = m_ctx,
        .width = 4u,
        .height = 4u,
        .mipLevels = 1u,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "GpuTest_DummyInFlight"
    });
    ASSERT_TRUE(dummyImgRes.has_value());
    auto dummyHandleRes = heap.RegisterTexture(dummyImgRes.value()->GetView());
    ASSERT_TRUE(dummyHandleRes.has_value());
    const uint64_t futureTimeline = vpx::test::GpuTestEnvironment::NextTimelineValue() + 100u;
    heap.ScheduleDestroy(dummyHandleRes.value(), std::move(dummyImgRes.value()), futureTimeline);

    const uint32_t oldHizIndex = hiz.GetBindlessIndex();
    const uint32_t oldHizGen = hiz.GetBindlessHandle().GetGeneration();

    // 3x5 -> Floor-POT 2x4, 3 mips (2x4 -> 1x2 -> 1x1)
    ASSERT_TRUE(hiz.Resize(3u, 5u).has_value());
    EXPECT_EQ(hiz.GetExtent().width, 2u);
    EXPECT_EQ(hiz.GetExtent().height, 4u);
    EXPECT_EQ(hiz.GetMipCount(), 3u);
    EXPECT_TRUE(hiz.GetBindlessHandle().IsValid());
    EXPECT_EQ(hiz.GetBindlessIndex(), oldHizIndex);
    EXPECT_GT(hiz.GetBindlessHandle().GetGeneration(), oldHizGen);
    for (uint32_t m = 0; m < hiz.GetMipCount(); ++m) {
        EXPECT_NE(hiz.GetMipView(m), VK_NULL_HANDLE) << "Missing resized mip view " << m;
    }

    // Drain the dummy in-flight entry cleanly before teardown
    heap.CollectGarbage(futureTimeline);
}

TEST_F(GpuTest, PipelineCreateFailsOnMissingTaskShader) {
    const std::filesystem::path shaderDir(VPX_SHADER_DIR);
    auto pipeRes = vpx::rhi::Pipeline::Create(vpx::rhi::PipelineCreateInfo{
        .context = m_ctx,
        .meshShaderPath = shaderDir / "meshlet.mesh.spv",
        .fragmentShaderPath = shaderDir / "meshlet.frag.spv",
        .taskShaderPath = shaderDir / "nonexistent_task_shader.spv",
        .debugName = "GpuTest_MissingTaskShader"
    });
    ASSERT_FALSE(pipeRes.has_value());
    EXPECT_EQ(pipeRes.error(), vpx::rhi::PipelineError::ShaderFileNotFound);
}

} // namespace
